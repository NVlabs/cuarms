# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Check a Problem once before search, so inconsistent input fails fast with a clear message.

With forward kinematics (`run_preflight`), every manipulation trace is checked against the
objects resting in the scene: hitting an object that is there only part of the time becomes
an ordering constraint (before it arrives or after it leaves); hitting a permanent one is an
error. Without kinematics (`run_preflight_static`): dependency cycles, start and goal
validity, reachability of each robot's stages, trace continuity, and the contracts of
multi-robot actions and handovers.

Failures raise PreflightError. Preflight never changes the problem; a caller can reject that
skeleton and try another.
"""
from __future__ import annotations

import math
from typing import Optional

import torch

from cuarms.config import Config
from cuarms.heuristic import sequence_reachable
from cuarms.overlap import overlap_any
from cuarms.problem import (
    FkFn,
    Problem,
    ManipPrimitive,
    Stage,
    participant_shape_issues,
)
from cuarms.profiling import phase
from cuarms.spheres import (
    held_spheres_at,
    pad_sphere_sets,
    reduce_swept_blocks,
)
from cuarms.validity import clear_mask


class PreflightError(RuntimeError):
    """A complete application-provided problem failed validation."""


# One preflight issue: (the attributable operation ids, message). Keeping the
# operation ids makes cycle diagnostics precise without giving preflight
# authority to mutate and retry the skeleton.
Issue = tuple[tuple[int, ...], str]


def _raise_issues(issues: list[Issue]) -> None:
    if not issues:
        return
    raise PreflightError("; ".join(
        text if not ops else f"{text} [ops: {', '.join(map(str, ops))}]"
        for ops, text in issues
    ))


def _trace_spheres_batch(
    primitives: list[ManipPrimitive], fk_spheres: FkFn
) -> list[list[torch.Tensor]]:
    """Full trace sphere blocks per primitive ([T, S, 4] per participant arm,
    then the held object over its range), batching every request per agent."""
    requests: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for prim_index, prim in enumerate(primitives):
        for agent in prim.participants:
            requests.setdefault(agent, []).append(
                (prim_index, prim.trace_of(agent))
            )

    results: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    with phase("preflight/trace-fk"):
        for agent, agent_requests in requests.items():
            lengths = [q.shape[0] for _, q in agent_requests]
            arms, tools = fk_spheres(
                agent, torch.cat([q for _, q in agent_requests], dim=0)
            )
            for (prim_index, _), arm, tool in zip(
                agent_requests,
                arms.split(lengths),
                tools.split(lengths),
            ):
                results[prim_index, agent] = arm, tool

    traces = []
    for prim_index, prim in enumerate(primitives):
        arms = [
            results[prim_index, agent][0] for agent in prim.participants
        ]
        leader_tool = results[prim_index, prim.participants[0]][1]
        pieces = list(arms)
        if prim.held_spheres is not None:
            first, last = prim.held_range
            pieces.append(held_spheres_at(
                leader_tool[first:last], prim.grasp_pose, prim.held_spheres
            ))
        traces.append(pieces)
    return traces


def _member_hits(
    problem: Problem, traces: list[torch.Tensor]
) -> list[list[bool]]:
    """All trace/member collision verdicts with one device synchronization."""
    if not traces:
        return []
    if not problem.members:
        return [[] for _ in traces]
    device = traces[0].device
    trace_sets = pad_sphere_sets(traces).unsqueeze(1)
    member_sets = pad_sphere_sets(
        [member.spheres.to(device) for member in problem.members]
    ).unsqueeze(1)
    return overlap_any(
        trace_sets, member_sets, problem.config.preflight.member_margin
    ).cpu().tolist()


def run_preflight(problem: Problem, fk_spheres: FkFn) -> None:
    """Mutates problem: sets prim.swept and prim.member_hits, extends
    extra_requires. Raises on failure."""
    issues: list[Issue] = []
    _fk_checks(problem, fk_spheres, issues)
    with phase("preflight/static"):
        _static_checks(problem, issues)
    _raise_issues(issues)


def run_preflight_static(problem: Problem) -> None:
    """FK-free half, for solves whose swept volumes are precomputed:
    the cycle/validity/reachability/continuity checks never needed FK and
    must not be skipped with it."""
    issues: list[Issue] = []
    for prim in problem.primitives():
        if prim.swept is None:
            issues.append((
                (),
                f"{prim.label} has no swept volume:"
                " pass fk_spheres or precompute prim.swept",
            ))
    with phase("preflight/static"):
        _static_checks(problem, issues)
    _raise_issues(issues)


def constraints_from_hits(
    problem: Problem, op: int, hit: list[bool], ignore: frozenset
) -> Optional[list[tuple[int, int]]]:
    """(dependent, prerequisite) pairs from per-member hit booleans, or None
    on a permanent-member hit. A hit's sound constraint is a disjunction —
    before the producer OR after the remover; pick the branch the task
    planner's schedule witnesses. This owns the ignore filter."""
    out: list[tuple[int, int]] = []
    for index, member in enumerate(problem.members):
        if index in ignore or not hit[index]:
            continue
        produced, removed = member.produced_by, member.removed_by
        if produced is not None and op < produced:
            out.append((produced, op))
        elif removed is not None:
            out.append((op, removed))
        elif produced is not None:
            out.append((produced, op))
        else:
            return None
    return out


def ordering_constraints(
    problem: Problem, op: int, spheres: torch.Tensor, ignore: frozenset
) -> Optional[list[tuple[int, int]]]:
    """The trace-vs-member fold for one realization. `spheres` is the full
    trace or swept set [S, 4]. The `not in ignore` term only short-circuits the
    clear_mask compute; constraints_from_hits owns the filter."""
    hit = [
        index not in ignore and not bool(clear_mask(
            spheres.unsqueeze(0), member.spheres,
            problem.config.preflight.member_margin,
        )[0])
        for index, member in enumerate(problem.members)
    ]
    return constraints_from_hits(problem, op, hit, ignore)


def _fk_checks(problem: Problem, fk_spheres: FkFn, issues: list[Issue]) -> None:
    config: Config = problem.config
    primitives = [
        prim
        for prim in problem.primitives()
        if not _participant_split_issues(problem, prim)
    ]

    # Swept volumes and trace-vs-member ordering constraints. The member
    # check uses the FULL trace (arm + held-object spheres): a carried
    # object sweeping a resting placement matters exactly as much as the
    # arm. Contradictions surface as requirement cycles below.
    blocks = _trace_spheres_batch(primitives, fk_spheres)
    traces = [torch.cat([block.reshape(-1, 4) for block in pieces]) for pieces in blocks]
    with phase("preflight/swept"):
        for prim, pieces in zip(primitives, blocks):
            prim.swept = reduce_swept_blocks(
                pieces, config.table.swept_voxel, config.table.swept_max_spheres
            )
    with phase("preflight/member-check"):
        hit_rows = _member_hits(problem, traces)
    for prim, hit in zip(primitives, hit_rows):
        prim.member_hits = frozenset(index for index, overlaps in enumerate(hit) if overlaps)
        constraints = constraints_from_hits(
            problem, prim.op, hit, prim.ignore_members
        )
        if constraints is None:
            issues.append(
                ((prim.op,), f"{prim.label} trace hits a permanent member")
            )
            continue
        for dependent, prerequisite in constraints:
            _add_requirement(problem, dependent, prerequisite)


def _static_checks(problem: Problem, issues: list[Issue]) -> None:
    _check_requirement_cycles(problem, issues)
    _check_primitive_contracts(problem, issues)
    _exchange_contract(problem, issues)
    before = len(issues)
    _multi_participant_contract(problem, issues)
    if len(issues) > before:
        # The participant structure is unreliable; the boundary/heuristic/
        # continuity checks below read through it.
        return
    for agent, spec in enumerate(problem.agents):
        for stage_index, stage in enumerate(spec.stages):
            if stage.manips and any(
                spec.cost.trace_time(
                    prim.trace_of(agent), prim.min_duration
                ) <= 0.0
                for prim in stage.manips
            ):
                issues.append((
                    (),
                    f"agent {agent} stage {stage_index} manipulation"
                    " must have positive cost",
                ))

    # Mode validity of the boundary configs. mode_of_or_none, never the
    # raw dict: overrides like a single-mode map must keep working.
    # The len-1 final tuple is correct by construction: the travel-final
    # convention (checked above) means stage indices never pass len-1.
    final_stages = tuple(len(spec.stages) - 1 for spec in problem.agents)
    final_mode = problem.modes.mode_of_or_none(final_stages)
    if final_mode is not None:
        # agent_done is ANY-goal: the agent needs one valid final-mode goal,
        # not all of them.
        for agent, spec in enumerate(problem.agents):
            goals = spec.stages[-1].goals
            invalid = sum(
                not bool(spec.validity.node[goal, final_mode]) for goal in goals
            )
            if invalid == len(goals):
                issues.append((
                    (),
                    f"agent {agent} has no home goal valid in the final mode"
                    f" ({invalid} of {len(goals)} invalid)",
                ))
    else:
        issues.append(((), f"final stage tuple {final_stages} missing from the mode map"))

    initial_stages = tuple(0 for _ in problem.agents)
    initial_mode = problem.modes.mode_of_or_none(initial_stages)
    if initial_mode is not None:
        for agent, spec in enumerate(problem.agents):
            if not bool(spec.validity.node[spec.start_node, initial_mode]):
                issues.append(
                    ((), f"agent {agent} start node {spec.start_node} invalid in initial mode")
                )
    else:
        issues.append(((), f"initial stage tuple {initial_stages} missing from the mode map"))

    for agent, spec in enumerate(problem.agents):
        if not sequence_reachable(spec):
            issues.append(((), f"agent {agent} stage chain unreachable from start (h=inf)"))

    # q_trace endpoint continuity per participant, else path assembly chains
    # a silent never-collision-checked teleport at the seam.
    atol = problem.config.preflight.q_trace_atol
    for prim in problem.primitives():
        for participant in prim.participants:
            nodes = problem.agents[participant].roadmap.nodes
            trace = prim.trace_of(participant)
            for label, tick, node in (
                ("q_trace[0]", 0, prim.entry_of(participant)),
                ("q_trace[-1]", -1, prim.exit_of(participant)),
            ):
                if not torch.allclose(trace[tick], nodes[node], atol=atol):
                    issues.append(
                        ((), f"op {prim.op} (agent {participant}) {label} != node {node} config")
                    )


def _check_primitive_contracts(problem: Problem, issues: list[Issue]) -> None:
    # Manip-final agents reach a past-end stage tuple the mode map cannot
    # represent (travel stages stop advancing at len-1; a manip completion
    # advances unconditionally). The convention lives on the Stage docstring.
    for agent, spec in enumerate(problem.agents):
        if spec.stages[-1].manips:
            issues.append((
                (),
                f"agent {agent} final stage has manips: manip-final agents"
                " reach a past-end stage tuple the mode map cannot represent;"
                " end every agent with a travel stage (Stage docstring)",
            ))
    for prim in problem.primitives():
        label = prim.label
        # tick == prim.ticks is legal (anchored at the trace end).
        for event in prim.events:
            if not 0 <= event.tick <= prim.ticks:
                issues.append((
                    (),
                    f"{label} {event.kind} event tick {event.tick}"
                    f" outside [0, {prim.ticks}]",
                ))
            if event.duration < 0.0:
                issues.append(((), f"{label} {event.kind} event has negative duration"))
            elif event.duration > 0.0 and (
                event.tick == 0
                or event.tick >= prim.ticks
                or not torch.equal(
                    prim.q_trace[event.tick - 1], prim.q_trace[event.tick]
                )
            ):
                issues.append(((), f"{label} timed {event.kind} event must end on a hold segment"))
        if prim.held_range is not None:
            first, last = prim.held_range
            if not 0 <= first < last <= prim.ticks:
                issues.append((
                    (),
                    f"{label} held_range {prim.held_range} violates"
                    f" 0 <= first < last <= {prim.ticks}",
                ))
            # The payload must stay in the swept certificate through the
            # detach — the same-round placement-safety argument leans on it.
            detach = next((e.tick for e in prim.events if e.kind == "detach"), None)
            if detach is not None and last < detach:
                issues.append((
                    (),
                    f"{label} held_range ends at tick {last} before the"
                    f" detach at tick {detach}: the payload must stay in"
                    " the swept certificate through the detach",
                ))


def _exchange_contract(problem: Problem, issues: list[Issue]) -> None:
    """Validate the operation-level exchange collision exemption."""
    stages: dict[int, tuple[int, Stage, Optional[Stage]]] = {}
    for agent, spec in enumerate(problem.agents):
        for index, stage in enumerate(spec.stages):
            if stage.manips:
                declarations = {prim.exchange_ops for prim in stage.manips}
                if len(declarations) > 1:
                    issues.append(((),
                                   f"op {stage.op}: realizations disagree on exchange_ops"))
                elif next(iter(declarations)) and len(stage.manips) > 1:
                    issues.append(((),
                                   f"op {stage.op}: exchange stage has multiple realizations"))
                stages[stage.op] = (agent, stage, spec.stages[index - 1] if index else None)
    for op, (agent, stage, _) in stages.items():
        exchange = stage.manips[0].exchange_ops
        if not exchange:
            continue
        if stage.chained and not stage.requires & exchange:
            issues.append(((), f"op {op}: chained exchange stage requires no counterpart op"))
        for other in sorted(exchange):
            pair = f"exchange pair (op {op}, op {other})"
            if other not in stages:
                issues.append(((), f"{pair}: op {other} has no manipulation stage"))
                continue
            o_agent, o_stage, o_previous = stages[other]
            if o_agent == agent:
                issues.append(((), f"{pair}: both ops on agent {agent}"))
                continue
            if op not in o_stage.manips[0].exchange_ops:
                issues.append(((), f"{pair}: op {other} does not list op {op} back"))
                continue
            if not (stage.chained or o_stage.chained):
                if op < other:  # mutual pair: report once
                    issues.append(((), f"{pair}: neither stage is chained"))
                continue
            if not stage.chained and o_stage.chained:
                producer = o_previous.op if o_previous is not None else None
                if producer is None:
                    issues.append(
                        ((), f"{pair}: chained op {other} has no pin-producer predecessor stage")
                    )
                elif producer not in stage.requires:
                    issues.append((
                        (),
                        f"{pair}: op {op} must require op {producer},"
                        f" the pin producer of chained op {other}",
                    ))


def _participant_split_issues(problem: Problem, prim: ManipPrimitive) -> list[str]:
    """Return participant violations that require the complete problem."""
    label = prim.label
    out = participant_shape_issues(prim)
    if out:
        return out
    if any(not 0 <= p < problem.num_agents for p in prim.participants):
        out.append(f"{label} participants {prim.participants} are not all agent indices")
        return out
    if len(prim.participants) > 2:
        out.append(f"{label} has {len(prim.participants)} participants:"
                   " 3+ participants are untested — extend the toy first")
    if prim.participant_dofs:
        for participant, dof, entry, exit in zip(
            prim.participants, prim.participant_dofs,
            prim.participant_entries, prim.participant_exits,
        ):
            roadmap = problem.agents[participant].roadmap
            if dof != roadmap.dof:
                out.append(
                    f"{label} participant {participant} dof {dof}"
                    f" != roadmap dof {roadmap.dof}"
                )
            if not (0 <= entry < roadmap.num_nodes and 0 <= exit < roadmap.num_nodes):
                out.append(f"{label} participant {participant} entry/exit outside roadmap")
    return out


def _collect_placements(
    problem: Problem, issues: list[Issue]
) -> dict[ManipPrimitive, list[tuple[int, Stage]]]:
    """Stage placements per primitive, plus the per-chain stage checks:
    alternatives agree on participants, and coupled ops with the same
    participants stay chained (a pushable participant in between would
    tear the closed chain)."""
    placements: dict[ManipPrimitive, list[tuple[int, Stage]]] = {}
    for agent, spec in enumerate(problem.agents):
        previous: Optional[tuple[int, ...]] = None
        for stage in spec.stages:
            if not stage.manips:
                continue
            for prim in stage.manips:
                placements.setdefault(prim, []).append((agent, stage))
            participants = stage.manips[0].participants
            if len({p.participants for p in stage.manips}) > 1:
                issues.append((
                    (), f"op {stage.op} (agent {agent}) stage alternatives"
                    " disagree on participants"))
            if len(participants) > 1 and participants == previous and not stage.chained:
                issues.append((
                    (), f"op {stage.op} (agent {agent}) stage must be chained:"
                    " a pushable participant between coupled ops with the same"
                    " participants would tear the closed chain"))
            previous = participants
    return placements


def _mirrored_stage_issues(
    prim: ManipPrimitive, stage_of: dict[int, Stage], issues: list[Issue]
) -> None:
    """Each participant's stage mirrors the leader's (requires/deadline/
    chained) with goals = that participant's own entry nodes."""
    leader_stage = stage_of[prim.agent]
    for participant, stage in stage_of.items():
        if stage.goals != frozenset(p.entry_of(participant) for p in stage.manips):
            issues.append((
                (), f"{prim.label} stage goals on agent {participant}'s chain are"
                f" not agent {participant}'s entry nodes"))
        for name in ("requires", "deadline", "chained"):
            if getattr(stage, name) != getattr(leader_stage, name):
                issues.append((
                    (), f"{prim.label} mirrored stages disagree on {name}"
                    f" (agent {participant} vs leader {prim.agent})"))


def _multi_participant_contract(problem: Problem, issues: list[Issue]) -> None:
    """A multi-participant primitive is ONE shared object (eq=False
    identity) sitting on exactly one mirrored stage of each participant's
    chain — mirrored requires/deadline/chained, goals = the owning agent's
    entry nodes — leader-attributed everywhere it matters (attribution
    fields, ModeMap.held), with the unsupported interactions locked out
    (exchange_ops, 3+ participants). Violations are authoring bugs, never
    skeleton-independent authoring errors."""
    placements = _collect_placements(problem, issues)

    pair_leader: dict[int, int] = {}
    for prim, holders in placements.items():
        label = prim.label
        for agent in sorted({a for a, _ in holders} - set(prim.participants)):
            issues.append((
                (), f"{label} is listed on non-participant agent {agent}'s chain"))
        shape = _participant_split_issues(problem, prim)
        issues.extend(((), text) for text in shape)
        if shape or len(prim.participants) == 1:
            continue
        pair_leader[prim.op] = prim.agent
        if prim.exchange_ops:
            issues.append((
                (), f"{label} is multi-participant with exchange_ops:"
                " unsupported combination"))
        stage_of: dict[int, Stage] = {}
        for participant in prim.participants:
            held_stages = [stage for a, stage in holders if a == participant]
            if len(held_stages) == 1:
                stage_of[participant] = held_stages[0]
            else:
                issues.append((
                    (), f"{label} appears {len(held_stages)}x on participant"
                    f" {participant}'s chain (exactly one mirrored stage each)"))
        if set(stage_of) != set(prim.participants):
            continue
        if prim is not stage_of[prim.agent].manips[0] or any(
            p.participants != prim.participants
            for stage in stage_of.values() for p in stage.manips
        ):
            continue  # mirror checks run once per stage set; disagreement reported above
        _mirrored_stage_issues(prim, stage_of, issues)

    for (agent, _mode), op in problem.modes.held.items():
        leader = pair_leader.get(op)
        if leader is not None and agent != leader:
            issues.append((
                (), f"op {op} held entry keyed to agent {agent}: a pair op's"
                f" object composes through the leader (agent {leader}) tool only"))


def _add_requirement(problem: Problem, op: int, prerequisite: int) -> None:
    if op == prerequisite:
        return
    current = problem.extra_requires.get(op, frozenset())
    problem.extra_requires[op] = current | {prerequisite}


def _check_requirement_cycles(problem: Problem, issues: list[Issue]) -> None:
    """Topologically sort ops over (stage.requires | extra_requires).
    Sequence edges come from every chain, so a shared multi-participant op
    placed inconsistently across its participants' chains is a cycle."""
    requires: dict[int, set[int]] = {}
    for spec in problem.agents:
        for stage in spec.stages:
            if not stage.manips:
                continue
            op = stage.op
            requires[op] = set(stage.requires) | set(
                problem.extra_requires.get(op, frozenset())
            )
    # Same-agent sequence order is implicit: earlier ops precede later.
    for spec in problem.agents:
        agent_ops = [s.op for s in spec.stages if s.manips]
        for earlier, later in zip(agent_ops, agent_ops[1:]):
            requires.setdefault(later, set()).add(earlier)
    marked: dict[int, int] = {}  # 0 = visiting, 1 = done
    stack: list[int] = []  # the visiting chain, for cycle extraction

    def visit(op: int) -> Optional[list[int]]:
        """None below op = acyclic; else the ops of the detected cycle."""
        if marked.get(op) == 1:
            return None
        if marked.get(op) == 0:
            return stack[stack.index(op):]
        marked[op] = 0
        stack.append(op)
        for dep in requires.get(op, ()):
            cycle = visit(dep)
            if cycle is not None:
                return cycle
        stack.pop()
        marked[op] = 1
        return None

    for op in requires:
        cycle = visit(op)
        if cycle is not None:
            # Keep every member in the diagnostic for the rejected skeleton.
            chain = " -> ".join(str(o) for o in cycle + cycle[:1])
            issues.append((tuple(cycle),
                           f"ordering constraints are cyclic around op {cycle[0]} ({chain})"))
            return


def unreachable_stages(spec) -> list[tuple[int, list[int]]]:
    """The agent's stages no roadmap path reaches from the end of the previous one, through
    edges valid in some mode the stage can occur in (Stage.modes), each with the nodes it
    starts from. Those modes cover every state the search can visit, so an unreachable stage
    proves the problem infeasible on this roadmap before any search."""
    roadmap, sources, unreachable = spec.roadmap, [spec.start_node], []
    for index, stage in enumerate(spec.stages):
        if stage.modes is not None and not stage.modes:
            raise PreflightError(f"agent {spec.agent}: stage {index} has no reachable mode")
        valid, enabled = spec.usable(stage.modes)
        valid = valid.tolist()
        reached = roadmap.reachable([node for node in sources if valid[node]], enabled)
        if not any(reached[goal] and valid[goal] for goal in stage.goals):
            unreachable.append((index, list(sources)))
        sources = [prim.exit_of(spec.agent) for prim in stage.manips] if stage.manips else list(stage.goals)
    return unreachable
