# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""End-to-end LaCAM on toy worlds, verified with independent geometry."""
import dataclasses
import itertools

import pytest
import torch

from cuarms.candidates import Candidate, Edge, Manip, Wait
from cuarms.lacam import HLNode, LaCAM, RoundPlanKey
from cuarms.pibt import run_round
from cuarms.preflight import run_preflight
from cuarms.problem import Event, Problem, ManipPrimitive, Member, ModeMap, Stage
from cuarms.solve import solve
from toy import (
    RADIUS,
    agent_spec,
    expand_node as _expand,
    lift_primitive,
    line_with_siding,
    min_separation,
    toy_fk,
    toy_config,
    trivial_modes,
)


def test_head_on_swap_uses_siding():
    roadmap, siding = line_with_siding()
    config = toy_config()
    last = roadmap.nodes.shape[0] - 2  # last line node (node before siding id)
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config),
        agent_spec(roadmap, 4, [Stage(goals=frozenset([0]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)
    result = solve(problem)
    assert result.stats.solved, "head-on swap must be solvable via the siding"
    assert result.stats.termination == "solved"
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[4])
    assert result.plan.paths[1][-1].allclose(roadmap.nodes[0])
    assert min_separation(result.plan.paths) >= 2 * RADIUS


def test_multi_goal_stage():
    roadmap, _ = line_with_siding()
    config = toy_config()
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([3, 4])), Stage(goals=frozenset([0]))], config),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(1, [2]), config=config)
    result = solve(problem)
    assert result.stats.solved
    # Visited one of the mid goals, then returned home.
    xs = result.plan.paths[0][:, 0]
    assert float(xs.max()) >= 0.3 * 3 - 1e-5
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[0])


def test_multi_goal_min_duration_stage_holds_wall_time():
    # Weld-style hold: a multi-goal stage carries one still-trace primitive
    # PER goal node (anchored wherever the search arrives); min_duration must
    # survive retiming as a wall-time floor instead of compressing to zero.
    from cuarms.retime import retime

    roadmap, _ = line_with_siding()
    config = toy_config()
    prims = tuple(
        ManipPrimitive(
            agent=0,
            op=7,
            entry_node=n,
            exit_node=n,
            q_trace=roadmap.nodes[n].unsqueeze(0).repeat(2, 1),
            min_duration=0.5,
        )
        for n in (3, 4)
    )
    specs = [
        agent_spec(
            roadmap, 0,
            [Stage(goals=frozenset([3, 4]), manips=prims), Stage(goals=frozenset([0]))],
            config,
        ),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(1, [2]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    assert (0, 0) in result.plan.stage_completion_rounds
    assert len(result.plan.time_floors) == 1 and result.plan.time_floors[0].seconds == 0.5
    baseline = retime(dataclasses.replace(result.plan, time_floors=()), [specs[0].cost], dt=0.05)
    plan = retime(result.plan, [specs[0].cost], dt=0.05)
    # Single agent: nothing overlaps the hold, so it adds exactly 0.5 s.
    assert abs(plan.makespan - (baseline.makespan + 0.5)) < 1e-5
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[0])


def _pick_primitive(roadmap, agent, anchor, op=0):
    """toy.lift_primitive stamped with the close event the manip tests assert on."""
    return lift_primitive(roadmap, anchor, op=op, agent=agent,
                          events=(Event(tick=1, kind="close"),))


def test_manip_stage_completes_and_blocks_other_agent():
    roadmap, siding = line_with_siding()
    config = toy_config()
    prim = _pick_primitive(roadmap, agent=0, anchor=2)
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([0]))], config, num_modes=2),
        agent_spec(roadmap, 4, [Stage(goals=frozenset([4]))], config, num_modes=2, agent=1),
    ]
    import itertools

    combos = {c: (1 if c[0] >= 1 else 0) for c in itertools.product(range(3), range(2))}
    modes = ModeMap(num_modes=2, mode_of_stages=combos, held={})
    problem = Problem(agents=specs, modes=modes, config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    assert (0, 0) in result.plan.stage_completion_rounds
    assert any(event.kind == "close" for _, _, event in result.plan.events)
    assert min_separation(result.plan.paths) >= 2 * RADIUS
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[0])


def test_finished_agent_candidates_score_zero_and_keep_motion():
    # Scoring-only contract at the expansion level: a finished agent
    # (stages[agent] >= len(stages)) enumerates its normal travel set with
    # h == 0 everywhere — pure wait first, never wait-only.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pick_primitive(roadmap, agent=0, anchor=2)
    spec = agent_spec(roadmap, 2, [Stage(goals=frozenset([2]), manip=prim)], config)
    problem = Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config)
    search = LaCAM(problem, config)
    node = HLNode(
        config=(2,), stages=(1,), parent=None, chosen_from_parent=None,
        priorities=[0.0], agent_order=[0],
    )
    search.ensure_expanded(node)
    cands = node.round_state.candidates[0]
    assert cands[0].is_pure_wait
    assert all(c.end_h == 0.0 for c in cands)
    assert any(not c.is_pure_wait for c in cands)


def test_finished_agent_parks_when_last_stage_exit_differs():
    # Reproduction: a manip with exit != entry. The clamped last-stage h
    # row steered the finished agent back toward the stale entry node every
    # round; scored h == 0 it parks at the exit. preflight rejects manip-final
    # problems in preflight, so the solve-level shape ends with a travel
    # stage at the exit (the direct-LaCAM tests keep manip-final expansion
    # covered).
    roadmap, _ = line_with_siding()
    config = toy_config()
    trace = torch.stack([roadmap.nodes[1], roadmap.nodes[0]])
    prim = ManipPrimitive(agent=0, op=0, entry_node=1, exit_node=0, q_trace=trace)
    specs = [
        agent_spec(
            roadmap, 1,
            [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([0]))],
            config,
        ),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([2]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 1]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    assert result.stats.rounds == 2  # converges; no post-completion wandering
    budget = result.stats.round_ticks
    done_round = result.plan.stage_completion_rounds[(0, 0)]
    tail = result.plan.paths[0][1 + (done_round + 1) * budget :]
    assert tail.allclose(roadmap.nodes[0].expand_as(tail))


def test_finished_agent_is_pushed_off_a_corridor():
    # A finished agent (stages[0] past the end) parked mid-line must stay a
    # full PIBT citizen: the working agent's corridor runs through its park
    # node, so priority inheritance pushes it aside and the round still
    # succeeds — a wait-only finished agent would leave the inheritor only
    # backtracking and wedge the line.
    roadmap, siding = line_with_siding()
    config = toy_config()
    prim = _pick_primitive(roadmap, agent=0, anchor=3)
    specs = [
        agent_spec(roadmap, 3, [Stage(goals=frozenset([3]), manip=prim)], config),
        agent_spec(roadmap, 2, [Stage(goals=frozenset([5]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)
    search = LaCAM(problem, config)
    node = HLNode(
        config=(3, 2), stages=(1, 0), parent=None, chosen_from_parent=None,
        priorities=[0.0, 1.0], agent_order=[1, 0],
    )
    search.ensure_expanded(node)
    assert run_round(node.round_state, node.agent_order, [1.0, 2.0])
    cand0 = node.round_state.candidates[0][node.round_state.committed[0]]
    cand1 = node.round_state.candidates[1][node.round_state.committed[1]]
    assert cand1.end_node == 4  # the corridor cleared for real progress
    assert not cand0.is_pure_wait  # pushed, not parked
    # Minimal displacement: exactly one non-wait slot, off the corridor.
    assert sum(not isinstance(slot, Wait) for slot in cand0.slots) == 1
    assert cand0.end_node == siding  # the siding node, off the line


def test_done_agent_yields_priority_in_child_rounds():
    # _child_priorities anti-starvation: a done agent drops to its priority
    # fraction while unfinished agents accumulate +1 per round, so from
    # round 2 the working agent orders FIRST and pushes the parked one off
    # its corridor — every committed round is fresh (revisits == 0) and the
    # plan converges in 3 rounds. Inverted branches order the done agent
    # first, park it on the corridor, and re-commit the same joint state
    # through constraint-tree churn.
    roadmap, siding = line_with_siding()
    config = toy_config()
    prim = _pick_primitive(roadmap, agent=0, anchor=3)
    specs = [
        # Travel-final; the siding is also a goal so the pushed agent
        # stays done there instead of steering back onto the corridor.
        agent_spec(
            roadmap, 3,
            [Stage(goals=frozenset([3]), manip=prim), Stage(goals=frozenset([3, siding]))],
            config,
        ),
        agent_spec(roadmap, 0, [Stage(goals=frozenset([5]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 1]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    assert result.stats.rounds == 3 and result.stats.revisits == 0
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[siding])  # pushed clear
    assert result.plan.paths[1][-1].allclose(roadmap.nodes[5])
    assert min_separation(result.plan.paths) >= 2 * RADIUS


def test_round_plan_cache_distinguishes_manip_allowed():
    # RoundPlanKey discipline: expansions identical except manip_allowed
    # (flipped by the OTHER agent completing a prerequisite op) must not
    # share a plan — the blocked one has no manip candidate.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim0 = _pick_primitive(roadmap, agent=0, anchor=2, op=0)
    prim1 = _pick_primitive(roadmap, agent=1, anchor=4, op=1)
    specs = [
        dataclasses.replace(
            agent_spec(
                roadmap, 0,
                [Stage(goals=frozenset([2]), manip=prim0, requires=frozenset([1])),
                 Stage(goals=frozenset([0]))],
                config,
            ),
            yield_node=0,
        ),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([4]), manip=prim1), Stage(goals=frozenset([5]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 2]), config=config)
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)
    _expand(search, (2, 5), (0, 0))  # op 1 pending: agent 0 blocked
    _expand(search, (2, 5), (0, 1))  # op 1 done: agent 0 may manip
    blocked = search._round_plan_cache[RoundPlanKey(0, 2, 0, 0, 0, False)]
    allowed = search._round_plan_cache[RoundPlanKey(0, 2, 0, 0, 0, True)]
    assert not any(c.manip for c in blocked.candidates)
    assert any(c.manip for c in allowed.candidates)
    assert blocked.candidates[0].end_node == 0
    assert any(c.is_pure_wait for c in blocked.candidates)
    yield_cost = search._yield_cost(0, 0)
    assert all(c.end_h == yield_cost[c.end_node] for c in blocked.candidates)
    assert len(blocked.candidates) <= config.search.select.k_top
    assert blocked.transitions is allowed.transitions is None


def test_round_plan_cache_distinguishes_successor_mode():
    # Same (agent, node, stage, mode, manip_allowed); the successor mode is
    # flipped by the OTHER agent's stage, so the two expansions must occupy
    # distinct cache entries (post-manip validity may differ per mode).
    import itertools

    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pick_primitive(roadmap, agent=0, anchor=3)
    specs = [
        agent_spec(
            roadmap, 3,
            [Stage(goals=frozenset([3]), manip=prim), Stage(goals=frozenset([4]))],
            config, num_modes=2,
        ),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([5]))], config, num_modes=2, agent=1),
    ]
    combos = {
        c: (1 if c[0] >= 1 and c[1] >= 1 else 0)
        for c in itertools.product(range(3), range(2))
    }
    modes = ModeMap(num_modes=2, mode_of_stages=combos, held={})
    problem = Problem(agents=specs, modes=modes, config=config)
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)
    _expand(search, (3, 5), (0, 0))  # advancing agent 0 alone -> mode 0
    _expand(search, (3, 5), (0, 1))  # advancing agent 0 alone -> mode 1
    plan_a = search._round_plan_cache[RoundPlanKey(0, 3, 0, 0, 0, True)]
    plan_b = search._round_plan_cache[RoundPlanKey(0, 3, 0, 0, 1, True)]
    assert plan_a is not plan_b


def test_termination_reasons():
    roadmap, _ = line_with_siding()

    def build(**overrides):
        config = toy_config(**overrides)
        spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config)
        problem = Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config)
        return LaCAM(problem, config)

    search = build(time_limit=-1.0)
    assert search.solve((0,)) is None and search.termination == "timeout"
    search = build(max_hl_nodes=0)
    assert search.solve((0,)) is None and search.termination == "hl_node_limit"
    search = build()
    assert search.solve((0,)) is not None and search.termination == "solved"


def test_termination_exhausted_on_unreachable_goal():
    from cuarms.roadmap import build_roadmap
    from toy import toy_roadmap_config

    forced = torch.tensor([[0.0, 0.0], [10.0, 0.0]])  # too far apart to link
    roadmap = build_roadmap(
        forced, torch.zeros((0, 2)),
        lambda q: torch.ones(q.shape[0], dtype=torch.bool), toy_roadmap_config(),
    )
    config = toy_config()
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([1]))], config)
    problem = Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config)
    search = LaCAM(problem, config)
    assert search.solve((0,)) is None and search.termination == "exhausted"


def _crossing_problem(config):
    """Two-robot head-on swap on the line-with-siding (travel only)."""
    roadmap, _ = line_with_siding()
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config),
        agent_spec(roadmap, 4, [Stage(goals=frozenset([0]))], config, agent=1),
    ]
    return Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)


def _blocked_arch_problem(config):
    """Single robot; validity blocks the middle line edges so every plan
    climbs the arch — path choices on the arch differ in cost."""
    from cuarms.roadmap import build_roadmap
    from toy import toy_roadmap_config

    line = torch.stack(
        [torch.arange(6, dtype=torch.float32) * 0.3, torch.zeros(6)], dim=1
    )
    arch = torch.tensor([[0.45, 0.30], [0.75, 0.30], [1.05, 0.30]])
    roadmap = build_roadmap(
        torch.cat([line, arch]), torch.zeros((0, 2)),
        lambda q: torch.ones(q.shape[0], dtype=torch.bool), toy_roadmap_config(),
    )
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([5]))], config)
    q_from, q_to = roadmap.nodes[roadmap.edge_from], roadmap.nodes[roadmap.edge_to]
    on_line = (q_from[:, 1] == 0) & (q_to[:, 1] == 0)
    inner = (
        (q_from[:, 0] > 0.15) & (q_to[:, 0] > 0.15)
        & (q_from[:, 0] < 1.35) & (q_to[:, 0] < 1.35)
    )
    spec.validity.edge[on_line & inner, 0] = False
    return Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config)


def test_optimize_integer_f_admissible_along_incumbent_chain():
    """Admissibility in the integer f currency (successor of the
    seconds-era bound test; the intent — an inadmissible f anywhere on the
    best chain would prune it away — survives): (1) f = g + h along the
    incumbent's chain never exceeds the incumbent's f (h is admissible, g
    is the exact tick cost of the chain); (2) the incumbent's f is the
    recorded upper, at or above the root lower bound; (3) a committed
    min_duration dwell adds SECONDS, never rounds — the same problem with
    a 10x dwell reports the SAME lower bound AND the same incumbent f
    (dwells are retime-level TimeFloors, deliberately unpriced). Cases
    cover travel-only, a dwell alongside a traveller, a manip trace
    parking an epsilon off its exit node, and w_soc > 0 (both f channels
    live)."""

    roadmap, _ = line_with_siding()
    base = toy_config(optimize=True)
    soc = dataclasses.replace(
        base, cost=dataclasses.replace(base.cost, weights=(1.0, 1.0))
    )

    def still_prim(min_duration):
        return ManipPrimitive(
            agent=0, op=0, entry_node=2, exit_node=2,
            q_trace=roadmap.nodes[2].unsqueeze(0).repeat(3, 1),
            min_duration=min_duration,
        )

    def offset_prim(min_duration):
        # q_trace endpoint offset 5e-5 from the exit node — inside
        # preflight's q_trace_atol (1e-4), so the round after the manip
        # really starts an epsilon off roadmap.nodes[exit_node].
        return ManipPrimitive(
            agent=0, op=0, entry_node=2, exit_node=2,
            q_trace=torch.stack(
                [roadmap.nodes[2], roadmap.nodes[2], roadmap.nodes[2] + 5e-5]
            ),
            min_duration=min_duration,
        )

    def swap(config, min_duration):
        # Two-robot head-on swap: travel only, no floors.
        return [
            agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config),
            agent_spec(roadmap, 4, [Stage(goals=frozenset([0]))], config, agent=1),
        ], [1, 1]

    def dwell(config, min_duration, make=still_prim):
        # Weld-style dwell alongside a traveller: a round-local floor.
        return [
            agent_spec(
                roadmap, 0,
                [Stage(goals=frozenset([2]), manip=make(min_duration)),
                 Stage(goals=frozenset([0]))],
                config,
            ),
            agent_spec(roadmap, 5, [Stage(goals=frozenset([4]))], config, agent=1),
        ], [2, 1]

    def offset_dwell(config, min_duration):
        return dwell(config, min_duration, make=offset_prim)

    cases = [
        (base, swap, False),
        (base, dwell, True),
        (base, offset_dwell, True),
        (soc, dwell, True),
    ]
    for config, build, has_dwell in cases:
        outcomes = []
        for min_duration in (0.5, 5.0):
            specs, stage_counts = build(config, min_duration)
            problem = Problem(
                agents=specs, modes=trivial_modes(2, stage_counts), config=config
            )
            run_preflight(problem, toy_fk)
            search = LaCAM(problem, config)
            starts = tuple(spec.start_node for spec in specs)
            node = search.solve(starts)
            assert node is not None
            # (2) Snapshot + honesty: the incumbent's own integer f is the
            # recorded upper; the root bound never exceeds it.
            assert search.incumbent_rounds is not None
            assert node.f == search.stats.upper_bound
            assert search.stats.lower_bound <= node.f + 1e-9
            assert search.stats.gap >= -1e-9
            # (1) f <= the incumbent's f on every chain node: any
            # completion through the node costs at least f, and the
            # incumbent completes through all of them.
            walk = node
            while walk is not None:
                assert walk.f <= node.f + 1e-9
                walk = walk.parent
            outcomes.append((search.stats.lower_bound, search.stats.upper_bound))
        # (3) Dwell magnitude changes NOTHING in the integer currency.
        assert outcomes[0] == outcomes[1]
        if not has_dwell:
            continue
        # The dwell really participates: the assembled snapshot carries
        # its TimeFloor (seconds live in retime, not in the search).
        from cuarms.segments import assemble_segments, flatten_rounds

        snap_seq, _, _ = flatten_rounds(problem, search.incumbent_rounds, starts)
        assert assemble_segments(problem, snap_seq).time_floors


def _team_active_slots(rounds) -> int:
    """Independent recount of the makespan currency: slot indices where
    any agent moves (team-stationary slots retime to zero wall time)."""
    total = 0
    for chosen in rounds:
        width = max(len(cand.slots) for cand in chosen)
        total += sum(
            1
            for s in range(width)
            if any(
                s < len(cand.slots) and not isinstance(cand.slots[s], Wait)
                for cand in chosen
            )
        )
    return total


def _reference_candidate_distance(search, agent, cand) -> float:
    total = 0.0
    for slot in cand.slots:
        if isinstance(slot, Edge):
            total += search._edge_dist[agent][slot.edge]
        elif isinstance(slot, Manip):
            key = (agent, id(slot.prim))
            value = search._manip_dist.get(key)
            if value is None:
                value = search.problem.agents[agent].cost.path_distance(
                    slot.prim.q_trace
                )
            total += value
    return total


def _reference_edge_cost(search, chosen, config, stages) -> float:
    cost = search._w_mk * float(_team_active_slots([chosen]))
    if search._soc_terms is not None:
        total = 0.0
        for agent, cand in enumerate(chosen):
            done = search._slot_h[agent].h(stages[agent], config[agent]) == 0.0
            total += float(
                max(
                    (
                        index + 1
                        for index, slot in enumerate(cand.slots)
                        if not isinstance(slot, Wait)
                    ),
                    default=0,
                )
                if done
                else len(cand.slots)
            )
        cost += search._w_soc * total
    if search._dist_h is not None:
        total = 0.0
        for agent, cand in enumerate(chosen):
            total += _reference_candidate_distance(search, agent, cand)
        cost += search._w_sod * total
    return cost


@pytest.mark.parametrize("num_agents", range(1, 5))
@pytest.mark.parametrize(
    "weights",
    ((1, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1)),
)
def test_candidate_transition_pricing_matches_scalar_reference_bitwise(
    num_agents, weights
):
    roadmap, _ = line_with_siding()
    base = toy_config(optimize=True)
    config = dataclasses.replace(
        base, cost=dataclasses.replace(base.cost, weights=weights)
    )
    prims = [
        ManipPrimitive(
            agent=agent,
            op=agent,
            entry_node=2,
            exit_node=2,
            q_trace=roadmap.nodes[2].unsqueeze(0).repeat(3, 1),
        )
        for agent in range(num_agents)
    ]
    specs = [
        agent_spec(
            roadmap,
            0,
            [
                Stage(goals=frozenset([2]), manip=prims[agent]),
                Stage(goals=frozenset([2])),
                Stage(goals=frozenset([2 if agent % 2 == 0 else 4])),
            ],
            config,
            agent=agent,
        )
        for agent in range(num_agents)
    ]
    problem = Problem(
        agents=specs,
        modes=trivial_modes(num_agents, [3] * num_agents),
        config=config,
    )
    search = LaCAM(problem, config, verbose=False)
    end_0, end_1 = (int(roadmap.edge_to[edge]) for edge in (0, 1))
    prepared = []
    for agent, prim in enumerate(prims):
        if search._dist_h is not None:
            search._edge_dist[agent][0] = float.fromhex("0x1.0000000000000p+52")
            search._edge_dist[agent][1] = float.fromhex("0x1.0000000000000p-52")
        search._manip_dist[(agent, id(prim))] = float.fromhex(
            "0x1.0000000000000p-40"
        )
        candidates = [
            Candidate((Wait(0), Wait(0), Wait(0)), 0, 0.0),
            Candidate(
                (Edge(0, end_0), Wait(end_0), Edge(1, end_1)), end_1, 0.0
            ),
            Candidate((Edge(1, end_1), Wait(end_1), Wait(end_1)), end_1, 0.0),
            Candidate((Manip(prim, 7),), 2, 0.0),
        ]
        agent_prepared = []
        for cand in candidates:
            transition = search._candidate_transition(agent, 0, cand)
            reference_stage = 0
            if cand.manip is not None:
                assert cand.manip in specs[agent].stages[reference_stage].manips
                reference_stage += 1
            while (
                reference_stage < len(specs[agent].stages) - 1
                and not specs[agent].stages[reference_stage].manips
                and cand.end_node in specs[agent].stages[reference_stage].goals
            ):
                reference_stage += 1
            assert transition.end_stage == reference_stage
            assert transition.done_at_end == search.agent_done(
                agent, reference_stage, cand.end_node
            )
            mask = sum(
                1 << index
                for index, slot in enumerate(cand.slots)
                if not isinstance(slot, Wait)
            )
            assert transition.active_slot_mask == mask
            loss_slots = mask.bit_length() if transition.done_at_end else len(cand.slots)
            expected_loss = float(loss_slots) if search._soc_terms else 0.0
            expected_dist = (
                0.0
                if search._dist_h is None
                else _reference_candidate_distance(search, agent, cand)
            )
            assert transition.loss_slots.hex() == expected_loss.hex()
            assert transition.distance.hex() == expected_dist.hex()
            agent_prepared.append((cand, transition))
        prepared.append(agent_prepared)
    parent = HLNode(
        (0,) * num_agents,
        (0,) * num_agents,
        None,
        None,
        [agent + 0.25 for agent in range(num_agents)],
        list(range(num_agents)),
    )
    for selected in itertools.product(*prepared):
        chosen = [item[0] for item in selected]
        transitions = [item[1] for item in selected]
        new_config = tuple(cand.end_node for cand in chosen)
        new_stages = search._advance_stages(
            new_config, (0,) * num_agents, chosen
        )
        assert tuple(transition.end_stage for transition in transitions) == new_stages
        assert search._edge_cost(transitions).hex() == _reference_edge_cost(
            search, chosen, new_config, new_stages
        ).hex()
        assert search._prepared_child_priorities(
            parent, transitions
        ) == search._child_priorities(parent, new_config, new_stages)
    if num_agents == 1:
        edge = next(e for e in roadmap.out_edges[1] if int(roadmap.edge_to[e]) == 2)
        for cand, mask in (
            (Candidate((Wait(2),) * 3, 2, 0.0), 0),
            (Candidate((Wait(1), Edge(edge, 2), Wait(2)), 2, 0.0), 2),
        ):
            transition = search._candidate_transition(0, 1, cand)
            assert (transition.end_stage, transition.done_at_end) == (2, True)
            assert transition.active_slot_mask == mask
            expected_loss = float(mask.bit_length()) if search._soc_terms else 0.0
            assert transition.loss_slots == expected_loss
            assert search._edge_cost([transition]).hex() == _reference_edge_cost(
                search, [cand], (2,), (2,)
            ).hex()
    if num_agents == 1 and weights == (1, 1, 1):
        node = HLNode((0,), (0,), None, None, [0.0], [0])
        cached = search._agent_round(0, node)
        assert cached is search._agent_round(0, node)
        assert cached[0].transitions == tuple(
            search._candidate_transition(0, 0, cand)
            for cand in cached[0].candidates
        )
    if num_agents == 2 and weights == (1, 1, 1):
        node = HLNode((0, 0), (0, 0), None, None, [0.0, 0.0], [0, 1])
        search.ensure_expanded(node)
        assert node.transition_rows is not None
        assert all(
            row is search._agent_round(agent, node)[0].transitions
            for agent, row in enumerate(node.transition_rows)
        )


def test_optimize_active_slots_never_worse_and_stats_honest():
    """DFBnB (optimize=True) on the toy arch/crossing problems returns a
    plan with at most as many team-active slots as the satisficing dive
    commits, reports an honest lower bound (in slot-f units), and
    terminates with a recognized reason."""
    for build in (_crossing_problem, _blocked_arch_problem):
        active = {}
        for optimize in (False, True):
            problem = build(toy_config(optimize=optimize))
            result = solve(problem, fk_spheres=toy_fk, verbose=False)
            assert result.stats.solved
            active[optimize] = _team_active_slots(result.rounds)
            if optimize:
                assert result.stats.termination in {
                    "optimal", "timeout", "hl_node_limit", "exhausted"
                }
                assert result.stats.solutions_found >= 1
                # The incumbent is priced by its own integer f: upper =
                # lower + gap, and with default weights (1, 0) upper IS
                # the plan's team-active slot count.
                assert result.stats.upper_bound == active[True]
                assert result.stats.lower_bound <= result.stats.upper_bound + 1e-9
                assert result.stats.gap == result.stats.upper_bound - result.stats.lower_bound
        assert active[True] <= active[False]


def test_optimize_deterministic_under_node_budget():
    """Iterations-bounded optimize runs (huge time_limit, fixed
    max_hl_nodes and seed) make no wall-clock-dependent decision: two runs
    return bit-identical incumbent costs and search counters."""
    from cuarms.retime import plan_cost

    outcomes = []
    for _ in range(2):
        problem = _crossing_problem(
            toy_config(optimize=True, time_limit=1e9, max_hl_nodes=200)
        )
        result = solve(problem, fk_spheres=toy_fk, verbose=False)
        assert result.stats.solved
        models = [spec.cost for spec in problem.agents]
        outcomes.append((
            plan_cost(result.plan, models),
            result.stats.upper_bound,
            result.stats.hl_expansions,
            result.stats.solutions_found,
            result.stats.termination,
        ))
    assert outcomes[0] == outcomes[1]


def test_optimize_returns_incumbent_snapshot():
    """The rounds solve() returns are the incumbent SNAPSHOT recorded with
    upper (solve.py assembles the plan of record from it, never through
    parents). rewrite() may repoint chains, but every relaxation that
    improves the incumbent refreshes the snapshot alongside
    parent/chosen_from_parent, so reconstructing the returned incumbent's
    chain always reproduces it."""
    from cuarms.lacam import reconstruct

    result = solve(
        _crossing_problem(toy_config(optimize=True)),
        fk_spheres=toy_fk, verbose=False,
    )
    assert result.stats.solved
    # Identical deterministic search, driven directly for introspection.
    problem = _crossing_problem(toy_config(optimize=True))
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, problem.config)
    node = search.solve(tuple(spec.start_node for spec in problem.agents))
    assert node is not None
    assert result.rounds == search.incumbent_rounds  # snapshot returned
    assert reconstruct(node) == search.incumbent_rounds  # snapshot in sync
    # Weights (1, 0): g = the incumbent's team-active slot count.
    assert node.g == _team_active_slots(search.incumbent_rounds)


def test_optimize_soc_loss_excludes_dwell():
    """The SoC loss channel prices SLOTS, never seconds: a manip costs 1
    (its min_duration dwell is a retime-level TimeFloor), so scaling a
    dwell 100x changes neither the lower bound nor the incumbent's f, and
    the gap is never negative (no false optimal). One robot, weights
    (1, 1): both f channels are live and integer-valued."""
    roadmap, _ = line_with_siding()
    base = toy_config(optimize=True)
    config = dataclasses.replace(
        base, cost=dataclasses.replace(base.cost, weights=(1.0, 1.0))
    )
    outcomes = []
    for min_duration in (0.05, 5.0):
        prim = ManipPrimitive(
            agent=0, op=0, entry_node=2, exit_node=2,
            q_trace=roadmap.nodes[2].unsqueeze(0).repeat(3, 1),
            min_duration=min_duration,
        )
        specs = [
            agent_spec(
                roadmap, 0,
                # Final travel stage already satisfied at the manip's exit:
                # the robot never moves after the dwell.
                [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([2]))],
                config,
            ),
        ]
        problem = Problem(agents=specs, modes=trivial_modes(1, [2]), config=config)
        result = solve(problem, fk_spheres=toy_fk, verbose=False)
        assert result.stats.solved
        assert result.stats.gap >= -1e-9
        assert result.stats.upper_bound == result.stats.lower_bound + result.stats.gap
        # Integer currency: both bounds are whole units.
        assert result.stats.lower_bound == round(result.stats.lower_bound)
        assert result.stats.upper_bound == round(result.stats.upper_bound)
        outcomes.append((result.stats.lower_bound, result.stats.upper_bound))
    assert outcomes[0] == outcomes[1]  # dwells add seconds, not slots


def test_optimize_weight_validation():
    """optimize_weight is validated at LaCAM construction (optimize mode
    only): w < 1 is meaningless, and w > 1 under the ID driver would
    mislabel a bounded result optimal. Satisficing ignores the knob."""
    import pytest

    def build(**overrides):
        config = toy_config(**overrides)
        return _crossing_problem(config), config

    for overrides in (
        dict(optimize=True, optimize_weight=0.5),
        dict(optimize=True, optimize_weight=1.5, optimize_strategy="id"),
    ):
        problem, config = build(**overrides)
        with pytest.raises(ValueError):
            LaCAM(problem, config)
    # Satisficing never reads the weight (documented optimize-mode-only).
    problem, config = build(optimize=False, optimize_weight=2.0)
    LaCAM(problem, config)


def test_optimize_weight_bounded_certificate_within_band():
    """w = 1.5 on the crossing toy (true optimum established by the w = 1
    run's optimality certificate): terminates via a certificate labeled
    "bounded" — NEVER "optimal" — with suboptimality_bound = bound_ratio =
    1.5, the TRUE f(root) lower bound unchanged, and the incumbent's cost
    inside [C*, w*C*]."""
    exact = solve(
        _crossing_problem(toy_config(optimize=True)),
        fk_spheres=toy_fk, verbose=False,
    )
    assert exact.stats.termination == "optimal"
    assert exact.stats.suboptimality_bound == 0.0  # w = 1: exact, no w-bound
    assert exact.stats.bound_ratio == 1.0
    c_star = exact.stats.upper_bound

    bounded = solve(
        _crossing_problem(toy_config(optimize=True, optimize_weight=1.5)),
        fk_spheres=toy_fk, verbose=False,
    )
    assert bounded.stats.solved
    assert bounded.stats.termination == "bounded"
    assert bounded.stats.suboptimality_bound == 1.5
    assert bounded.stats.bound_ratio == 1.5
    # The reported lower bound stays the TRUE f(root) (identical relaxation),
    # and gap stays the honest interval width U - f(root).
    assert bounded.stats.lower_bound == exact.stats.lower_bound
    assert bounded.stats.gap == bounded.stats.upper_bound - bounded.stats.lower_bound
    # The certificate's promise: C* <= U <= w * C*.
    assert c_star - 1e-9 <= bounded.stats.upper_bound <= 1.5 * c_star + 1e-9


def test_optimize_weight_incumbent_is_best_found(monkeypatch):
    """w = 2: the returned incumbent is the BEST goal recorded — never
    worse than the search's own first (dive) solution, which is what a
    satisficing accept of this search would have kept (the exact-seconds
    accept gate is downstream; the search must hand it its best find)."""
    recorded = []
    original = LaCAM._record_incumbent

    def spy(self, node):
        recorded.append(node.f)
        return original(self, node)

    monkeypatch.setattr(LaCAM, "_record_incumbent", spy)
    for build in (_crossing_problem, _blocked_arch_problem):
        recorded.clear()
        result = solve(
            build(toy_config(optimize=True, optimize_weight=2.0)),
            fk_spheres=toy_fk, verbose=False,
        )
        assert result.stats.solved
        assert recorded, "w = 2 must still record incumbents"
        # Every record strictly improves; the returned plan is the last/best
        # — in particular never worse than the dive's first solution.
        assert result.stats.upper_bound == min(recorded) == recorded[-1]
        assert result.stats.upper_bound <= recorded[0]
        # Weights (1, 0, 0): upper = the plan's team-active slot count.
        assert result.stats.upper_bound == _team_active_slots(result.rounds)


def test_optimize_tail_telemetry():
    """Every incumbent record stamps last_improvement_seconds (relative to
    solve start), so the proof tail = search_seconds -
    last_improvement_seconds is well-defined; satisficing solves (no
    incumbents) leave it 0."""
    result = solve(
        _crossing_problem(toy_config(optimize=True)),
        fk_spheres=toy_fk, verbose=False,
    )
    assert result.stats.solutions_found >= 1
    assert 0.0 < result.stats.last_improvement_seconds <= result.stats.search_seconds
    plain = solve(
        _crossing_problem(toy_config()), fk_spheres=toy_fk, verbose=False
    )
    assert plain.stats.last_improvement_seconds == 0.0


def _exact_blended_rounds_cost(search, problem, starts, rounds) -> float:
    """Independent recomputation of a rounds plan's exact blended search
    cost — w_mk * team-active slots + w_soc * loss slots + w_sod * slot
    distances — priced straight off the chosen candidates and the cost
    model, never through the search's g/edge-cost accounting (the thing
    under test)."""
    from cuarms.candidates import Edge, Manip

    w_mk, w_soc, w_sod = problem.config.cost.weights
    num_agents = problem.num_agents
    stages = search._advance_stages(
        starts, tuple(0 for _ in range(num_agents)), [None] * num_agents
    )
    loss = dist = 0.0
    for chosen in rounds:
        config = tuple(cand.end_node for cand in chosen)
        transitions = [
            search._candidate_transition(agent, stages[agent], cand)
            for agent, cand in enumerate(chosen)
        ]
        stages = search._advance_stages(config, stages, chosen)
        assert tuple(transition.end_stage for transition in transitions) == stages
        assert search._edge_cost(transitions).hex() == _reference_edge_cost(
            search, chosen, config, stages
        ).hex()
        for agent, cand in enumerate(chosen):
            spec = problem.agents[agent]
            roadmap = spec.roadmap
            done = search.agent_done(agent, stages[agent], config[agent])
            slots = list(cand.slots)
            if done:  # trailing Waits of a finished agent cost 0 loss
                while slots and isinstance(slots[-1], Wait):
                    slots.pop()
            # One loss unit per slot-list entry — a Manip counts 1 (its
            # span is dwell/trace seconds, not loss; LossSocTerm).
            loss += len(slots)
            for slot in cand.slots:
                if isinstance(slot, Edge):
                    q_from = roadmap.nodes[roadmap.edge_from[slot.edge]]
                    q_to = roadmap.nodes[roadmap.edge_to[slot.edge]]
                    dist += float(spec.cost.segment_distance(q_from, q_to))
                elif isinstance(slot, Manip):
                    dist += spec.cost.path_distance(slot.prim.q_trace)
    return w_mk * _team_active_slots(rounds) + w_soc * loss + w_sod * dist


def test_optimize_blended_f_admissible_along_incumbent_chain():
    """All three channels live (weights (1, 1, 1)): f = g + h along the
    incumbent's chain never exceeds the incumbent's EXACT blended plan
    cost, recomputed independently from the chosen candidates (rounds +
    loss slots + slot distances) — an inadmissible h anywhere on the best
    chain would prune it away. The incumbent's own f must EQUAL that exact
    cost (g accounts every channel; h(goal) = 0). Cases: the two-robot
    crossing (travel-only distance) and a manip dwell alongside a
    traveller (the trace path_distance pricing path, including a
    zero-distance stationary trace)."""
    roadmap, _ = line_with_siding()
    config = toy_config(optimize=True)
    config = dataclasses.replace(
        config, cost=dataclasses.replace(config.cost, weights=(1.0, 1.0, 1.0))
    )

    prim = ManipPrimitive(
        agent=0, op=0, entry_node=2, exit_node=2,
        q_trace=roadmap.nodes[2].unsqueeze(0).repeat(3, 1),
        min_duration=0.5,
    )
    cases = [
        (
            [
                agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config),
                agent_spec(roadmap, 4, [Stage(goals=frozenset([0]))], config, agent=1),
            ],
            [1, 1],
        ),
        (
            [
                agent_spec(
                    roadmap, 0,
                    [Stage(goals=frozenset([2]), manip=prim),
                     Stage(goals=frozenset([0]))],
                    config,
                ),
                agent_spec(roadmap, 5, [Stage(goals=frozenset([4]))], config, agent=1),
            ],
            [2, 1],
        ),
    ]
    for specs, stage_counts in cases:
        problem = Problem(
            agents=specs, modes=trivial_modes(2, stage_counts), config=config
        )
        run_preflight(problem, toy_fk)
        search = LaCAM(problem, config)
        starts = tuple(spec.start_node for spec in specs)
        node = search.solve(starts)
        assert node is not None
        exact = _exact_blended_rounds_cost(
            search, problem, starts, search.incumbent_rounds
        )
        # g prices every channel exactly: the incumbent's f IS its cost.
        assert abs(node.f - exact) < 1e-6
        assert node.f == search.stats.upper_bound
        walk = node
        while walk is not None:
            assert walk.f <= exact + 1e-6  # admissible along the whole chain
            walk = walk.parent
        assert search.stats.lower_bound <= exact + 1e-6


def _toy_sphere_distance_fn():
    """Toy analog of an application's sphere-travel distance callback: the toy
    robot IS one sphere of radius RADIUS whose center is the config, so
    sphere travel = volume-weighted center travel. ANISOTROPIC weighted L1
    (y motion counts double, like a joint that swings the arm farther) —
    a genuine metric (triangle inequality holds), and deliberately NOT
    proportional to the joint L2: the callback/joint ratio differs between
    the horizontal line hops and the vertical siding hop, so a silent
    joint fallback shows up as a per-edge ratio mismatch, not just a
    scale factor."""
    volume = 4.0 / 3.0 * torch.pi * RADIUS**3
    axis_weight = torch.tensor([1.0, 2.0])

    def distance_fn(q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
        return volume * ((q_to - q_from).abs() * axis_weight).sum(dim=-1)

    return distance_fn


def _with_callback_cost(spec, config, distance_fn):
    """agent_spec with a callback-metric CostModel (an application's 'sphere'
    wiring: CostConfig.distance_metric != 'joint' + a distance_fn)."""
    from cuarms.cost import CostModel

    return dataclasses.replace(
        spec, cost=CostModel(config.cost, torch.ones(2), distance_fn=distance_fn)
    )


def _callback_blended_config(**search_overrides):
    """(callback config, joint skeleton config): the first is the real
    (1,1,1)+'sphere' cost spec; the second only differs in distance_metric
    and exists because agent_spec's plain CostModel (no callback) would
    trip the loud metric-without-callback guard — _with_callback_cost
    swaps the real cost in."""
    config = toy_config(optimize=True, **search_overrides)
    callback = dataclasses.replace(
        config,
        cost=dataclasses.replace(
            config.cost, weights=(1.0, 1.0, 1.0), distance_metric="sphere"
        ),
    )
    skeleton = dataclasses.replace(
        callback, cost=dataclasses.replace(callback.cost, distance_metric="joint")
    )
    return callback, skeleton


def test_optimize_blended_f_admissible_callback_metric():
    """The (1, 1, 1) admissibility contract under a CALLBACK distance
    metric (an application's 'sphere' shape) — mirrors
    test_optimize_blended_f_admissible_along_incumbent_chain with the
    distance channel priced by an application callback instead of the
    joint L2. Pins the whole 2a chain: (1) the distance heuristic's edge
    weights ARE the callback's outputs (no silent joint fallback — the
    per-edge callback/joint ratio varies, so even a rescaled fallback
    fails); (2) g_i^dist Edge pricing reads the SAME weights; (3) manip
    g_i^dist is the trace's callback path_distance; (4) h_i^dist at the
    root lower-bounds each agent's committed callback distance; (5) f
    along the incumbent chain never exceeds the exact blended plan cost
    recomputed independently, and the incumbent's own f EQUALS it."""
    from cuarms.candidates import Edge, Manip

    roadmap, _ = line_with_siding()
    config, skeleton = _callback_blended_config()
    distance_fn = _toy_sphere_distance_fn()

    prim = ManipPrimitive(
        agent=0, op=0, entry_node=2, exit_node=2,
        q_trace=roadmap.nodes[2].unsqueeze(0).repeat(3, 1),
        min_duration=0.5,
    )
    cases = [
        (
            [
                agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], skeleton),
                agent_spec(roadmap, 4, [Stage(goals=frozenset([0]))], skeleton, agent=1),
            ],
            [1, 1],
        ),
        (
            [
                agent_spec(
                    roadmap, 0,
                    [Stage(goals=frozenset([2]), manip=prim),
                     Stage(goals=frozenset([0]))],
                    skeleton,
                ),
                agent_spec(roadmap, 5, [Stage(goals=frozenset([4]))], skeleton, agent=1),
            ],
            [2, 1],
        ),
    ]
    for specs, stage_counts in cases:
        specs = [_with_callback_cost(spec, config, distance_fn) for spec in specs]
        problem = Problem(
            agents=specs, modes=trivial_modes(2, stage_counts), config=config
        )
        run_preflight(problem, toy_fk)
        search = LaCAM(problem, config)

        # (1) h_i^dist edge weights come from the CALLBACK. The joint L2
        # cannot be rescaled onto them: the per-edge ratio varies (the
        # siding hops are diagonal).
        q_from = roadmap.nodes[roadmap.edge_from]
        q_to = roadmap.nodes[roadmap.edge_to]
        expected = distance_fn(q_from, q_to)
        joint = (q_to - q_from).norm(dim=-1)
        for agent in range(problem.num_agents):
            weights = search._dist_h[agent].edge_weights
            assert torch.allclose(weights, expected, atol=1e-7)
            ratio = weights / joint
            assert float(ratio.max() - ratio.min()) > 1e-3, (
                "toy callback degenerated to a scaled joint metric — the"
                " fallback trap this test exists for has gone blind"
            )
            # (2) g_i^dist Edge pricing reads the same weights.
            assert search._edge_dist[agent] == weights.tolist()

        starts = tuple(spec.start_node for spec in specs)
        node = search.solve(starts)
        assert node is not None

        # (3)+(4): decompose each agent's committed callback distance from
        # the incumbent rounds; h_i^dist at the root must lower-bound it.
        stages = search._advance_stages(
            starts, tuple(0 for _ in specs), [None] * len(specs)
        )
        committed_dist = [0.0] * len(specs)
        for chosen in search.incumbent_rounds:
            for agent, cand in enumerate(chosen):
                spec = problem.agents[agent]
                for slot in cand.slots:
                    if isinstance(slot, Edge):
                        committed_dist[agent] += float(
                            spec.cost.segment_distance(
                                roadmap.nodes[roadmap.edge_from[slot.edge]],
                                roadmap.nodes[roadmap.edge_to[slot.edge]],
                            )
                        )
                    elif isinstance(slot, Manip):
                        committed_dist[agent] += spec.cost.path_distance(
                            slot.prim.q_trace
                        )
        for agent in range(problem.num_agents):
            h_dist = search._dist_h[agent].h(stages[agent], starts[agent])
            assert h_dist <= committed_dist[agent] + 1e-6

        # (5) f admissible along the chain; incumbent f == exact blended cost.
        exact = _exact_blended_rounds_cost(
            search, problem, starts, search.incumbent_rounds
        )
        assert abs(node.f - exact) < 1e-6
        assert node.f == search.stats.upper_bound
        walk = node
        while walk is not None:
            assert walk.f <= exact + 1e-6
            walk = walk.parent
        assert search.stats.lower_bound <= exact + 1e-6


def test_optimize_weight_bounded_certificate_blended_callback():
    """optimize_weight composition under blended (1, 1, 1) weights + the
    callback metric: w = 1.5 scales the H-TERM of the prune only, so the
    certificate stays sound — terminates "bounded" with the incumbent's
    TRUE blended f inside [C*, w*C*] (C* from the exact w = 1 run), and
    the reported lower bound stays the true f(root)."""
    distance_fn = _toy_sphere_distance_fn()

    def build(**overrides):
        config, skeleton = _callback_blended_config(**overrides)
        problem = _crossing_problem(skeleton)
        problem.agents[:] = [
            _with_callback_cost(spec, config, distance_fn)
            for spec in problem.agents
        ]
        return dataclasses.replace(problem, config=config)

    exact = solve(build(time_limit=60.0), fk_spheres=toy_fk, verbose=False)
    assert exact.stats.termination == "optimal"
    c_star = exact.stats.upper_bound

    bounded = solve(
        build(time_limit=60.0, optimize_weight=1.5), fk_spheres=toy_fk, verbose=False
    )
    assert bounded.stats.solved
    assert bounded.stats.termination == "bounded"
    assert bounded.stats.suboptimality_bound == 1.5
    assert bounded.stats.lower_bound == exact.stats.lower_bound
    assert c_star - 1e-9 <= bounded.stats.upper_bound <= 1.5 * c_star + 1e-9


def test_optimize_zero_makespan_weight_solves_and_certifies():
    """weights (0, 1, 1) — no makespan channel, SoC + distance only
    (normalized_cost_weights allows w_mk = 0 while w_soc > 0): the
    conflict-free single-robot arch solves, records an incumbent, and
    certifies optimality honestly (f == f(root) or OPEN exhaustion — the
    toy graph exhausts), with both live channels in the certificate."""
    config = toy_config(optimize=True, time_limit=60.0)
    config = dataclasses.replace(
        config, cost=dataclasses.replace(config.cost, weights=(0.0, 1.0, 1.0))
    )
    result = solve(
        _blocked_arch_problem(config), fk_spheres=toy_fk, verbose=False
    )
    assert result.stats.solved
    assert result.stats.termination == "optimal"
    assert result.stats.solutions_found >= 1
    assert result.stats.upper_bound > 0.0  # loss + distance both price the plan
    assert result.stats.lower_bound > 0.0
    assert result.stats.gap >= -1e-9
    assert abs(result.stats.upper_bound - (result.stats.lower_bound + result.stats.gap)) < 1e-9


def test_optimize_certificates():
    """Both optimality certificates fire honestly: (a) conflict-free
    single-robot arch — the tick bound is exactly tight at zero conflict,
    so the incumbent meets f(root) (gap 0) and terminates "optimal"; (b)
    the two-robot crossing NEEDS coordination (upper > lower is fine) but
    the toy graph exhausts, and OPEN exhaustion with an incumbent is the
    reference's second optimality proof — also "optimal"."""
    arch = solve(
        _blocked_arch_problem(toy_config(optimize=True)),
        fk_spheres=toy_fk, verbose=False,
    )
    assert arch.stats.solved
    assert arch.stats.termination == "optimal"
    assert arch.stats.gap == 0.0  # the f == f_root certificate

    crossing = solve(
        _crossing_problem(toy_config(optimize=True, time_limit=60.0)),
        fk_spheres=toy_fk, verbose=False,
    )
    assert crossing.stats.solved
    assert crossing.stats.termination == "optimal"


def test_exhaustion_lower_bound_is_beam_independent():
    """The exhaustion certificate is a claim about the GENERATED K-candidate
    successor graph, not the move space (SolveStats docstring). What is
    pinnable: f(root) is beam-independent (identical lower bound at any
    k_top), truncation can never IMPROVE the exhausted optimum, and the
    full-pool solve closes the gap — the only global proof. (The rounds-era
    fixture also showed k_top=2 strictly WORSE; slot pricing plus the
    validity-masked heuristic let this toy certify globally at any k.)"""
    small_k = solve(
        _blocked_arch_problem(toy_config(optimize=True, time_limit=60.0, k_top=2)),
        fk_spheres=toy_fk, verbose=False,
    )
    oracle = solve(
        _blocked_arch_problem(toy_config(optimize=True, time_limit=60.0, k_top=8)),
        fk_spheres=toy_fk, verbose=False,
    )
    assert small_k.stats.solved and oracle.stats.solved
    assert small_k.stats.termination == "optimal"  # over ITS truncated graph
    assert oracle.stats.termination == "optimal"
    assert small_k.stats.lower_bound == oracle.stats.lower_bound
    assert small_k.stats.upper_bound >= oracle.stats.upper_bound
    assert oracle.stats.gap == 0.0  # the only global certificate


def test_optimize_open_policy_priority_same_optimum():
    """open_policy="priority" (best-first heap over (f, -g, insertion
    order)) is an OPEN-discipline experiment, not a semantics change: on
    problems both variants prove optimal, the incumbents' f agree."""
    uppers = {}
    for policy in ("stack", "priority"):
        result = solve(
            _blocked_arch_problem(
                toy_config(optimize=True, open_policy=policy)
            ),
            fk_spheres=toy_fk, verbose=False,
        )
        assert result.stats.solved
        assert result.stats.termination == "optimal"
        uppers[policy] = result.stats.upper_bound
    assert uppers["stack"] == uppers["priority"]


def test_optimize_id_strategy_matches_dfs_optimum():
    """optimize_strategy="id" (the reference's iterative-deepening driver:
    bound = f(root), escalate to the cheapest refused f, first in-bound
    goal is optimal) proves the same optimum as the DFS certificate."""
    uppers = {}
    for strategy in ("dfs", "id"):
        for build in (_blocked_arch_problem, _crossing_problem):
            result = solve(
                build(
                    toy_config(
                        optimize=True, optimize_strategy=strategy, time_limit=60.0
                    )
                ),
                fk_spheres=toy_fk, verbose=False,
            )
            assert result.stats.solved
            assert result.stats.termination == "optimal"
            uppers[(strategy, build.__name__)] = result.stats.upper_bound
    for build in (_blocked_arch_problem, _crossing_problem):
        assert uppers[("dfs", build.__name__)] == uppers[("id", build.__name__)]


def test_optimize_id_matches_dfs_optimum_seeded_sweep():
    """The ID escalation bound must be EXACT over the rewrite-relaxed graph:
    over-bound children are kept as CLOSED nodes so a later relaxation can
    drop them in-bound, and min_next_bound re-mins with the relaxed f. A
    revisit-heavy sweep (varied seeds x weight channels) pins ID == DFS
    optimum — the single-toy test above cannot exercise a relaxation that
    reopens a refused child."""
    for seed in range(6):
        for weights in ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (1.0, 0.0, 0.25)):
            uppers = {}
            for strategy in ("dfs", "id"):
                config = toy_config(
                    optimize=True, optimize_strategy=strategy, time_limit=60.0, seed=seed
                )
                config = dataclasses.replace(
                    config, cost=dataclasses.replace(config.cost, weights=weights)
                )
                result = solve(
                    _crossing_problem(config), fk_spheres=toy_fk, verbose=False
                )
                assert result.stats.solved
                assert result.stats.termination == "optimal"
                uppers[strategy] = result.stats.upper_bound
            assert uppers["dfs"] == uppers["id"], (
                f"seed={seed} weights={weights}: dfs={uppers['dfs']} id={uppers['id']}"
            )


def test_satisficing_ignores_optimize_knobs():
    """optimize=False is the first-goal dive regardless of the
    optimize-only knobs (open_policy, optimize_strategy): identical plan,
    "solved" termination, optimize channels untouched."""
    baseline = solve(
        _crossing_problem(toy_config()), fk_spheres=toy_fk, verbose=False
    )
    knobs = solve(
        _crossing_problem(
            toy_config(open_policy="priority", optimize_strategy="id")
        ),
        fk_spheres=toy_fk, verbose=False,
    )
    for result in (baseline, knobs):
        assert result.stats.solved
        assert result.stats.termination == "solved"
        assert result.stats.solutions_found == 0
        assert result.stats.upper_bound == 0.0  # optimize-only channel untouched
    assert baseline.rounds == knobs.rounds


def test_cross_agent_ordering_from_preflight():
    # Agent 1's pick trace sweeps through a member REMOVED by agent 0's
    # op: preflight must derive "op 1 requires op 0" and the
    # search must sequence them (no failure).
    roadmap, siding = line_with_siding()
    config = toy_config()
    prim0 = _pick_primitive(roadmap, agent=0, anchor=1, op=0)
    prim1 = _pick_primitive(roadmap, agent=1, anchor=4, op=1)
    # Member sits right on top of agent 1's trace lift point.
    member_spheres = torch.tensor([[roadmap.nodes[4][0], 0.2, 0.0, 0.05]])
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([1]), manip=prim0), Stage(goals=frozenset([0]))], config),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([4]), manip=prim1), Stage(goals=frozenset([5]))], config, agent=1),
    ]
    problem = Problem(
        agents=specs,
        modes=trivial_modes(2, [2, 2]),
        config=config,
        members=[Member(spheres=member_spheres, removed_by=0)],
    )
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    assert problem.extra_requires.get(1) == frozenset([0])
    # Op 0 must have completed no later than op 1.
    assert result.plan.stage_completion_rounds[(0, 0)] <= result.plan.stage_completion_rounds[(1, 0)]
