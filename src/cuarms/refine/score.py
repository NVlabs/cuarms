# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Exact timing and cost of edited plans, batched on the GPU, and lower bounds for stopping."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch

from cuarms.problem import AgentSpec, Problem
from cuarms.refine.moves.base import Edit, ReplacementCostRows, splice
from cuarms.retime import (
    TickPlan,
    TimeFloor,
    cumulative_times,
    last_active_index,
    replay_floors,
    replay_floors_,
    replay_floors_rows,
)
from cuarms.segments import (
    ManipSeg,
    Segment,
    manip_floor,
    segment_configs,
    segment_ticks,
    sequence_boundaries,
)


@dataclass
class PlanTimes:
    """Incumbent timing and cost terms cached per accept."""

    per_robot: torch.Tensor  # [N, T-1] per-robot segment times, cpu float32
    base: torch.Tensor  # [T-1] = per_robot.amax(0), pre-floor
    max_robot: torch.Tensor  # [T-1] first robot attaining base
    other_max: torch.Tensor  # [N, T-1] max after excluding each robot
    floors: list  # [(robot, TimeFloor)] with per-robot attribution
    # Joint per-tick time after floors.
    floored: torch.Tensor
    # Same incumbent, replayed in _candidate_floors' stable order for each
    # possible edited robot. Only its unchanged prefix is reused.
    floored_for_edit: torch.Tensor  # [N, T-1]
    makespan: float  # floored summed — plan_cost's w_mk term
    # Completion index for each robot's sum-of-costs term.
    completion: list  # [N] int
    soc: float  # incumbent sum of costs (floored currency)
    # Per-robot distances, omitted when the distance weight is zero.
    per_robot_distance: Optional[torch.Tensor]


def free_time(times: PlanTimes, robot: int) -> torch.Tensor:
    """[T-1] seconds each tick lasts if ``robot`` moved nothing there: the
    other robots' per-tick maximum with THEIR floors replayed. Motion paced
    within this budget never lengthens any tick."""
    return replay_floors(
        times.other_max[robot],
        [floor for owner, floor in times.floors if owner != robot],
    )


def robot_floors(problem: Problem, robot: int, sequence: list[Segment]) -> list[TimeFloor]:
    """Return min_duration floors from a segment sequence."""
    bounds = sequence_boundaries(problem, robot, sequence)
    return [
        manip_floor(first, last - first, segment.prim.min_duration,
                    segment.prim.paced)
        for segment, first, last in zip(sequence, bounds, bounds[1:])
        if isinstance(segment, ManipSeg) and segment.prim.min_duration > 0.0
    ]


def time_maxima(
    times: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joint maximum, its first owner, and each robot's remaining maximum."""
    base = times.amax(dim=0)
    max_robot = times.argmax(dim=0)
    if times.shape[0] == 1:
        other_max = torch.zeros_like(times)
    else:
        without_owner = times.clone()
        without_owner.scatter_(0, max_robot.unsqueeze(0), -math.inf)
        runner_up = without_owner.amax(dim=0)
        other_max = base.expand_as(times).clone()
        other_max.scatter_(0, max_robot.unsqueeze(0), runner_up.unsqueeze(0))
    return base, max_robot, other_max


def plan_times(
    problem: Problem, sequences: list[list[Segment]], plan: TickPlan
) -> PlanTimes:
    """Build timing terms for the incumbent."""
    times = torch.stack(
        [
            spec.cost.segment_time(path[:-1].cpu(), path[1:].cpu())
            for spec, path in zip(problem.agents, plan.paths)
        ]
    )  # [N, T-1]
    distances = None
    if problem.config.cost.weights[2]:
        distances = torch.stack(
            [
                spec.cost.segment_distance(path[:-1].cpu(), path[1:].cpu())
                for spec, path in zip(problem.agents, plan.paths)
            ]
        )  # [N, T-1]
    base, max_robot, other_max = time_maxima(times)
    floors = [
        (robot, floor)
        for robot, sequence in enumerate(sequences)
        for floor in robot_floors(problem, robot, sequence)
    ]
    floored = replay_floors(base, [floor for _, floor in floors])
    floored_for_edit = (
        floored.unsqueeze(0).expand(problem.num_agents, -1)
        if problem.num_agents == 1 or not floors
        else _floored_for_edits(base, floors, problem.num_agents)
    )
    completion = [last_active_index(row > 0) for row in times]
    cumulative = cumulative_times(floored)
    soc = float(sum(cumulative[c] for c in completion))
    return PlanTimes(
        per_robot=times, base=base, max_robot=max_robot, other_max=other_max,
        floors=floors, floored=floored, floored_for_edit=floored_for_edit,
        makespan=float(floored.sum()), completion=completion, soc=soc,
        per_robot_distance=distances,
    )


def _floored_for_edits(
    base: torch.Tensor,
    floors: list[tuple[int, TimeFloor]],
    num_robots: int,
) -> torch.Tensor:
    """Replay the incumbent in each edited robot's candidate-floor order."""
    return torch.stack(
        [
            replay_floors(
                base,
                [floor for owner, floor in floors if owner != robot]
                + [floor for owner, floor in floors if owner == robot],
            )
            for robot in range(num_robots)
        ]
    )


def _replacement_costs(
    problem: Problem, robot: int, plan: TickPlan, edit: Edit
) -> tuple[int, torch.Tensor, Optional[torch.Tensor]]:
    """Return replacement timing terms, including both junctions."""
    rows = edit.replacement_cost_rows
    if rows is not None:
        return max(edit.first - 1, 0), rows.times, rows.distances

    spec = problem.agents[robot]
    first, q = _replacement_configs(spec, plan.paths[robot], edit)
    times = spec.cost.segment_time(q[:-1], q[1:])
    distances = (
        spec.cost.segment_distance(q[:-1], q[1:])
        if problem.config.cost.weights[2] else None
    )
    return first, times, distances


def _replacement_configs(
    spec: AgentSpec, path: torch.Tensor, edit: Edit
) -> tuple[int, torch.Tensor]:
    """Assemble one edit's replacement path, including both junctions."""
    parts = []
    if edit.first > 0:
        parts.append(path[edit.first - 1 : edit.first])
    parts.extend(
        segment_configs(segment, spec) for segment in edit.replacement
    )
    if edit.last < path.shape[0]:
        parts.append(path[edit.last : edit.last + 1])
    q = torch.cat([p.cpu() for p in parts], dim=0)
    return max(edit.first - 1, 0), q


def price_edit_replacements(
    problem: Problem, plan: TickPlan, edits: list[Edit]
) -> None:
    """Price every uncached edit in one cost call per robot."""
    by_robot: dict[int, list[tuple[Edit, torch.Tensor]]] = {}
    for edit in edits:
        if edit.replacement_cost_rows is None:
            spec = problem.agents[edit.robot]
            _, q = _replacement_configs(spec, plan.paths[edit.robot], edit)
            by_robot.setdefault(edit.robot, []).append((edit, q))

    for robot, pending in by_robot.items():
        cost = problem.agents[robot].cost
        lengths = [q.shape[0] - 1 for _, q in pending]
        q_from = torch.cat([q[:-1] for _, q in pending])
        q_to = torch.cat([q[1:] for _, q in pending])
        times = cost.segment_time(q_from, q_to).split(lengths)
        distances = (
            cost.segment_distance(q_from, q_to).split(lengths)
            if problem.config.cost.weights[2]
            else [None] * len(pending)
        )
        for (edit, _), time_rows, distance_rows in zip(
            pending, times, distances
        ):
            edit.replacement_cost_rows = ReplacementCostRows(
                time_rows, distance_rows
            )


def _window_base(
    times: PlanTimes, robot: int, window: slice, new_times: torch.Tensor
) -> torch.Tensor:
    """Replace one robot's column in the joint per-tick maximum."""
    base = times.base.clone()
    base[window] = torch.maximum(times.other_max[robot, window], new_times)
    return base


def _candidate_floors(
    times: PlanTimes,
    problem: Problem,
    robot: int,
    sequence: list[Segment],
    edit: Edit,
) -> list[TimeFloor]:
    """Return dwell floors after applying an edit. Floor spans only move when
    the replacement RELOCATES a manipulation (a ManipSeg inside it: suffix
    slides and pad shrinks); window-local travel edits keep the incumbent's
    own floors verbatim. Manip-relocating replacements always run to the
    plan's end (asserted), so the candidate's own floors are the untouched
    prefix plus a walk over the replacement — no splice per candidate (the
    splice + robot_floors pair was the suffix-scoring hot loop)."""
    floors = [floor for owner, floor in times.floors if owner != robot]
    if not any(isinstance(s, ManipSeg) for s in edit.replacement):
        floors += [floor for owner, floor in times.floors if owner == robot]
    elif edit.last == times.per_robot.shape[1] + 1:
        # Replacement runs to the plan's end (every shift/speedup does):
        # own floors are the untouched prefix plus a walk over the
        # replacement. A degenerate 1-tick manip AT edit.first floors the
        # arriving segment (edit.first - 1), which the walk re-emits —
        # hence the strict < edit.first - 1 prefix cut.
        ticks_per_edge = problem.agents[robot].roadmap.ticks_per_edge
        floors += [
            floor
            for owner, floor in times.floors
            if owner == robot and floor.last < edit.first - 1
        ]
        at = edit.first
        for segment in edit.replacement:
            width = segment_ticks(segment, ticks_per_edge)
            if isinstance(segment, ManipSeg) and segment.prim.min_duration > 0.0:
                floors.append(
                    manip_floor(
                        at, width, segment.prim.min_duration, segment.prim.paced
                    )
                )
            at += width
    else:
        floors += robot_floors(
            problem, robot, splice(problem, robot, sequence, edit)
        )
    return floors


def _replay_candidate_floors(
    times: PlanTimes,
    robot: int,
    base: torch.Tensor,
    floors: list[TimeFloor],
    first: int,
) -> torch.Tensor:
    """Replay floors from the first segment changed by an edit."""
    if first > 0:
        base[:first] = times.floored_for_edit[robot, :first]
        floors = [floor for floor in floors if floor.last >= first]
    return replay_floors_(base, floors)


def _soc_delta(
    times: PlanTimes,
    robot: int,
    window: slice,
    new_times: torch.Tensor,
    floored: torch.Tensor,
) -> float:
    """Return the sum-of-costs improvement for one edited robot."""
    cumulative = cumulative_times(floored)
    patched = (times.per_robot[robot] > 0).clone()
    patched[window] = new_times > 0
    c_robot = last_active_index(patched)
    soc_new = 0.0
    for i, c in enumerate(times.completion):
        soc_new += float(cumulative[c_robot if i == robot else c])
    return times.soc - soc_new


def gain(
    times: PlanTimes,
    problem: Problem,
    plan: TickPlan,
    sequence: list[Segment],
    edit: Edit,
) -> float:
    """Score an edit using cached timing terms."""
    robot = edit.robot
    seg_first, new_times, new_distances = _replacement_costs(problem, robot, plan, edit)
    window = slice(seg_first, seg_first + new_times.shape[0])
    base = _window_base(times, robot, window, new_times)
    floored = _replay_candidate_floors(
        times,
        robot,
        base,
        _candidate_floors(times, problem, robot, sequence, edit),
        seg_first,
    )
    w_mk, w_soc, w_sod = problem.config.cost.weights
    gain_value = w_mk * (times.makespan - float(floored.sum()))
    if w_soc:
        gain_value += w_soc * _soc_delta(times, robot, window, new_times, floored)
    if w_sod:
        old_distance = float(times.per_robot_distance[robot, window].sum())
        gain_value += w_sod * (old_distance - float(new_distances.sum()))
    return gain_value


def _last_active_suffix(active: torch.Tensor) -> torch.Tensor:
    """[T-1] per-start suffix completion: entry t is
    ``last_active_index(active)`` restricted to segments >= t (0 if none)."""
    marks = torch.where(
        active,
        torch.arange(1, active.shape[0] + 1),
        torch.zeros(active.shape[0], dtype=torch.long),
    )
    return marks.flip(0).cummax(0).values.flip(0)


def gain_batch(
    times: PlanTimes,
    problem: Problem,
    plan: TickPlan,
    sequences: list[list[Segment]],
    edits: list[Edit],
) -> list[float]:
    """Score a proposal batch. Window-local edits (no relocated ManipSeg:
    incumbent floors hold verbatim) share one [K, T-1] floor replay per
    robot — the per-candidate replay loop was the scoring hot spot.
    Manip-relocating edits (suffix slides, pad shrinks) keep the scalar
    path. Same currency as ``gain``; the accept gate stays authoritative."""
    gains: list[float] = [0.0] * len(edits)
    by_robot: dict[int, list[int]] = {}
    for k, edit in enumerate(edits):
        if any(isinstance(s, ManipSeg) for s in edit.replacement):
            gains[k] = gain(
                times, problem, plan, sequences[edit.robot], edit
            )
        else:
            by_robot.setdefault(edit.robot, []).append(k)
    w_mk, w_soc, w_sod = problem.config.cost.weights
    for robot, ks in by_robot.items():
        # float64 rows: the batched reductions must not reorder near-tie
        # candidates that float32 accumulation noise would flip.
        base = times.base.double().unsqueeze(0).repeat(len(ks), 1)  # [K, T-1]
        other_max = times.other_max[robot].double()
        windows = []
        for row, k in enumerate(ks):
            seg_first, new_times, new_distances = _replacement_costs(
                problem, robot, plan, edits[k]
            )
            window = slice(seg_first, seg_first + new_times.shape[0])
            base[row, window] = torch.maximum(
                other_max[window], new_times.double()
            )
            windows.append((window, new_times, new_distances))
        floored = replay_floors_rows(base, [f for _, f in times.floors])
        makespan_new = floored.sum(dim=1)
        soc_delta = torch.zeros(len(ks))
        if w_soc:
            active = times.per_robot[robot] > 0
            suffix = _last_active_suffix(active)
            cumulative = torch.cat(
                [floored.new_zeros(len(ks), 1), floored.cumsum(dim=1)], dim=1
            )
            completion_rows = torch.zeros(len(ks), dtype=torch.long)
            for row, (window, new_times, _) in enumerate(windows):
                tail = (
                    int(suffix[window.stop])
                    if window.stop < suffix.shape[0]
                    else 0
                )
                if tail > 0:
                    completion_rows[row] = tail
                    continue
                inside = torch.nonzero(new_times > 0)
                if inside.numel():
                    completion_rows[row] = window.start + int(inside.max()) + 1
                else:
                    completion_rows[row] = last_active_index(
                        active[: window.start]
                    )
            soc_new = cumulative[torch.arange(len(ks)), completion_rows]
            for i, c_i in enumerate(times.completion):
                if i != robot:
                    soc_new = soc_new + cumulative[:, c_i]
            soc_delta = times.soc - soc_new
        for row, k in enumerate(ks):
            value = w_mk * (times.makespan - float(makespan_new[row]))
            if w_soc:
                value += w_soc * float(soc_delta[row])
            if w_sod:
                window, _, new_distances = windows[row]
                old = float(times.per_robot_distance[robot, window].sum())
                value += w_sod * (old - float(new_distances.sum()))
            gains[k] = value
    return gains


def _relaxed_walk(spec, q0: torch.Tensor, hop, trace, replaced=None) -> float:
    """Walk a stage sequence with relaxed straight-line travel."""
    replaced = replaced or {}
    nodes = spec.roadmap.nodes
    frontier: list[tuple[torch.Tensor, float]] = [(q0.cpu(), 0.0)]
    for index, stage in enumerate(spec.stages):
        if index in replaced:
            prim = replaced[index]
            q_prim = prim.trace_of(spec.agent)
            arrive = min(t + hop(q, q_prim[0]) for q, t in frontier)
            frontier = [(q_prim[-1], arrive + trace(prim))]
        elif stage.manips:
            nxt: dict[int, tuple[torch.Tensor, float]] = {}
            for prim in stage.manips:
                arrive = min(
                    t + hop(q, nodes[prim.entry_of(spec.agent)]) for q, t in frontier
                )
                through = arrive + trace(prim)
                exit_node = prim.exit_of(spec.agent)
                held = nxt.get(exit_node)
                if held is None or through < held[1]:
                    nxt[exit_node] = (nodes[exit_node], through)
            frontier = list(nxt.values())
        else:
            frontier = [
                (nodes[goal], min(t + hop(q, nodes[goal]) for q, t in frontier))
                for goal in sorted(stage.goals)
            ]
    return min(t for _, t in frontier)


def _relaxed_robot_time(spec, path: torch.Tensor) -> float:
    """Return a robot's relaxed minimum travel time."""
    return _relaxed_walk(
        spec,
        path[0],
        hop=lambda q_from, q_to: float(spec.cost.segment_time(q_from, q_to)),
        trace=lambda prim: spec.cost.trace_time(
            prim.trace_of(spec.agent), prim.min_duration
        ),
    )


def cost_lower_bound(problem: Problem, plan: TickPlan) -> float:
    """A WEIGHTED COST no plan can beat: each robot's own shortest time
    through its stages, all inter-agent constraints relaxed. Admissible, so
    the loop may STOP at it (proven optimal at roadmap resolution)."""
    w_mk, w_soc, w_sod = problem.config.cost.weights
    times = [
        _relaxed_robot_time(spec, path)
        for spec, path in zip(problem.agents, plan.paths)
    ]
    bound = w_mk * max(times) + w_soc * sum(times)
    if w_sod:
        distances = [
            _relaxed_robot_distance(spec, path[0])
            for spec, path in zip(problem.agents, plan.paths)
        ]
        bound += w_sod * sum(distances)
    return bound


def _padded_trace_rows(prims: list, agent: Optional[int] = None):
    """Return padded trace rows and their original lengths."""
    traces = [
        prim.q_trace if agent is None else prim.trace_of(agent)
        for prim in prims
    ]
    dof = traces[0].shape[-1]
    lengths = [trace.shape[0] for trace in traces]
    width = max(lengths)
    padded = torch.stack([
        torch.cat([trace, trace[-1:].expand(width - trace.shape[0], -1)])
        for trace in traces
    ])
    return padded[:, :-1].reshape(-1, dof), padded[:, 1:].reshape(-1, dof), width, lengths


class BatchedPairCosts:
    """Assembles every (from, to) configuration pair a batched replan scores
    into ONE segment_time/segment_distance launch, split back per block after
    finalize. Blocks must be appended in evaluation order — the concatenation
    order is part of the decision stream."""

    def __init__(self) -> None:
        self._from: list[torch.Tensor] = []
        self._to: list[torch.Tensor] = []
        self._sizes: list[int] = []
        self._traces: dict[int, tuple[list, int, list[int]]] = {}

    def append(self, q_from: torch.Tensor, q_to: torch.Tensor) -> int:
        """Append row-aligned pairs; returns the block handle."""
        self._from.append(q_from)
        self._to.append(q_to)
        self._sizes.append(q_from.shape[0])
        return len(self._sizes) - 1

    def append_pairs(
        self, frontier: torch.Tensor, target: torch.Tensor
    ) -> tuple[int, tuple[int, int, int]]:
        """Append all frontier x target pairs, broadcast over batch depth."""
        f3 = frontier if frontier.ndim == 3 else frontier.unsqueeze(0)
        t3 = target if target.ndim == 3 else target.unsqueeze(0)
        depth = max(f3.shape[0], t3.shape[0])
        shape = (depth, f3.shape[1], t3.shape[1])
        dof = f3.shape[-1]
        f_rows = f3.expand(depth, -1, -1).unsqueeze(2).expand(*shape, dof)
        t_rows = t3.expand(depth, -1, -1).unsqueeze(1).expand(*shape, dof)
        return self.append(f_rows.reshape(-1, dof), t_rows.reshape(-1, dof)), shape

    def append_trace_block(
        self, prims: list, agent: Optional[int] = None
    ) -> int:
        """Append the padded consecutive-pair rows of a batch of traces."""
        f_rows, t_rows, width, lengths = _padded_trace_rows(prims, agent)
        block = self.append(f_rows, t_rows)
        self._traces[block] = (prims, width, lengths)
        return block

    def finalize(self, cost, w_sod: bool) -> None:
        """Price every appended pair in one batched cost call."""
        self._cost = cost
        q_from, q_to = torch.cat(self._from), torch.cat(self._to)
        self._times = list(cost.segment_time(q_from, q_to).split(self._sizes))
        self._distances = (
            list(cost.segment_distance(q_from, q_to).split(self._sizes))
            if w_sod else [None] * len(self._sizes)
        )

    def combined(self, block: int, shape=None) -> torch.Tensor:
        """Return a block's weighted-currency hop costs, float64."""
        times, distances = self._times[block].double(), self._distances[block]
        if distances is not None:
            distances = distances.double()
        if shape is not None:
            times = times.reshape(shape)
            distances = distances.reshape(shape) if distances is not None else None
        return self._cost.combine(times, distances)

    def trace_costs(self, block: int) -> torch.Tensor:
        """Return per-trace costs for a trace block, float64."""
        prims, width, lengths = self._traces[block]
        t2 = d2 = None
        if width >= 2:
            t2 = self._times[block].reshape(len(prims), width - 1)
            if self._distances[block] is not None:
                d2 = self._distances[block].reshape(len(prims), width - 1)
        return self._cost.trace_cost_rows(prims, lengths, t2, d2)

    def distances(self, block: int, shape=None) -> torch.Tensor:
        """Return one block's unweighted distance rows, float64."""
        distances = self._distances[block]
        assert distances is not None
        distances = distances.double()
        return distances.reshape(shape) if shape is not None else distances

    def trace_distances(self, block: int) -> torch.Tensor:
        """Return additive distance for each trace in a padded block."""
        prims, width, lengths = self._traces[block]
        if width < 2:
            return torch.zeros(len(prims), dtype=torch.float64)
        rows = self.distances(block).reshape(len(prims), width - 1)
        return torch.tensor(
            [
                float(rows[index, : length - 1].sum())
                for index, length in enumerate(lengths)
            ],
            dtype=torch.float64,
        )


def _relaxed_robot_distance(spec, q0: torch.Tensor) -> float:
    """Batch one robot's roadmap-free stage-distance lower bound."""
    pairs = BatchedPairCosts()
    frontier = q0.cpu().to(torch.float32).reshape(1, -1)
    hops = []
    plans = []
    for stage in spec.stages:
        if stage.manips:
            prims = list(stage.manips)
            target = spec.roadmap.nodes[
                [prim.entry_of(spec.agent) for prim in prims]
            ]
            by_exit: dict[int, list[int]] = {}
            for index, prim in enumerate(prims):
                by_exit.setdefault(prim.exit_of(spec.agent), []).append(index)
            after = spec.roadmap.nodes[list(by_exit)]
            trace_block = pairs.append_trace_block(prims, spec.agent)
            plans.append(("manip", list(by_exit.values()), trace_block))
        else:
            target = after = spec.roadmap.nodes[sorted(stage.goals)]
            plans.append(("travel",))
        hops.append(pairs.append_pairs(frontier, target))
        frontier = after
    pairs.finalize(spec.cost, w_sod=True)

    costs = torch.zeros(1, dtype=torch.float64)
    for (block, shape), plan in zip(hops, plans):
        arrive = (costs.unsqueeze(1) + pairs.distances(block, shape)[0]).amin(
            dim=0
        )
        if plan[0] == "manip":
            through = arrive + pairs.trace_distances(plan[2])
            costs = torch.stack(
                [through[group].amin() for group in plan[1]]
            )
        else:
            costs = arrive
    return float(costs.amin())


def frozen_timeline(
    problem: Problem, robot: int, sequences: list[list[Segment]], plan: TickPlan
) -> torch.Tensor:
    """Return floored per-tick times for robots held fixed."""
    frozen = [i for i in range(problem.num_agents) if i != robot]
    if not frozen:
        return torch.zeros(plan.paths[robot].shape[0] - 1)
    rows = torch.stack([
        problem.agents[i].cost.segment_time(plan.paths[i][:-1].cpu(), plan.paths[i][1:].cpu())
        for i in frozen
    ])
    floors = [floor for i in frozen for floor in robot_floors(problem, i, sequences[i])]
    return replay_floors(rows.amax(dim=0), floors)


def blame_pick(times: PlanTimes, available: list[int]) -> int:
    """Choose the available robot most often on the critical path."""
    blame = times.max_robot[times.base > 0]
    counts = torch.bincount(blame, minlength=times.per_robot.shape[0])
    return max(available, key=lambda robot: (int(counts[robot]), -robot))
