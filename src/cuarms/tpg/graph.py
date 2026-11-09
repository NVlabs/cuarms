# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Fixed-precedence scheduling for committed cuArms paths.

A temporal plan graph keeps each robot's path and the order in which robots pass
through shared space, then schedules every step at the earliest time its
predecessors allow. Geometry never changes, only timing.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch

from cuarms.overlap import gate_pairs, overlap_pairs
from cuarms.problem import Problem, ManipPrimitive
from cuarms.profiling import phase
from cuarms.refine.geometry import frozen_path, member_gating
from cuarms.refine.schedule import op_requires
from cuarms.retime import TickPlan, TimeFloor, floored_tick_times
from cuarms.segments import (
    Hold,
    ManipSeg,
    Segment,
    manip_floor,
    segment_configs,
    sequence_boundaries,
    stage_index,
)
from cuarms.spheres import cluster_bounds, pad_sphere_sets, pad_to_width, row_bounds


_PAIR_CHUNK = 4_194_304
_ROW_PAIR_CHUNK = 1_048_576


class TPGScheduleError(RuntimeError):
    """The fixed precedence graph has no schedule."""


@dataclass(frozen=True)
class TPGAction:
    """One uninterrupted manipulation trace in a robot's node path."""

    robot: int
    stage: int
    first: int
    last: int
    primitive: ManipPrimitive = field(compare=False)


@dataclass(frozen=True)
class TPGBuildStats:
    nodes: int
    sequence_edges: int
    collision_edges: int
    task_edges: int
    member_edges: int
    geometry_rows: int
    gated_pairs: int
    colliding_row_pairs: int
    geometry_seconds: float
    collision_seconds: float
    precedence_seconds: float
    assemble_seconds: float

    @property
    def seconds(self) -> float:
        return (
            self.geometry_seconds
            + self.collision_seconds
            + self.precedence_seconds
            + self.assemble_seconds
        )


@dataclass(frozen=True)
class _Occupancy:
    robot: int
    first_node: int
    last_node: int
    original_first: int
    original_last: int
    row: int

@dataclass
class _RobotPath:
    configs: list[torch.Tensor]
    occupancies: list[_Occupancy]
    actions: list[TPGAction]


@dataclass(frozen=True)
class TemporalPlanGraph:
    """A fixed-order TPG over compacted refined paths."""

    paths: tuple[torch.Tensor, ...]
    edges: torch.Tensor = field(repr=False, compare=False)
    path_offsets: tuple[int, ...]
    actions: tuple[TPGAction, ...]
    durations: tuple[torch.Tensor, ...] = field(repr=False, compare=False)
    stats: TPGBuildStats

    @classmethod
    def build(
        cls, problem: Problem, sequences: list[list[Segment]]
    ) -> "TemporalPlanGraph":
        """Build a fixed-order TPG from one feasible committed cuArms solution."""
        _supported(problem, sequences)
        timing = {}
        with phase("tpg/build/geometry", timing, "geometry_seconds"):
            frozen = [
                frozen_path(problem, robot, sequence)
                for robot, sequence in enumerate(sequences)
            ]
            row_offsets = _offsets(tuple(path.rows.shape[0] for path in frozen))
            robot_paths = []
            for robot, sequence in enumerate(sequences):
                path = _compact_path(
                    problem, robot, sequence, frozen[robot], row_offsets[robot]
                )
                robot_paths.append(path)
            geometry_rows = pad_to_width([path.rows for path in frozen])
            row_counts = torch.tensor(
                [path.rows.shape[0] for path in frozen],
                device=geometry_rows.device,
            )
            row_robot = torch.repeat_interleave(
                torch.arange(problem.num_agents, device=geometry_rows.device),
                row_counts,
            )

        with phase("tpg/build/collision", timing, "collision_seconds"):
            colliding_rows, gated_pairs = _colliding_row_tensor(
                geometry_rows, row_robot, problem.config.table.margin
            )
        device = geometry_rows.device
        path_offsets = _offsets(tuple(len(path.configs) for path in robot_paths))
        with phase("tpg/build/precedence", timing, "precedence_seconds"):
            collision_edges = _collision_edges(
                robot_paths,
                colliding_rows,
                row_offsets[-1],
                path_offsets,
                device,
            )
            member_edges = _member_edges(
                problem, robot_paths, geometry_rows, path_offsets, device
            )
        del frozen, geometry_rows, row_counts, row_robot

        with phase("tpg/build/assemble", timing, "assemble_seconds"):
            sequence_edges = _sequence_edges(path_offsets, device)
            task_edges = _task_edges(
                problem, robot_paths, path_offsets, device
            )
            edges = torch.cat((sequence_edges, collision_edges, task_edges, member_edges))
            paths = tuple(torch.stack(path.configs) for path in robot_paths)
            actions = tuple(action for path in robot_paths for action in path.actions)
            durations = _node_durations(problem, paths, actions)
        return cls(
            paths=paths,
            edges=edges,
            path_offsets=path_offsets,
            actions=actions,
            durations=durations,
            stats=TPGBuildStats(
                nodes=path_offsets[-1],
                sequence_edges=sequence_edges.shape[0],
                collision_edges=collision_edges.shape[0],
                task_edges=task_edges.shape[0],
                member_edges=member_edges.shape[0],
                geometry_rows=row_offsets[-1],
                gated_pairs=gated_pairs,
                colliding_row_pairs=colliding_rows.shape[0],
                **timing,
            ),
        )

    def execute(self) -> TickPlan:
        """Return the earliest no-delay lockstep execution allowed by this TPG."""
        with phase("tpg/execute/transfer"):
            edges = self.edges.tolist()
            duration_dtype = (
                np.float32 if self.durations[0].dtype == torch.float32 else np.float64
            )
            durations = np.asarray(
                torch.cat(self.durations).tolist(), dtype=duration_dtype
            )
        with phase("tpg/execute/schedule"):
            starts, finishes = _earliest_schedule(
                self.path_offsets, edges, durations
            )
            timeline = np.unique(np.concatenate((
                np.zeros(1, dtype=starts.dtype),
                *(starts[first + 1:last] for first, last in zip(
                    self.path_offsets, self.path_offsets[1:]
                )),
                *(finishes[first + 1:last] for first, last in zip(
                    self.path_offsets, self.path_offsets[1:]
                )),
            )))
        tick_of = {seconds: tick for tick, seconds in enumerate(timeline)}
        with phase("tpg/execute/sample"):
            output_paths = [
                _sample_path(
                    path,
                    starts[first:last],
                    finishes[first:last],
                    timeline,
                )
                for path, first, last in zip(
                    self.paths, self.path_offsets, self.path_offsets[1:]
                )
            ]
        floors: list[tuple[int, TimeFloor]] = []
        scheduled_events = []
        completion_ticks = {}
        for action in self.actions:
            prim = action.primitive
            offset = self.path_offsets[action.robot]
            first = tick_of[finishes[offset + action.first]]
            last = tick_of[finishes[offset + action.last]]
            if prim.min_duration > 0.0 and action.robot == prim.agent:
                floors.append(
                    (action.robot, manip_floor(first, last - first + 1,
                                               prim.min_duration, prim.paced))
                )
            if action.robot == prim.agent:
                for event in prim.events:
                    event_node = action.first + event.tick
                    event_tick = tick_of[finishes[offset + event_node]]
                    event_start = tick_of[starts[offset + event_node]]
                    scheduled_events.append(
                        ((event_tick, action.robot, event),
                         (event_start, event_tick))
                    )
            completion_ticks[(action.robot, action.stage)] = last
        floors.sort(key=lambda item: (item[1].first, item[0]))
        scheduled_events.sort(key=lambda item: (item[0][0], item[0][1]))
        return TickPlan(
            paths=output_paths,
            time_floors=tuple(floor for _, floor in floors),
            events=tuple(item[0] for item in scheduled_events),
            stage_completion_ticks=completion_ticks,
            distance_paths=self.paths,
            event_spans=tuple(item[1] for item in scheduled_events),
        )


def _supported(problem: Problem, sequences: list[list[Segment]]) -> None:
    for robot, sequence in enumerate(sequences):
        assert sequence, "a TPG path cannot be empty"
        first = segment_configs(sequence[0], problem.agents[robot])[0]
        start = problem.agents[robot].roadmap.nodes[
            problem.agents[robot].start_node
        ]
        assert torch.equal(first, start), "a TPG path must start at the agent start"
        for segment in sequence:
            if not isinstance(segment, ManipSeg):
                continue
            prim = segment.prim
            if len(prim.participants) != 1:
                raise NotImplementedError("TPG coupled actions are not implemented")
            if prim.exchange_ops:
                raise NotImplementedError("TPG exchange synchronization is not implemented")


def _compact_path(problem, robot, sequence, frozen, row_offset) -> _RobotPath:
    spec = problem.agents[robot]
    bounds = sequence_boundaries(problem, robot, sequence)
    row_of = frozen.row_of
    configs: list[torch.Tensor] = []
    occupancies: list[_Occupancy] = []
    actions: list[TPGAction] = []

    for segment, first, last in zip(sequence, bounds, bounds[1:]):
        chunk = segment_configs(segment, spec)
        if isinstance(segment, Hold):
            local_first = len(configs)
            configs.append(chunk[0])
            spans = [(local_first, local_first, first, last)]
        elif isinstance(segment, ManipSeg):
            trace = segment.prim.trace_of(robot)
            local_first = len(configs)
            configs.extend(trace)
            if segment.pad:
                configs.append(trace[-1])
            local_last = len(configs) - 1
            spans = [(local_first, local_last, first, last)]
            stage = stage_index(problem, robot, segment.prim)
            actions.append(
                TPGAction(robot, stage, local_first, local_last, segment.prim)
            )
        else:
            local_first = len(configs)
            configs.extend(chunk)
            spans = [
                (local_first + tick, local_first + tick, first + tick, first + tick + 1)
                for tick in range(chunk.shape[0])
            ]
        for node_first, node_last, old_first, old_last in spans:
            rows = row_of[old_first:old_last]
            assert (rows == rows[0]).all() or not isinstance(segment, (Hold, ManipSeg))
            source_row = row_offset + int(rows[0])
            occupancies.append(
                _Occupancy(
                    robot, node_first, node_last, old_first, old_last,
                    source_row,
                )
            )
    return _RobotPath(configs, occupancies, actions)


def _colliding_row_tensor(rows, row_robot, margin: float) -> tuple[torch.Tensor, int]:
    bounds = row_bounds(rows)
    clusters = cluster_bounds(rows)
    width = rows.shape[0]
    row_chunk = math.isqrt(_PAIR_CHUNK)
    pairs = []
    gated_pairs = 0
    for left_first in range(0, width, row_chunk):
        for right_first in range(0, width, row_chunk):
            right_last = min(right_first + row_chunk, width)
            right_width = right_last - right_first
            keys = gate_pairs(
                bounds[left_first : left_first + row_chunk],
                bounds[right_first:right_last],
                clusters[left_first : left_first + row_chunk],
                clusters[right_first:right_last],
                margin,
            )
            gated_pairs += keys.shape[0]
            left = keys // right_width + left_first
            right = keys % right_width + right_first
            keep = (left < right) & (row_robot[left] != row_robot[right])
            left, right = left[keep], right[keep]
            verdict = overlap_pairs(rows, rows, left, right, margin)
            pairs.append(torch.stack([left[verdict], right[verdict]], dim=1))
    result = torch.cat(pairs) if pairs else torch.empty(
        (0, 2), dtype=torch.long, device=rows.device
    )
    order = torch.argsort(result[:, 0] * width + result[:, 1])
    return result[order], gated_pairs


def _offsets(lengths) -> tuple[int, ...]:
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    return tuple(offsets)


def _sequence_edges(offsets, device) -> torch.Tensor:
    chunks = [
        torch.stack((
            torch.arange(offsets[robot], offsets[robot + 1] - 1, device=device),
            torch.arange(offsets[robot] + 1, offsets[robot + 1], device=device),
        ), dim=1)
        for robot in range(len(offsets) - 1)
        if offsets[robot + 1] - offsets[robot] > 1
    ]
    return torch.cat(chunks) if chunks else torch.empty((0, 2), dtype=torch.long, device=device)


def _collision_edges(
    paths: list[_RobotPath],
    colliding_rows: torch.Tensor,
    num_rows: int,
    path_offsets: tuple[int, ...],
    device: torch.device,
) -> torch.Tensor:
    """Reduce all incumbent-oriented occupancy conflicts on the device."""
    if not colliding_rows.numel():
        return torch.empty((0, 2), dtype=torch.long, device=device)

    values = [
        (occupancy.row, occupancy.robot, occupancy.first_node,
         occupancy.last_node, occupancy.original_first, occupancy.original_last)
        for path in paths
        for occupancy in path.occupancies
    ]
    occupancies = torch.tensor(values, dtype=torch.long, device=device)
    row, robot, first_node, last_node, original_first, original_last = (
        occupancies.unbind(dim=1)
    )
    order = torch.argsort(row)
    counts = torch.bincount(row, minlength=num_rows)
    starts = torch.cumsum(counts, dim=0) - counts
    offsets = torch.tensor(path_offsets[:-1], dtype=torch.long, device=device)
    lengths = torch.tensor(
        [len(path.configs) for path in paths], dtype=torch.long, device=device
    )
    latest = torch.full(
        (path_offsets[-1] * len(paths),), -1, dtype=torch.long, device=device
    )

    for chunk in colliding_rows.split(_ROW_PAIR_CHUNK):
        left_row, right_row = chunk.unbind(dim=1)
        left_count, right_count = counts[left_row], counts[right_row]
        sizes = left_count * right_count
        pair = torch.repeat_interleave(
            torch.arange(chunk.shape[0], device=device), sizes
        )
        prefix = torch.cumsum(sizes, dim=0) - sizes
        local = torch.arange(pair.shape[0], device=device) - torch.repeat_interleave(
            prefix, sizes
        )
        right_width = right_count[pair]
        left = order[starts[left_row[pair]] + torch.div(
            local, right_width, rounding_mode="floor"
        )]
        right = order[starts[right_row[pair]] + local.remainder(right_width)]

        left_before = original_last[left] <= original_first[right]
        right_before = original_last[right] <= original_first[left]
        torch._assert_async(
            (left_before | right_before).all(),
            "the incumbent overlaps colliding TPG occupancies",
        )
        earlier = torch.where(left_before, left, right)
        later = torch.where(left_before, right, left)
        release = last_node[earlier] + 1
        torch._assert_async(
            (release < lengths[robot[earlier]]).all(),
            "a final TPG occupancy cannot precede a colliding node",
        )
        source = offsets[robot[earlier]] + release
        target = offsets[robot[later]] + first_node[later]
        key = target * len(paths) + robot[earlier]
        latest.scatter_reduce_(0, key, source, reduce="amax", include_self=True)

    active = torch.nonzero(latest >= 0, as_tuple=False).flatten()
    return torch.stack((latest[active], torch.div(
        active, len(paths), rounding_mode="floor"
    )), dim=1)


def _member_edges(problem, paths, rows, offsets, device) -> torch.Tensor:
    """Order occupancies that overlap a resting member around its lifetime.

    A member rests from its producer's completion to its remover's (refine's
    member window). An overlapping occupancy before the window must release
    before the producer's arm leaves the placement; one after it waits until
    the remover's arm has left. Exempt ops (producer, remover, ignore_members)
    are not ordered, and an overlap inside the window is a malformed incumbent.
    A manipulation overlaps the members its exact trace hits (preflight's
    member_hits, which also set its ordering requirements); other occupancies
    overlap by their rows, the spheres the search checked.
    """
    if not problem.members:
        return torch.empty((0, 2), dtype=torch.long, device=device)
    actions = {action.primitive.op: action for path in paths for action in path.actions}
    occupancy_op, completion = {}, {}
    for path in paths:
        first_of = {action.first: action for action in path.actions}
        for occupancy in path.occupancies:
            action = first_of.get(occupancy.first_node)
            if action is not None and action.last == occupancy.last_node:
                occupancy_op[(occupancy.robot, occupancy.first_node)] = action.primitive.op
                completion[action.primitive.op] = occupancy.original_last - 1
    occupancies = [occupancy for path in paths for occupancy in path.occupancies]
    total = max(occupancy.original_last for occupancy in occupancies)
    gating = member_gating(problem, completion, total)

    unique_rows = sorted({
        occupancy.row for occupancy in occupancies
        if (occupancy.robot, occupancy.first_node) not in occupancy_op
    })
    members = pad_sphere_sets([member.spheres.to(device) for member in problem.members])
    row_index = torch.tensor(unique_rows, dtype=torch.long, device=device).repeat_interleave(len(problem.members))
    member_index = torch.arange(len(problem.members), device=device).repeat(len(unique_rows))
    hit = overlap_pairs(
        rows, members, row_index, member_index, problem.config.preflight.member_margin
    )
    hits = {}
    for row, member in zip(row_index[hit].tolist(), member_index[hit].tolist()):
        hits.setdefault(row, []).append(member)

    def members_hit(occupancy):
        op = occupancy_op.get((occupancy.robot, occupancy.first_node))
        if op is None:
            return hits.get(occupancy.row, ())
        prim = actions[op].primitive
        if prim.member_hits is None:
            raise ValueError(f"{prim.label} has no member_hits: run preflight with fk_spheres")
        return sorted(prim.member_hits)

    edges = set()
    for occupancy in occupancies:
        for index in members_hit(occupancy):
            window, _, exempt = gating[index]
            if window is None or occupancy_op.get((occupancy.robot, occupancy.first_node)) in exempt:
                continue
            member = problem.members[index]
            if occupancy.original_last <= window[0]:
                producer = actions[member.produced_by]
                source = (occupancy.robot, occupancy.last_node + 1)
                target = (producer.robot, producer.last + 1)
            elif occupancy.original_first >= window[1]:
                remover = actions[member.removed_by]
                source = (remover.robot, remover.last + 1)
                target = (occupancy.robot, occupancy.first_node)
            else:
                raise AssertionError(f"the incumbent occupies resting member {index}")
            if source[0] == target[0]:
                continue
            for robot, node in (source, target):
                assert node < len(paths[robot].configs), "a member edge needs a following node"
            edges.add((offsets[source[0]] + source[1], offsets[target[0]] + target[1]))
    return torch.tensor(sorted(edges), dtype=torch.long, device=device).reshape(-1, 2)


def _task_edges(problem, paths, offsets, device) -> torch.Tensor:
    actions = {action.primitive.op: action for path in paths for action in path.actions}
    edges = []
    for action in actions.values():
        for required in op_requires(problem, action.robot, action.primitive):
            prerequisite = actions.get(required)
            assert prerequisite is not None, f"required op {required} was not executed"
            edges.append(
                (offsets[prerequisite.robot] + prerequisite.last,
                 offsets[action.robot] + action.first)
            )
    return torch.tensor(edges, dtype=torch.long, device=device).reshape(-1, 2)


def _node_durations(problem, paths, actions) -> tuple[torch.Tensor, ...]:
    by_robot = [[] for _ in paths]
    for action in actions:
        by_robot[action.robot].append(action)
    durations = []
    for robot, path in enumerate(paths):
        floors = []
        events = []
        for action in by_robot[robot]:
            prim = action.primitive
            if prim.min_duration > 0.0 and robot == prim.agent:
                floors.append(
                    manip_floor(action.first, action.last - action.first + 1,
                                prim.min_duration, prim.paced)
                )
            if robot == prim.agent:
                events.extend(
                    (action.first + event.tick, robot, event)
                    for event in prim.events
                )
        local = TickPlan([path], time_floors=tuple(floors), events=tuple(events))
        segment_times = floored_tick_times(local, [problem.agents[robot].cost])
        durations.append(torch.cat([segment_times.new_zeros(1), segment_times]))
    return tuple(durations)


def _sample_path(path, starts, finishes, timeline) -> torch.Tensor:
    timeline = np.asarray(timeline)
    completed = np.searchsorted(finishes[1:], timeline, side="right")
    completed = np.minimum(completed, path.shape[0] - 1)
    following = np.minimum(completed + 1, path.shape[0] - 1)
    moving = (
        (completed < path.shape[0] - 1)
        & (starts[following] <= timeline)
        & (timeline < finishes[following])
    )
    timeline64 = timeline.astype(np.float64)
    starts64 = starts.astype(np.float64)
    finishes64 = finishes.astype(np.float64)
    width = finishes64[following] - starts64[following]
    alpha = np.zeros(timeline.shape, dtype=np.float64)
    alpha[moving] = (
        (timeline64[moving] - starts64[following[moving]]) / width[moving]
    )
    completed_index = torch.as_tensor(completed, device=path.device)
    following_index = torch.as_tensor(following, device=path.device)
    blend = torch.as_tensor(alpha, dtype=path.dtype, device=path.device)
    return (
        path[completed_index] * (1.0 - blend[:, None])
        + path[following_index] * blend[:, None]
    )


def _earliest_schedule(path_offsets, edges, durations):
    num_nodes = path_offsets[-1]
    indegree = [0] * num_nodes
    successors = [[] for _ in range(num_nodes)]
    for source, target in edges:
        indegree[target] += 1
        successors[source].append(target)
    if any(indegree[offset] for offset in path_offsets[:-1]):
        raise TPGScheduleError("a TPG initial node has an unmet predecessor")

    ready = [node for node, degree in enumerate(indegree) if degree == 0]
    starts = np.zeros(num_nodes, dtype=durations.dtype)
    finishes = np.zeros(num_nodes, dtype=durations.dtype)
    visited = 0
    while ready:
        node = ready.pop()
        finishes[node] = starts[node] + durations[node]
        visited += 1
        for target in successors[node]:
            starts[target] = max(starts[target], finishes[node])
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if visited != num_nodes:
        raise TPGScheduleError("TPG dependencies contain a cycle")
    return starts, finishes
