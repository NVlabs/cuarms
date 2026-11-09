# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Ordering checks after an edit: dependencies between operations and resting-object windows."""
from __future__ import annotations

import torch

from cuarms.overlap import overlap_swept
from cuarms.problem import Problem, ManipPrimitive
from cuarms.refine.geometry import (
    PlanGeometry,
    _segment_travel_spheres,
    held_after_manips,
    held_at,
    member_window,
    op_completion_ticks,
)
from cuarms.retime import TickPlan
from cuarms.segments import ManipSeg, Segment, sequence_boundaries, stage_index


def op_requires(problem: Problem, agent: int, prim: ManipPrimitive) -> frozenset:
    """Return a primitive's full prerequisite set."""
    stage = problem.agents[agent].stages[stage_index(problem, agent, prim)]
    return stage.requires | problem.extra_requires.get(prim.op, frozenset())


def earliest_starts(
    problem: Problem, robot: int, completion: dict[int, int]
) -> list[int]:
    """Earliest start of each stage imposed by frozen prerequisites."""
    spec = problem.agents[robot]
    own = {stage.op for stage in spec.stages if stage.op is not None}
    out = []
    for index, stage in enumerate(spec.stages):
        requires = stage.requires
        if stage.op is not None:
            requires |= problem.extra_requires.get(stage.op, frozenset())
        frozen = sorted(op for op in requires if op not in own)
        assert all(op in completion for op in frozen), (
            f"robot {robot} stage {index}: prerequisite {frozen} never completed"
        )
        earliest = max((completion[op] + 1 for op in frozen), default=0)
        if earliest and not stage.manips:
            raise NotImplementedError(
                f"robot {robot} travel stage {index} has prerequisites {frozen}"
            )
        out.append(earliest)
    return out


def latest_completions(problem: Problem, robot: int, sequences) -> dict[int, int]:
    """Latest completion allowed by frozen dependent stages."""
    latest: dict[int, int] = {}
    for other, sequence in enumerate(sequences):
        if other == robot:
            continue
        bounds = sequence_boundaries(problem, other, sequence)
        for segment, at in zip(sequence, bounds):
            if isinstance(segment, ManipSeg):
                for op in op_requires(problem, other, segment.prim):
                    latest[op] = min(latest.get(op, at - 1), at - 1)
    return latest


def _precedence_ok(
    problem: Problem,
    sequences: list[list[Segment]],
    completion: dict[int, int],
) -> bool:
    for agent, sequence in enumerate(sequences):
        bounds = sequence_boundaries(problem, agent, sequence)
        for segment, at in zip(sequence, bounds):
            if not isinstance(segment, ManipSeg):
                continue
            for op in op_requires(problem, agent, segment.prim):
                if op in completion and at <= completion[op]:
                    return False
    return True


def schedule_ok(
    problem: Problem,
    geometry: PlanGeometry,
    sequences: list[list[Segment]],
    robot: int,
    old_plan: TickPlan,
    new_plan: TickPlan,
    member_margin: float,
) -> bool:
    """Check precedence and newly exposed resting-object intervals."""
    old_completion = op_completion_ticks(problem, old_plan)
    new_completion = op_completion_ticks(problem, new_plan)
    if old_completion == new_completion:
        return True
    if not _precedence_ok(problem, sequences, new_completion):
        return False
    if not problem.members:
        return True

    total = geometry.ticks
    device = geometry.per_tick.device
    for member in problem.members:
        window = member_window(member, new_completion, total)
        if window is None:
            continue
        old_first, old_last = member_window(member, old_completion, total) or (0, 0)
        new_first, new_last = window
        grown = (
            (new_first, min(new_last, old_first)),
            (max(new_first, old_last), new_last),
        )
        spheres = member.spheres.to(device).reshape(1, -1, 4)
        for first, last in grown:
            if first >= last:
                continue
            others = geometry.others(robot)[first:last]
            if bool(overlap_swept(others.unsqueeze(0), spheres, member_margin).any()):
                return False
            if _travel_hits_member(
                problem, robot, sequences[robot], first, last, spheres, member_margin
            ):
                return False
    return True


def _travel_hits_member(
    problem: Problem,
    robot: int,
    sequence: list[Segment],
    first: int,
    last: int,
    member: torch.Tensor,
    margin: float,
) -> bool:
    """Check one robot's travel spheres over a tick interval, between its ticks too."""
    held_of = held_after_manips(problem, robot)
    bounds = sequence_boundaries(problem, robot, sequence)
    manips_done = 0
    for segment, at, end in zip(sequence, bounds, bounds[1:]):
        lo, hi = max(at, first), min(end, last)
        if isinstance(segment, ManipSeg):
            manips_done += 1
        elif lo < hi:
            spheres = _segment_travel_spheres(
                problem, robot, segment, held_at(held_of, manips_done)
            )[lo - at:hi - at].to(member.device)
            if bool(overlap_swept(spheres.unsqueeze(0), member, margin).any()):
                return True
        if end >= last:
            break
    return False
