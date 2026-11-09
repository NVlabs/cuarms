# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Helpers for edits that slide the rest of a robot's plan earlier.

Shortening a window alone leaves the saved ticks as a hold in the middle of the plan, with
later manipulations at their old ticks. Sliding everything after the window earlier, and
parking the saved ticks at the end, turns the saving into makespan.
"""
from __future__ import annotations

from typing import Optional

import torch

from cuarms.problem import Problem
from cuarms.refine.geometry import held_after_manips
from cuarms.refine.moves.base import CertRows
from cuarms.refine.schedule import op_requires
from cuarms.refine.state import RefineState
from cuarms.segments import (
    Free,
    Hold,
    ManipSeg,
    Segment,
    segment_configs,
)
from cuarms.spheres import PAD_RADIUS, pool_node_row


def shifted_requires_ok(
    problem: Problem,
    robot: int,
    sequence: list[Segment],
    bounds: list[int],
    hold_end: int,
    d: int,
    incumbent_completion: dict[int, int],
    robot_completion: dict[int, int],
) -> bool:
    """Pre-check prerequisite starts after shifting a window."""
    completion = dict(incumbent_completion)
    for op, tick in robot_completion.items():
        if tick >= hold_end - 1:
            completion[op] = tick - d
    for segment, seg_first in zip(sequence, bounds):
        if not isinstance(segment, ManipSeg) or seg_first < hold_end:
            continue
        new_start = seg_first - d
        for op in op_requires(problem, robot, segment.prim):
            other = completion.get(op)
            if other is not None and new_start <= other:
                return False
    return True


def final_occupancy(
    problem: Problem, state: RefineState, robot: int
) -> tuple[torch.Tensor, Optional[int], torch.Tensor]:
    """Return the robot's final config, node, and spheres."""
    sequence = state.sequences[robot]
    spec = problem.agents[robot]
    roadmap = spec.roadmap
    last = sequence[-1]
    config = segment_configs(last, spec)[-1]
    if isinstance(last, Hold):
        node = last.node
        spheres = last.spheres
    elif isinstance(last, ManipSeg):
        node, spheres = last.prim.exit_of(robot), None
    elif isinstance(last, Free):
        node = None
        spheres = None if last.spheres is None else last.spheres[-1]
    else:  # roadmap Edge
        node, spheres = int(roadmap.edge_to[last.edge]), None
    if spheres is None:
        assert node is not None, "off-roadmap final segment must carry spheres"
        held = held_after_manips(problem, robot)[-1]
        spheres = pool_node_row(spec.spheres, held, node)
    return config, node, spheres


def shifted_cert_rows(
    state: RefineState,
    robot: int,
    bounds: list[int],
    hold_end: int,
    d: int,
    final_spheres: torch.Tensor,
) -> CertRows:
    """Build certification rows for the shifted suffix."""
    geometry = state.geometry
    total = geometry.ticks
    own = geometry.per_tick[:, robot]  # [T, S, 4], PAD inside manip spans
    spans = [
        (at, seg_last, segment.prim)
        for segment, at, seg_last in zip(state.sequences[robot], bounds, bounds[1:])
        if isinstance(segment, ManipSeg) and at >= hold_end
    ]
    s_max = max(
        [own.shape[1], int(final_spheres.shape[0])]
        + [int(prim.swept.shape[0]) for _, _, prim in spans]
    )
    rows = torch.full((total - hold_end + d, s_max, 4), 0.0, device=own.device)
    rows[..., 3] = PAD_RADIUS
    ops = torch.full((rows.shape[0],), -1, dtype=torch.long)
    rows[: total - hold_end, : own.shape[1]] = own[hold_end:total]
    for first, last, prim in spans:
        sw = prim.swept.to(own.device)
        block = slice(first - hold_end, last - hold_end)
        rows[block, : sw.shape[0]] = sw
        ops[block] = prim.op
    tail = slice(total - hold_end, None)
    rows[tail, : final_spheres.shape[0]] = final_spheres.to(own.device)
    return CertRows(
        ticks=torch.arange(hold_end - d, total), spheres=rows, manip_op=ops
    )
