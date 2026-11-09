# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Edits to one robot's segment sequence, and helpers to splice them in and find travel windows."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Union

import torch

from cuarms.problem import Problem
from cuarms.spheres import pool_edge_rows
from cuarms.segments import (
    Free,
    Hold,
    ManipSeg,
    Segment,
    segment_ticks,
    sequence_boundaries,
)


@dataclass
class CertRows:
    """Per-tick geometry used to certify one edit."""

    ticks: torch.Tensor  # [R] long, global tick of each row
    spheres: torch.Tensor  # [R, S, 4] device, held object composed in
    # -1 marks travel; manipulation rows carry their op id.
    manip_op: Optional[torch.Tensor] = None


CertRowsSource = Union[CertRows, Callable[[], CertRows]]


@dataclass(frozen=True)
class ReplacementCostRows:
    """Exact unweighted time and optional distance rows for one edit."""

    times: torch.Tensor
    distances: Optional[torch.Tensor]


@dataclass
class Edit:
    """A length-preserving replacement over one robot's tick window."""

    robot: int
    first: int
    last: int
    replacement: list[Segment]
    cert: CertRowsSource
    meta: dict = field(default_factory=dict)
    replacement_cost_rows: Optional[ReplacementCostRows] = None


def materialize_cert_rows(edit: Edit) -> CertRows:
    """Resolve one edit's certification geometry at most once."""
    if callable(edit.cert):
        edit.cert = edit.cert()
    return edit.cert


def op_completion_ticks_of_sequence(
    problem: Problem, robot: int, sequence: list[Segment]
) -> dict[int, int]:
    """Map a sequence's manipulation ops to completion ticks."""
    bounds = sequence_boundaries(problem, robot, sequence)
    return {
        segment.prim.op: last - 1
        for segment, last in zip(sequence, bounds[1:])
        if isinstance(segment, ManipSeg)
    }


def completion_shifts(
    problem: Problem, robot: int, sequence: list[Segment], spliced: list[Segment]
) -> dict[int, int]:
    """Return completion-tick changes between two sequences. Single-robot by
    construction: a multi-participant op's true completion is the max over
    participants, so no edit may re-time one — the moves skip coupled spans
    (coupled_span_skips) and this asserts none slipped through."""
    old = op_completion_ticks_of_sequence(problem, robot, sequence)
    new = op_completion_ticks_of_sequence(problem, robot, spliced)
    shifts = {op: new[op] - old[op] for op in old if new.get(op, old[op]) != old[op]}
    coupled = {
        segment.prim.op for segment in sequence
        if isinstance(segment, ManipSeg) and len(segment.prim.participants) > 1
    }
    assert not shifts.keys() & coupled, (
        f"edit re-times coupled ops {sorted(shifts.keys() & coupled)}:"
        " one participant's shift would mis-position member windows and"
        " requires pre-checks priced off the shared completion"
    )
    return shifts


def coupled_span_count(sequence: list[Segment]) -> int:
    """Multi-participant ManipSegs in a segment run — coupled spans no edit
    may move (the moves surface skips as meta['coupled_span_skips'])."""
    return sum(
        1 for segment in sequence
        if isinstance(segment, ManipSeg) and len(segment.prim.participants) > 1
    )


def travel_windows(
    problem: Problem, robot: int, sequence: list[Segment]
) -> list[tuple[int, int]]:
    """Return maximal travel-only tick windows."""
    bounds = sequence_boundaries(problem, robot, sequence)
    stretches: list[tuple[int, int]] = []
    open_at: Optional[int] = None
    for segment, first, last in zip(sequence, bounds, bounds[1:]):
        if isinstance(segment, ManipSeg):
            if open_at is not None and first - open_at > 1:
                stretches.append((open_at, first))
            open_at = last
        elif open_at is None:
            open_at = first
    if open_at is not None and bounds[-1] - open_at > 1:
        stretches.append((open_at, bounds[-1]))
    return stretches


def _slice_segment(
    problem: Problem,
    robot: int,
    segment: Segment,
    keep_first: int,
    keep_last: int,
    held: Optional[int],
) -> Segment:
    """Keep a segment's local tick slice. A mid-Edge slice materializes as a
    Free with the roadmap pool's configs and (held-composed) sphere rows."""
    spec = problem.agents[robot]
    width = segment_ticks(segment, spec.roadmap.ticks_per_edge)
    if keep_first == 0 and keep_last == width:
        return segment
    assert not isinstance(segment, ManipSeg), "edits never cut a manipulation"
    if isinstance(segment, Hold):
        return Hold(segment.config, keep_last - keep_first, segment.node, segment.spheres)
    if isinstance(segment, Free):
        spheres = None if segment.spheres is None else segment.spheres[keep_first:keep_last]
        return Free(q_ticks=segment.q_ticks[keep_first:keep_last], spheres=spheres)
    return Free(
        q_ticks=spec.roadmap.edge_samples(segment.edge)[keep_first:keep_last],
        spheres=pool_edge_rows(spec.spheres, held, segment.edge)[
            keep_first:keep_last
        ],
    )


def tail_slice(
    problem: Problem, robot: int, sequence: list[Segment],
    bounds: list[int], from_tick: int,
) -> list[Segment]:
    """Segments covering [from_tick, end), the boundary segment sliced."""
    from cuarms.refine.geometry import held_after_manips, held_at

    held_of: Optional[list[Optional[int]]] = None
    manips_done = 0
    out: list[Segment] = []
    for segment, first, last in zip(sequence, bounds, bounds[1:]):
        if first >= from_tick:
            out.append(segment)
        elif last > from_tick:
            if held_of is None:
                held_of = held_after_manips(problem, robot)
            out.append(
                _slice_segment(problem, robot, segment, from_tick - first,
                               last - first, held_at(held_of, manips_done))
            )
        if isinstance(segment, ManipSeg):
            manips_done += 1
    return out


def splice(
    problem: Problem, robot: int, sequence: list[Segment], edit: Edit
) -> list[Segment]:
    """Splice an edit into a sequence."""
    from cuarms.refine.geometry import held_after_manips, held_at

    ticks_per_edge = problem.agents[robot].roadmap.ticks_per_edge
    replacement_ticks = sum(
        segment_ticks(seg, ticks_per_edge) for seg in edit.replacement
    )
    assert replacement_ticks == edit.last - edit.first, (
        f"replacement spans {replacement_ticks} ticks, window is "
        f"{edit.last - edit.first}"
    )
    bounds = sequence_boundaries(problem, robot, sequence)
    held_of: Optional[list[Optional[int]]] = None
    manips_done = 0
    out: list[Segment] = []
    inserted = False

    def sliced(segment: Segment, keep_first: int, keep_last: int) -> Segment:
        nonlocal held_of
        if held_of is None:
            held_of = held_after_manips(problem, robot)
        return _slice_segment(
            problem, robot, segment, keep_first, keep_last,
            held_at(held_of, manips_done),
        )

    for segment, first, last in zip(sequence, bounds, bounds[1:]):
        if last <= edit.first:
            out.append(segment)
        elif first >= edit.last:
            if not inserted:
                out.extend(edit.replacement)
                inserted = True
            out.append(segment)
        else:
            if first < edit.first:
                out.append(sliced(segment, 0, edit.first - first))
            if not inserted:
                out.extend(edit.replacement)
                inserted = True
            if last > edit.last:
                out.append(sliced(segment, edit.last - first, last - first))
        if isinstance(segment, ManipSeg):
            manips_done += 1
    if not inserted:
        out.extend(edit.replacement)
    return out
