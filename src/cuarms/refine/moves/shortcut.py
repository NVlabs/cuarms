# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Shortcut edits: replace part of a robot's travel with a chord, the straight joint-space
segment between two configurations on its path.

Chords are enumerated within travel windows (between manipulations), checked against the
fixed scene at their midpoints, timed by a Pacing, and sampled into a batch for the selector.
A "path" edit holds the time it saves; a "prioritized" edit slides the rest of the robot's plan
earlier. Chord pools are cached and recomputed only for robots whose path changed.
"""
from __future__ import annotations

import functools
from enum import IntEnum
from typing import NamedTuple, Optional

import numpy as np
import torch

from cuarms.cost import CostModel
from cuarms.refine import ragged
from cuarms.refine.geometry import held_after_manips, held_at, op_completion_ticks
from cuarms.refine.moves.base import (
    CertRows,
    Edit,
    ReplacementCostRows,
    coupled_span_count,
    op_completion_ticks_of_sequence,
    tail_slice,
    travel_windows,
)
from cuarms.refine.moves.suffix import (
    final_occupancy,
    shifted_cert_rows,
    shifted_requires_ok,
)
from cuarms.refine.score import free_time
from cuarms.refine.state import RefineState
from cuarms.refine.stats import bump
from cuarms.problem import Problem, ManipPrimitive
from cuarms.profiling import phase
from cuarms.segments import Free, Hold, ManipSeg, sequence_boundaries
from cuarms.spheres import PAD_RADIUS, held_spheres_at, swept_envelope


def held_prim(
    problem: Problem, robot: int, sequence, window_first: int
) -> Optional[ManipPrimitive]:
    """Return the executed primitive for the carried object in a window."""
    held_of = held_after_manips(problem, robot)
    bounds = sequence_boundaries(problem, robot, sequence)
    manips_done = sum(
        1
        for segment, first in zip(sequence, bounds)
        if isinstance(segment, ManipSeg) and first < window_first
    )
    op = held_at(held_of, manips_done)
    if op is None:
        return None
    # Use the realized primitive, not another alternative for the same op.
    executed = None
    for segment, first in zip(sequence, bounds):
        if (
            isinstance(segment, ManipSeg)
            and first < window_first
            and segment.prim.op == op
            and segment.prim.held_spheres is not None
        ):
            executed = segment.prim
    if executed is not None:
        return executed
    # The sequence may start while already carrying the object.
    for spec_stage in problem.agents[robot].stages:
        for prim in spec_stage.manips:
            if prim.op == op and prim.held_spheres is not None:
                return prim
    return None


def _sample_ticks(
    path: torch.Tensor, n: int, cost: CostModel
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Pick <=n tick indices spread evenly in retime-law time, endpoints
    pinned. Returns (sorted unique indices, cumulative seconds per tick)."""
    cum = torch.cat([
        torch.zeros(1), cost.segment_time(path[:-1], path[1:]).cumsum(0)
    ])
    total = float(cum[-1])
    if total <= 0.0:
        return None
    targets = torch.linspace(0.0, total, min(n, path.shape[0]))
    idx = torch.searchsorted(cum, targets).clamp(0, path.shape[0] - 1)
    idx[0], idx[-1] = 0, path.shape[0] - 1
    return torch.unique(idx), cum


def _edge_samples(
    problem: Problem,
    samples: torch.Tensor,
    ii: torch.Tensor,
    jj: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Densify candidate chords at the collision-sampling bound."""
    tick_step = problem.config.roadmap.tick_step
    deltas = (samples[jj] - samples[ii]).abs().amax(-1)
    counts = (deltas / tick_step).ceil().long().clamp(min=1)
    edge_of, position = ragged.owners(counts)
    # The first sampled config belongs to the incoming edge.
    step_index = position + 1
    alpha = (step_index / counts[edge_of]).unsqueeze(-1)
    configs = samples[ii][edge_of] * (1 - alpha) + samples[jj][edge_of] * alpha
    return configs, counts, edge_of


class _WindowChords(NamedTuple):
    """Valid window-local chords and the sampled identity polyline."""

    first: int
    last: int
    t_i: torch.Tensor  # [C] long
    t_j: torch.Tensor  # [C] long
    saving: torch.Tensor  # [C] retime-law seconds vs the current route
    sample_ticks: torch.Tensor  # the window's sample grid (identity chord)
    polyline_ok: bool


class _PendingWindow(NamedTuple):
    first: int
    last: int
    t_i: torch.Tensor
    t_j: torch.Tensor
    saving: torch.Tensor
    sample_ticks: torch.Tensor
    configs: torch.Tensor
    edge_of: torch.Tensor
    poly_configs: torch.Tensor


def enumerate_chords(
    problem: Problem,
    state: RefineState,
    robot: int,
    windows: list[tuple[int, int]],
    meta: dict,
) -> list[_WindowChords]:
    """Enumerate saving-positive chords and batch their static screen."""
    config = problem.config.refine
    cost = problem.agents[robot].cost
    empty = torch.zeros(0, dtype=torch.long)

    def chordless(first: int, last: int, sample_ticks: torch.Tensor,
                  polyline_ok: bool = True):
        return _WindowChords(first, last, empty, empty,
                             torch.zeros(0), sample_ticks, polyline_ok)

    def poly_gap_configs(path: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Densify sampled-polyline gaps that cut incumbent corners."""
        g_i, g_j = idx[:-1], idx[1:]
        gaps = (g_j - g_i) >= 2
        if not bool(gaps.any()):
            return path.new_zeros((0, path.shape[1]))
        configs, _, _ = _edge_samples(problem, path, g_i[gaps], g_j[gaps])
        return configs

    pending: list[_PendingWindow] = []
    out: list[_WindowChords] = []
    for first, last in windows:
        path = state.plan.paths[robot][first:last]
        sampled = _sample_ticks(path, config.num_samples, cost)
        if sampled is None:
            out.append(chordless(first, last, empty))
            continue
        idx, cum = sampled
        ii, jj = torch.triu_indices(idx.numel(), idx.numel(), offset=1)
        t_i, t_j = idx[ii], idx[jj]
        direct = cost.segment_time(path[t_i], path[t_j])
        saving = (cum[t_j] - cum[t_i]) - direct
        keep = (t_j - t_i >= 2) & (saving > config.min_saving)
        bump(meta, "chords_screened", int((~keep).sum()))
        t_i, t_j, saving = t_i[keep], t_j[keep], saving[keep]
        poly = poly_gap_configs(path, idx)
        if t_i.numel() == 0 and poly.shape[0] == 0:
            out.append(chordless(first, last, idx))
            continue
        configs, _, edge_of = (
            _edge_samples(problem, path, t_i, t_j)
            if t_i.numel()
            else (path.new_zeros((0, path.shape[1])), None,
                  torch.zeros(0, dtype=torch.long))
        )
        pending.append(
            _PendingWindow(
                first, last, t_i, t_j, saving, idx, configs, edge_of, poly
            )
        )
    if not pending:
        return out
    lengths = [p.configs.shape[0] + p.poly_configs.shape[0] for p in pending]
    with phase("shortcut/chord-check"):
        valid_sets = state.validity[robot](
            torch.cat([torch.cat([p.configs, p.poly_configs]) for p in pending])
        ).cpu().split(lengths)
    for p, valid in zip(pending, valid_sets):
        chord_valid = valid[: p.configs.shape[0]]
        polyline_ok = bool(valid[p.configs.shape[0] :].all())
        if not polyline_ok:
            bump(meta, "polyline_static_invalid")
        ok = torch.ones(p.t_i.numel(), dtype=torch.bool)
        if p.t_i.numel():
            bad = torch.zeros(p.t_i.numel(), dtype=torch.long)
            bad.scatter_reduce_(0, p.edge_of, (~chord_valid).long(), reduce="amax")
            ok = bad == 0
            bump(meta, "chords_static_invalid", int((~ok).sum()))
        out.append(
            _WindowChords(
                p.first, p.last, p.t_i[ok], p.t_j[ok], p.saving[ok],
                p.sample_ticks, polyline_ok,
            )
        )
    return out


class _SuffixContext(NamedTuple):
    """Per-robot data prioritized shortcuts need to slide the suffix."""

    sequence: list
    bounds: list[int]
    total: int
    final_config: torch.Tensor
    final_node: Optional[int]
    final_spheres: torch.Tensor
    incumbent_completion: dict[int, int]
    robot_completion: dict[int, int]


def _prioritized_cert_rows(
    state: RefineState,
    robot: int,
    bounds: list[int],
    hold_end: int,
    d: int,
    final_spheres: torch.Tensor,
    window_first: int,
    window_spheres: torch.Tensor,
) -> CertRows:
    """Compressed chord rows prepended to the shifted-suffix rows."""
    suffix = shifted_cert_rows(state, robot, bounds, hold_end, d, final_spheres)
    device = suffix.spheres.device
    window_spheres = window_spheres.to(device)
    s_max = max(int(window_spheres.shape[1]), int(suffix.spheres.shape[1]))

    def padded(rows: torch.Tensor) -> torch.Tensor:
        if rows.shape[1] == s_max:
            return rows
        out = torch.full((rows.shape[0], s_max, 4), 0.0, device=device)
        out[..., 3] = PAD_RADIUS
        out[:, : rows.shape[1]] = rows
        return out

    spheres = torch.cat([padded(window_spheres), padded(suffix.spheres)])
    ops = torch.cat(
        [
            torch.full((window_spheres.shape[0],), -1, dtype=torch.long),
            suffix.manip_op,
        ]
    )
    ticks = torch.arange(window_first, window_first + spheres.shape[0])
    assert int(ticks[-1]) == int(suffix.ticks[-1]), "prioritized rows must be contiguous"
    return CertRows(ticks=ticks, spheres=spheres, manip_op=ops)


def _prioritized_edit(
    state: RefineState,
    robot: int,
    a: int,
    b: int,
    q: torch.Tensor,
    spheres: torch.Tensor,
    saving: float,
    pacing: str,
    ctx: _SuffixContext,
    meta: dict,
) -> Optional[Edit]:
    """Compress [a, b) to ``q`` and slide everything after b earlier."""
    d = (b - a) - int(q.shape[0])
    if d < 1 or b >= ctx.total:
        return None  # no slide, or nothing after the chord: path covers it
    tail = tail_slice(state.problem, robot, ctx.sequence, ctx.bounds, b)
    if coupled_span_count(tail):
        bump(meta, "prioritized_coupled_skips")
        return None
    if not shifted_requires_ok(
        state.problem, robot, ctx.sequence, ctx.bounds, b, d,
        ctx.incumbent_completion, ctx.robot_completion,
    ):
        bump(meta, "requires_skips")
        return None
    park = Hold(
        config=ctx.final_config,
        ticks=d,
        node=ctx.final_node,
        spheres=None if ctx.final_node is not None else ctx.final_spheres,
    )
    # Eager cert rows: edits are cached across iterations, and a lazy partial
    # would pin the whole propose-time geometry alive.
    return Edit(
        robot=robot,
        first=a,
        last=ctx.total,
        replacement=[Free(q_ticks=q, spheres=spheres)] + tail + [park],
        cert=_prioritized_cert_rows(
            state, robot, ctx.bounds, b, d, ctx.final_spheres, a, spheres
        ),
        meta={"chord": (a, b), "variant": "prioritized", "pacing": pacing, "saving": saving},
    )


class Pacing(IntEnum):
    """How a shortcut request is timed over its window of ticks.

    SLOW spreads the motion uniformly over the whole window, so no tick gets longer. FULL moves
    tick_step per tick (the fewest ticks) and holds for the rest. RIDE moves while the other
    robots move (_ride_rows). COLLAPSE keeps one row of a window where the robot stands still.
    Only FULL and COLLAPSE requests can slide the robot's later plan earlier (a prioritized edit).
    """

    SLOW = 0
    FULL = 1
    RIDE = 2
    COLLAPSE = 3

    @property
    def label(self) -> str:
        return self.name.lower()


def _segment_rows(first: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """Row indices of the segments [first, first + sizes), concatenated in order."""
    of, position = ragged.owners(sizes)
    return first[of] + position


def _segment_all(flags: torch.Tensor, sizes: torch.Tensor) -> torch.Tensor:
    """Whether every flag of each consecutive segment of `sizes` rows is set."""
    unset = torch.nn.functional.pad((~flags).long().cumsum(0), (1, 0))  # unset flags before each row
    ends = sizes.cumsum(0)
    return unset[ends] == unset[ends - sizes]


class _Requests(NamedTuple):
    """Paced candidates (each drawn pool entry's SLOW, FULL, and RIDE pacings, or its collapse)
    with their motion rows concatenated, and their sphere rows once validated."""

    entry: torch.Tensor  # [V] long, pool entry
    pacing: torch.Tensor  # [V] long, a Pacing
    lengths: torch.Tensor  # [V] long, motion rows incl. both endpoints
    q: torch.Tensor  # [sum lengths, dof]
    spheres: Optional[list[torch.Tensor]] = None  # [V] motion rows, including any payload

    def subset(self, keep: torch.Tensor) -> "_Requests":
        """The requests at `keep` (a mask or ordered indices), with their rows."""
        lengths = self.lengths[keep]
        rows = _segment_rows(ragged.starts(self.lengths)[keep], lengths)
        index = keep.nonzero().squeeze(1) if keep.dtype == torch.bool else keep
        spheres = None if self.spheres is None else [self.spheres[v] for v in index.tolist()]
        return _Requests(self.entry[keep], self.pacing[keep], lengths, self.q[rows], spheres)


class _RobotPool(NamedTuple):
    """One robot's chords, identity polylines, and stillness collapses."""

    a: torch.Tensor  # [C] long, first tick
    b: torch.Tensor  # [C] long, last tick (exclusive)
    saving: torch.Tensor  # [C] float64 predicted retime-law saving
    kind: torch.Tensor  # [C] long: 0 chord, 1 identity, 2 collapse
    held: list  # [C] Optional[ManipPrimitive]
    window_of: torch.Tensor  # [C] long, index into windows
    windows: list  # the _WindowChords entries (identity sample grids)

    def chord_saving(self, entry: torch.Tensor) -> torch.Tensor:
        """Each entry's predicted saving: its chord's; identity polylines and collapses predict none."""
        return torch.where(self.kind[entry] == 0, self.saving[entry].double(), 0.0)


def _flat_pool(
    per_window: list[_WindowChords],
    held_of_window: list[Optional[ManipPrimitive]],
) -> Optional[_RobotPool]:
    a_parts, b_parts, save_parts, kind_parts, win_parts = [], [], [], [], []
    held: list = []
    for w, (chords, h) in enumerate(zip(per_window, held_of_window)):
        if chords.t_i.numel():
            n = chords.t_i.numel()
            a_parts.append(chords.t_i + chords.first)
            b_parts.append(chords.t_j + chords.first)
            save_parts.append(chords.saving.double())
            kind_parts.append(torch.zeros(n, dtype=torch.long))
            win_parts.append(torch.full((n,), w, dtype=torch.long))
            held.extend([h] * n)
        entry_kind = 2 if chords.sample_ticks.numel() == 0 else 1
        if entry_kind == 1 and not chords.polyline_ok:
            continue
        a_parts.append(torch.tensor([chords.first]))
        b_parts.append(torch.tensor([chords.last]))
        save_parts.append(torch.zeros(1, dtype=torch.float64))
        kind_parts.append(torch.tensor([entry_kind]))
        win_parts.append(torch.tensor([w]))
        held.append(h)
    if not a_parts:
        return None
    return _RobotPool(
        a=torch.cat(a_parts), b=torch.cat(b_parts),
        saving=torch.cat(save_parts), kind=torch.cat(kind_parts),
        held=held, window_of=torch.cat(win_parts), windows=per_window,
    )


# Probability of trying to extend a sampled edit with each further robot;
# k-robot edits arise exactly when overlapping chords exist and the coin
# lands — singles stay common, coalitions stay possible.
EXTEND_P = 0.5


def _sample_members(
    pools: dict[int, Optional[_RobotPool]],
    total_ticks: int,
    cap: int,
    row_cap: int,
    rng: torch.Generator,
    meta: dict,
) -> list[list[tuple[int, int]]]:
    """Sample time-covering candidates and overlapping robot partners."""
    robots = [r for r, pool in pools.items() if pool is not None]
    if not robots:
        return []
    spans = {r: (pools[r].a.numpy(), pools[r].b.numpy()) for r in robots}
    out: list[list[tuple[int, int]]] = []
    rows = 0
    for _ in range(4 * cap):
        if len(out) >= cap or rows >= row_cap:
            break
        t = int(torch.randint(total_ticks, (1,), generator=rng))
        order = torch.randperm(len(robots), generator=rng).tolist()
        lead = None
        for position, oi in enumerate(order):
            a, b = spans[robots[oi]]
            covering = np.flatnonzero((a <= t) & (b > t))
            if covering.size:
                pick = covering[int(torch.randint(covering.size, (1,), generator=rng))]
                lead = (robots[oi], int(pick))
                order = order[position + 1 :]
                break
        if lead is None:
            bump(meta, "sample_misses")
            continue
        a0, b0 = (int(bound[lead[1]]) for bound in spans[lead[0]])
        members = [lead]
        for oi in order:
            if float(torch.rand((), generator=rng)) >= EXTEND_P:
                continue
            a, b = spans[robots[oi]]
            overlap = np.minimum(b, b0) - np.maximum(a, a0)
            shorter = np.minimum(b - a, b0 - a0)
            fits = np.flatnonzero((2 * overlap >= shorter) & (overlap > 0))
            if fits.size:
                pick = fits[int(torch.randint(fits.size, (1,), generator=rng))]
                members.append((robots[oi], int(pick)))
        rows += sum(int(spans[r][1][i] - spans[r][0][i]) for r, i in members)
        out.append(members)
    return out


def _steps(rows: torch.Tensor) -> torch.Tensor:
    """Each step's inf-norm length along rows [..., m, dof] -> [..., m - 1]."""
    return (rows[..., 1:, :] - rows[..., :-1, :]).abs().amax(-1)


def _row_sums(rows: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Each row's sum over its first `counts` entries: on the GPU in one masked reduction, on the
    CPU as summing that slice alone does (the edit refiner's paced rows rely on it bit for bit)."""
    if rows.is_cuda:
        inside = torch.arange(rows.shape[1], device=rows.device) < counts.unsqueeze(1)
        return torch.where(inside, rows, 0.0).sum(1)
    return torch.tensor(
        [float(row[:n].sum()) for row, n in zip(rows, counts.tolist())], dtype=rows.dtype
    )


@functools.lru_cache(maxsize=None)
def _unit_fractions(length: int) -> torch.Tensor:
    """``length`` fractions evenly spaced over [0, 1]; shared, never written."""
    return torch.linspace(0.0, 1.0, length)


def _sample_chords(q_i: torch.Tensor, q_j: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Each chord q_i -> q_j [K, dof] sampled at ``lengths`` evenly spaced configurations, both
    ends exact -> [sum lengths, dof]."""
    of, _ = ragged.owners(lengths)
    alpha = torch.cat([_unit_fractions(n) for n in lengths.tolist()]).unsqueeze(-1)
    rows = q_i[of] + alpha.to(q_i.dtype) * (q_j - q_i)[of]
    rows[ragged.starts(lengths)] = q_i
    rows[lengths.cumsum(0) - 1] = q_j
    return rows


def _polyline_at(
    polylines: torch.Tensor,
    counts: torch.Tensor,
    which: torch.Tensor,
    sizes: torch.Tensor,
    fractions: torch.Tensor,
) -> torch.Tensor:
    """Rows at fractions of polylines' inf-norm arcs, from 0 (a polyline's first row) to 1 (its
    last, which the rows end on exactly). Polylines [K, M, dof] hold `counts` rows each, padded
    by repeating the last; request r reads polyline `which[r]` at its `sizes[r]` consecutive
    `fractions` -> [sum sizes, dof]."""
    of = which[ragged.owners(sizes)[0]]
    cum = torch.cat(
        [polylines.new_zeros(polylines.shape[0], 1), _steps(polylines).cumsum(1)], dim=1
    )[of]
    targets = fractions.to(cum.dtype) * cum[:, -1]
    idx = torch.searchsorted(cum, targets.unsqueeze(1)).squeeze(1)
    idx = torch.minimum(idx.clamp(min=1), counts[of] - 1)
    at = torch.arange(of.numel())
    t0, t1 = cum[at, idx - 1], cum[at, idx]
    alpha = ((targets - t0) / (t1 - t0).clamp_min(1e-9)).unsqueeze(-1)
    out = polylines[of, idx - 1] * (1 - alpha) + polylines[of, idx] * alpha
    out[ragged.starts(sizes)] = polylines[which, 0]
    out[sizes.cumsum(0) - 1] = polylines[which, counts[which] - 1]
    return out


def ride_fractions(
    arc: torch.Tensor, pace: torch.Tensor, free: torch.Tensor, ticks: torch.Tensor,
    tick_step: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """RIDE pacing of motions along `arc` [K] (inf-norm) at `pace` [K] (seconds per unit of arc):
    each tick advances as far as the other robots' seconds there (`free` [K, W], zero past each
    motion's `ticks`) pay for, at most tick_step, and what does not fit goes to the earliest
    ticks with room. -> (rides, [K, W + 1] arc fraction reached at each tick, ticks to arrival).
    A motion does not ride if it has no length, cannot fit in its ticks, or would advance
    tick_step every tick as FULL already does."""
    cols = torch.arange(free.shape[1], device=free.device)
    covered = (free.double() / pace.unsqueeze(1)).clamp(max=tick_step)  # arc the others' time pays for
    short = (arc - _row_sums(covered, ticks)).clamp(min=0.0)
    at = covered.cumsum(1) + (tick_step - covered).cumsum(1).clamp(max=short.unsqueeze(1))
    tolerance = 1e-6 * tick_step  # the rows are float32
    arrive = ((at < (arc - tolerance).unsqueeze(1)) & (cols < ticks.unsqueeze(1))).sum(1) + 1
    full_paced = (  # the others' time never slows it
        (at >= tick_step * (cols + 1) - tolerance) | (cols >= (arrive - 1).unsqueeze(1))
    ).all(1)
    rides = (arc > 1e-9) & (arrive <= ticks) & ~full_paced
    fractions = torch.cat([at.new_zeros(at.shape[0], 1), at / arc.unsqueeze(1)], dim=1)
    return rides, fractions, arrive


def _ride_rows(
    polylines: torch.Tensor,
    counts: torch.Tensor,
    free: torch.Tensor,
    ticks: torch.Tensor,
    tick_step: float,
    cost: CostModel,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pace polylines with the other robots. A tick lasts as long as its slowest robot, so
    motion within the time the others already take there is free: each tick advances as far as
    that time pays for at the polyline's slowest pace (seconds per radian; at most tick_step of
    inf-norm arc), and what does not fit goes to the earliest ticks with room.

    Polylines [K, M, dof] hold `counts` rows each, padded by repeating the last; `free` [K, S]
    holds the others' seconds over each polyline's `ticks` ticks. Returns which polylines ride
    (ride_fractions), their row counts up to arrival, and those rows."""
    steps = _steps(polylines).double()
    arc = _row_sums(steps, counts - 1)
    moving = steps > 0
    seconds = cost.segment_time(polylines[:, :-1], polylines[:, 1:]).double()
    pace = torch.where(moving, seconds / steps, float("-inf")).amax(1)
    rides, fractions, arrive = ride_fractions(arc, pace, free, ticks, tick_step)
    sizes = (arrive + 1)[rides]
    taken = torch.arange(fractions.shape[1]) < sizes.unsqueeze(1)
    rows = _polyline_at(
        polylines, counts, rides.nonzero().squeeze(1), sizes,
        fractions[rides][taken].clamp(max=1.0),
    )
    return rides, sizes, rows


def midpoint_rows(
    q: torch.Tensor, lengths: torch.Tensor, check: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each checked request's rows with the midpoints between them interleaved; unchecked
    requests keep their rows. Returns the rows and each request's row count."""
    split = check & (lengths > 1)
    sizes = torch.where(split, 2 * lengths - 1, lengths)
    of, at = ragged.owners(sizes)
    halved = split[of]
    source = ragged.starts(lengths)[of] + torch.where(halved, at // 2, at)
    rows = q[source]
    mid = halved & (at % 2 == 1)
    rows[mid] = (q[source[mid]] + q[source[mid] + 1]) * 0.5
    return rows, sizes


def static_valid(
    validity, fk, robot: int, rows: torch.Tensor, sizes: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Whether each run of `sizes` rows clears the fixed scene: at every row, and with the run's
    arm spheres swept between its rows (a validity with check_configs and arm_valid checks the
    two apart) -> (valid per run, arm spheres, tool poses)."""
    arm_valid = getattr(validity, "arm_valid", None)
    check_rows = getattr(validity, "check_configs", None)
    if check_rows is None or arm_valid is None:
        check_rows = getattr(validity, "check", None)
    with phase("refine/static-validity"):
        checked = None if check_rows is None else check_rows(rows)
        valid = (validity(rows) if checked is None else checked.valid).to(sizes.device)
        arm, tools = fk(robot, rows) if checked is None else (checked.spheres, checked.tools)
        if arm_valid is not None:
            valid = valid & arm_valid(swept_envelope(arm, sizes.tolist())).to(sizes.device)
    return _segment_all(valid, sizes), arm, tools


def _slow_full(span: torch.Tensor, len_full: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Each entry's SLOW request over its whole span, then its FULL request where that is
    shorter: (entry index, pacing, length) per request."""
    requests = 1 + (len_full != span).long()
    which, position = ragged.owners(requests)
    full = position > 0
    return which, torch.where(full, Pacing.FULL, Pacing.SLOW), torch.where(full, len_full[which], span[which])


def _polylines(
    path: torch.Tensor, pool: _RobotPool, q_i: torch.Tensor, q_j: torch.Tensor,
    ident: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chords q_i -> q_j as two-row polylines, then identity entries' incumbent rows on their
    windows' sample grids, padded by repeating each one's last row -> ([K, M, dof], rows)."""
    grids = [pool.windows[w].sample_ticks for w in pool.window_of[ident].tolist()]
    counts = torch.tensor([2] * q_i.shape[0] + [grid.numel() for grid in grids])
    width = max([2] + [grid.numel() for grid in grids])
    chords = torch.cat([q_i.unsqueeze(1), q_j.unsqueeze(1).expand(-1, width - 1, -1)], dim=1)
    if not grids:
        return chords, counts
    padded = torch.stack([torch.cat([grid, grid[-1:].expand(width - grid.numel())]) for grid in grids])
    return torch.cat([chords, path[pool.a[ident].unsqueeze(1) + padded]]), counts


def _paced_requests(
    path: torch.Tensor,
    pool: _RobotPool,
    drawn: list[int],
    free: Optional[torch.Tensor],
    tick_step: float,
    cost: CostModel,
    meta: dict,
) -> Optional[_Requests]:
    """Pace the drawn pool entries, chords first and then identity polylines and collapses as
    drawn. Three closed-form pacings: SLOW spreads the motion uniformly over the whole span
    (never lengthens any tick), FULL advances tick_step per tick (fewest ticks, feeds the
    prioritized slide), and RIDE moves with the other robots (_ride_rows: within their time
    where they move). A collapse is one incumbent row; the slide banks it."""
    entries = torch.tensor(drawn, dtype=torch.long)
    kind = pool.kind[entries]
    chord, others = entries[kind == 0], entries[kind != 0]
    ident, collapse = others[pool.kind[others] == 1], others[pool.kind[others] == 2]
    parts = []  # (entry, pacing, lengths, rows)

    q_i, q_j = path[pool.a[chord]], path[pool.b[chord]]
    span = (pool.b[chord] - pool.a[chord]).long()
    d_inf = (q_j - q_i).abs().amax(-1)
    len_full = ((d_inf / tick_step).ceil().long().clamp(min=1) + 1).clamp(max=span)
    slow_ok = d_inf / (span - 1).clamp(min=1) <= tick_step + 1e-9
    if not bool(slow_ok.all()):
        bump(meta, "chord_overflow", int((~slow_ok).sum()))
        chord, q_i, q_j, span, len_full = (
            x[slow_ok] for x in (chord, q_i, q_j, span, len_full)
        )
    if bool((len_full == span).any()):
        bump(meta, "pacing_deduped", int((len_full == span).sum()))
    if chord.numel():
        which, pacing, lengths = _slow_full(span, len_full)
        parts.append(
            (chord[which], pacing, lengths, _sample_chords(q_i[which], q_j[which], lengths))
        )

    polylines, counts = _polylines(path, pool, q_i, q_j, ident)
    if ident.numel():
        ident_span = (pool.b[ident] - pool.a[ident]).long()
        arc = _row_sums(_steps(polylines[chord.numel():]), counts[chord.numel():] - 1)
        ident_full = torch.minimum(ident_span, (arc.double() / tick_step).ceil().long() + 1)
        which, pacing, lengths = _slow_full(ident_span, ident_full)
        fractions = torch.cat([_unit_fractions(n) for n in lengths.tolist()])
        parts.append((ident[which], pacing, lengths, _polyline_at(
            polylines, counts, chord.numel() + which, lengths, fractions,
        )))

    if free is not None and polylines.shape[0]:
        riders = torch.cat([chord, ident])
        first, ticks = pool.a[riders], pool.b[riders] - pool.a[riders] - 1
        cols = torch.arange(int(ticks.max()))
        others_time = torch.where(
            cols < ticks.unsqueeze(1),
            free[(first.unsqueeze(1) + cols).clamp(max=free.numel() - 1)],
            0.0,
        )
        rides, lengths, rows = _ride_rows(polylines, counts, others_time, ticks, tick_step, cost)
        parts.append((riders[rides], torch.full_like(lengths, Pacing.RIDE), lengths, rows))

    if collapse.numel():
        parts.append((collapse, torch.full_like(collapse, Pacing.COLLAPSE),
                      torch.ones_like(collapse), path[pool.a[collapse]]))
    if not parts:
        return None
    entry, pacing, lengths, rows = (torch.cat(column) for column in zip(*parts))
    slot = torch.empty(pool.kind.numel(), dtype=torch.long)
    slot[torch.cat([entries[kind == 0], others])] = torch.arange(entries.numel())
    return _Requests(entry, pacing, lengths, rows).subset(
        torch.argsort(slot[entry] * len(Pacing) + pacing)
    )


def _requests_for_draw(
    state: RefineState,
    robot: int,
    pool: _RobotPool,
    drawn: list[int],
    meta: dict,
) -> tuple[Optional[_Requests], dict[int, int]]:
    """Pace the drawn pool entries (_paced_requests) and validate every motion request over a
    swept midpoint envelope in one batch: chords leave the roadmap, so point checks alone miss
    collisions between rows. Collapse requests reuse incumbent rows. Returns the valid
    requests, saving-ordered, and the slow request for each sampled pool entry."""
    problem = state.problem
    requests = _paced_requests(
        state.plan.paths[robot], pool, drawn,
        None if state.times is None else free_time(state.times, robot),
        problem.config.roadmap.tick_step, problem.agents[robot].cost, meta,
    )
    if requests is None or state.fk is None:
        return None, {}

    check = requests.pacing != Pacing.COLLAPSE
    probes, sizes = midpoint_rows(requests.q, requests.lengths, check)
    valid, arm, tools = static_valid(state.validity[robot], state.fk, robot, probes, sizes)
    good = ~check | valid

    starts, counts, checks = ragged.starts(sizes).tolist(), sizes.tolist(), check.tolist()
    payloads: dict[int, torch.Tensor] = {}
    held_groups: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for index, entry in enumerate(requests.entry.tolist()):
        prim = pool.held[entry]
        if prim is None or not good[index]:
            continue
        rows = tools[starts[index] : starts[index] + counts[index]]
        payload = held_spheres_at(rows, prim.grasp_pose, prim.held_spheres)
        payloads[index] = payload[::2] if checks[index] else payload
        if checks[index]:
            held_groups.setdefault(prim.op, []).append((index, swept_envelope(payload)))

    clear = getattr(state.validity[robot], "held", None)
    if held_groups and clear is None:
        raise TypeError("held shortcut requires fixed-scene validity")
    with phase("shortcut/held-validity"):
        for op, entries in held_groups.items():
            parts = [part for _, part in entries]
            verdicts = clear(op, torch.cat(parts)).cpu().split(
                [part.shape[0] for part in parts]
            )
            for (index, _), verdict in zip(entries, verdicts):
                good[index] &= bool(verdict.all())

    dropped = int((~good).sum())
    if dropped:
        bump(meta, "paced_static_invalid", dropped)
        if not bool(good.any()):
            return None, {}
    request_spheres = []
    for index in good.nonzero().squeeze(1).tolist():
        rows = arm[starts[index] : starts[index] + counts[index] : 2 if checks[index] else 1]
        payload = payloads.get(index)
        request_spheres.append(rows if payload is None else torch.cat([rows, payload], dim=1))

    requests = requests.subset(good)._replace(spheres=request_spheres)
    order = torch.argsort(pool.chord_saving(requests.entry), descending=True, stable=True)
    ranks = torch.empty_like(order)
    ranks[order] = torch.arange(order.numel())
    return requests.subset(order), {
        entry: rank
        for entry, pacing, rank in zip(
            requests.entry.tolist(), requests.pacing.tolist(), ranks.tolist()
        )
        if pacing in (Pacing.SLOW, Pacing.COLLAPSE)
    }


def own_replacement(edit: Edit) -> None:
    """Detach accepted off-roadmap rows from their proposal batch."""
    segments = (
        edit.replacement[:1]
        if edit.meta.get("variant") == "prioritized"
        else edit.replacement
    )
    for segment in segments:
        if isinstance(segment, Free):
            segment.q_ticks = segment.q_ticks.clone()
            if segment.spheres is not None:
                segment.spheres = segment.spheres.clone()
        elif isinstance(segment, Hold) and segment.node is None:
            segment.config = segment.config.clone()
            if segment.spheres is not None:
                segment.spheres = segment.spheres.clone()


def _held_to_span(
    rows: list[torch.Tensor], lengths: list[int], spans: list[int]
) -> list[torch.Tensor]:
    """Each request's sphere rows with its last row held to the end of its span, gathered in
    one pass per sphere width -> [span, S, 4] each."""
    by_width: dict[int, list[int]] = {}
    for v, part in enumerate(rows):
        by_width.setdefault(int(part.shape[1]), []).append(v)
    out: list[torch.Tensor] = [None] * len(rows)
    for group in by_width.values():
        sizes = torch.tensor([lengths[v] for v in group])
        held = torch.tensor([spans[v] for v in group])
        of, position = ragged.owners(held)
        at = torch.minimum(position, sizes[of] - 1)
        flat = torch.cat([rows[v] for v in group])
        pieces = flat[(ragged.starts(sizes)[of] + at).to(flat.device)].split(held.tolist())
        for v, piece in zip(group, pieces):
            out[v] = piece
    return out


def _build_edits(
    state: RefineState,
    robot: int,
    pool: _RobotPool,
    requests: _Requests,
    ctx: _SuffixContext,
    meta: dict,
) -> tuple[list[Edit], list[Optional[int]]]:
    """Build path and suffix-shifting edits from validated requests."""
    problem = state.problem
    config = problem.config.refine
    cost = problem.agents[robot].cost
    path = state.plan.paths[robot]
    total_ticks = path.shape[0]
    count = requests.entry.numel()
    a, b = pool.a[requests.entry], pool.b[requests.entry]
    spans = (b - a).long()
    lengths, q, starts = requests.lengths, requests.q, ragged.starts(requests.lengths)

    # Pricing rows: the incoming seam, the motion segments, zeros for the
    # park, and the outgoing seam priced exactly (zero for chords, which
    # end at the incumbent config; the continuity tolerance for identity polylines
    # ending one tick shy of a manipulation entry). One cost call per term prices
    # every segment and both seams: the sphere-metric distance callback runs FK
    # and a device sync per call.
    n_seg = q.shape[0] - 1
    q_from = torch.cat([q[:-1], path[a - 1], q[starts + lengths - 1]])
    q_to = torch.cat([q[1:], q[starts], path[b.clamp(max=total_ticks - 1)]])
    has_out = b < total_ticks
    rlen = spans + has_out.long()
    rr_of, rpos = ragged.owners(rlen)
    pair = torch.full_like(rpos, -1)  # each priced row's (q_from, q_to) pair; parks stay -1
    pair[rpos == 0] = n_seg + rr_of[rpos == 0]
    motion = (rpos >= 1) & (rpos <= lengths[rr_of] - 1)
    pair[motion] = (starts[rr_of] + rpos - 1)[motion]
    out_row = (rpos == spans[rr_of]) & has_out[rr_of]
    pair[out_row] = n_seg + count + rr_of[out_row]
    priced, pair = pair >= 0, pair.clamp(min=0)
    times_flat = torch.where(priced, cost.segment_time(q_from, q_to)[pair], 0.0)
    dist_flat = (
        torch.where(priced, cost.segment_distance(q_from, q_to)[pair], 0.0)
        if problem.config.cost.weights[2] else None
    )

    out: list[Edit] = []
    path_positions: list[int] = []
    prioritized_left = config.prioritized_per_robot
    firsts, lasts, offsets = a.tolist(), b.tolist(), starts.tolist()
    pacings = [Pacing(p) for p in requests.pacing.tolist()]
    motion_rows, span_rows = lengths.tolist(), spans.tolist()
    cost_offsets, cost_rows = ragged.starts(rlen).tolist(), rlen.tolist()
    savings = pool.chord_saving(requests.entry).tolist()
    cert_spheres = _held_to_span(requests.spheres, motion_rows, span_rows)
    for v in range(count):
        a_, b_, length, span = firsts[v], lasts[v], motion_rows[v], span_rows[v]
        q_v = q[offsets[v] : offsets[v] + length]
        rows = requests.spheres[v]
        priced = slice(cost_offsets[v], cost_offsets[v] + cost_rows[v])
        replacement: list = [Free(q_ticks=q_v, spheres=rows)]
        if length < span:
            replacement.append(
                Hold(config=q_v[-1], ticks=span - length, node=None,
                     spheres=rows[-1])
            )
        path_positions.append(len(out))
        edit = Edit(
            robot=robot,
            first=a_,
            last=b_,
            replacement=replacement,
            cert=CertRows(ticks=torch.arange(a_, a_ + span), spheres=cert_spheres[v]),
            meta={"chord": (a_, b_), "variant": "path", "pacing": pacings[v].label,
                  "saving": savings[v]},
            replacement_cost_rows=ReplacementCostRows(
                times_flat[priced], None if dist_flat is None else dist_flat[priced],
            ),
        )
        out.append(edit)
        if length < span and pacings[v] in (Pacing.FULL, Pacing.COLLAPSE):
            if prioritized_left > 0:
                prioritized = _prioritized_edit(
                    state, robot, a_, b_, q_v, rows, savings[v], pacings[v].label, ctx, meta,
                )
                if prioritized is not None:
                    prioritized_left -= 1
                    out.append(prioritized)
            else:
                bump(meta, "prioritized_capped")
    return out, path_positions


def propose(
    problem: Problem,
    state: RefineState,
    rng: torch.Generator,
    meta: dict,
    pools: Optional[dict] = None,
) -> list[Edit]:
    """Sample cached robot pools and return edits with candidate membership."""
    config = problem.config.refine
    if state.fk is None or state.validity is None:
        return []
    local_pools = pools if pools is not None else {}
    flat: dict[int, Optional[_RobotPool]] = {}
    for robot in range(problem.num_agents):
        entry = local_pools.get(robot)
        if entry is None:
            sequence = state.sequences[robot]
            excluded = coupled_span_count(sequence)
            if excluded:
                # travel_windows split at ManipSegs: coupled spans are
                # structurally outside every window — counted, not silent.
                bump(meta, "coupled_span_skips", excluded)
            # Tick 0 keeps the solver's seeded start Hold: replanning
            # require sequences[robot][0] to stay a node-Hold.
            windows = [
                (max(first, 1), last)
                for first, last in travel_windows(problem, robot, sequence)
                if last - max(first, 1) >= 2
            ]
            per_window = enumerate_chords(problem, state, robot, windows, meta)
            held_of_window = [
                held_prim(problem, robot, sequence, chords.first)
                for chords in per_window
            ]
            entry = (per_window, held_of_window,
                     _flat_pool(per_window, held_of_window))
            local_pools[robot] = entry
        flat[robot] = entry[2]

    cap = config.proposals_per_batch
    total_ticks = int(state.plan.paths[0].shape[0])
    member_lists = _sample_members(
        flat, total_ticks, cap, 64 * cap, rng, meta
    )
    drawn: dict[int, list[int]] = {}
    for members in member_lists:
        for robot, i in members:
            drawn.setdefault(robot, [])
            if i not in drawn[robot]:
                drawn[robot].append(i)

    incumbent_completion: Optional[dict[int, int]] = None
    edits: list[Edit] = []
    slow_edit_of: dict[tuple[int, int], int] = {}
    for robot, ids in drawn.items():
        requests, slow_request_of = _requests_for_draw(
            state, robot, flat[robot], ids, meta
        )
        if requests is None:
            continue
        if incumbent_completion is None:
            incumbent_completion = op_completion_ticks(problem, state.plan)
        sequence = state.sequences[robot]
        bounds = sequence_boundaries(problem, robot, sequence)
        final_config, final_node, final_spheres = final_occupancy(
            problem, state, robot
        )
        ctx = _SuffixContext(
            sequence=sequence,
            bounds=bounds,
            total=bounds[-1],
            final_config=final_config,
            final_node=final_node,
            final_spheres=final_spheres,
            incumbent_completion=incumbent_completion,
            robot_completion=op_completion_ticks_of_sequence(
                problem, robot, sequence
            ),
        )
        base = len(edits)
        robot_edits, path_edit_of_request = _build_edits(
            state, robot, flat[robot], requests, ctx, meta
        )
        edits.extend(robot_edits)
        for i, pos in slow_request_of.items():
            slow_edit_of[(robot, i)] = base + path_edit_of_request[pos]

    candidates = [[k] for k in range(len(edits))]
    for members in member_lists:
        if len(members) < 2:
            continue  # the singleton is already implicit
        try:
            group = [slow_edit_of[m] for m in members]
        except KeyError:
            bump(meta, "member_missing")
            continue
        candidates.append(group)
        bump(meta, "multi_robot_sampled")
    meta["candidates"] = candidates
    return edits
