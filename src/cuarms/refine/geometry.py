# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Collision geometry of the current plan: every robot's spheres per tick, and batched edit checks."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import time

import numpy as np
import torch

from cuarms.overlap import (
    GRID_YZ_MAX,
    gate_pairs,
    overlap_any,
    overlap_pairs,
    overlap_per_tick,
    overlap_swept,
)
from cuarms.problem import Problem, ManipPrimitive
from cuarms.profiling import phase
from cuarms.refine.moves.base import materialize_cert_rows
from cuarms.retime import TickPlan
from cuarms.segments import (
    Free,
    Hold,
    ManipSeg,
    Segment,
    sequence_boundaries,
)
from cuarms.spheres import (
    all_sphere_rows,
    cluster_bounds,
    pad_rows,
    pad_sphere_sets,
    pad_to_width,
    pool_edge_rows,
    pool_layout,
    pool_node_row,
    pool_rows,
    row_bounds,
)

# The paired axis rides CUDA grid z: chunk row-paired launches at the
# hardware cap (results are chunk-invariant; overlap.py module docstring).
PAIRED_CHUNK = GRID_YZ_MAX
# Pairs per narrow-phase launch between deadline polls (perf/responsiveness
# only, never verdicts).
PAIR_CHUNK = 4_194_304


def modes_after_manips(problem: Problem, agent: int) -> list[Optional[int]]:
    """Return the mode after each of the agent's manipulations."""
    counts = [len(spec.stages) for spec in problem.agents]

    def mode_at_stage(stage: int) -> Optional[int]:
        probe = tuple(
            min(stage if a == agent else 0, counts[a]) for a in range(len(counts))
        )
        mode = problem.modes.mode_of_or_none(probe)
        if mode is None:
            for stages, mapped in problem.modes.mode_of_stages.items():
                if stages[agent] == stage:
                    return mapped
        return mode

    out = [mode_at_stage(0)]
    for stage_idx, stage in enumerate(problem.agents[agent].stages):
        if stage.manips:
            out.append(mode_at_stage(min(stage_idx + 1, counts[agent])))
    return out


def held_after_manips(problem: Problem, agent: int) -> list[Optional[int]]:
    """Return the carried op after each manipulation."""
    return [
        None if mode is None else problem.modes.held_op(agent, mode)
        for mode in modes_after_manips(problem, agent)
    ]


def held_at(held_of: list[Optional[int]], manips_done: int) -> Optional[int]:
    """Return the carried op, clamping trailing indices."""
    return held_of[min(manips_done, len(held_of) - 1)]


@dataclass
class TimedSet:
    """A sphere set active on the half-open tick interval ``[first, last)``."""

    spheres: torch.Tensor  # [S, 4] device
    first: int  # tick range [first, last) the set exists
    last: int
    robot: Optional[int] = None
    produced_by: Optional[int] = None
    removed_by: Optional[int] = None
    exempt_ops: frozenset = frozenset()
    # Manip sets carry the primitive's participants: a coupled volume is
    # co-owned, so certify_edits exempts EVERY participant's edits from it.
    participants: frozenset = frozenset()


class PlanGeometry:
    """Time-indexed travel spheres and manipulation/member obstacles cache."""

    def __init__(
        self, per_tick: torch.Tensor, timed: list[TimedSet], sphere_widths: list[int]
    ) -> None:
        self.per_tick = per_tick
        self.timed = timed
        self.sphere_widths = tuple(sphere_widths)
        self._others: dict[int, torch.Tensor] = {}

    @property
    def ticks(self) -> int:
        return int(self.per_tick.shape[0])

    def others(self, robot: int) -> torch.Tensor:
        """Return all other robots' travel spheres, cached by robot."""
        cached = self._others.get(robot)
        if cached is None:
            n = self.per_tick.shape[1]
            keep = [i for i in range(n) if i != robot]
            cached = self._others[robot] = self.per_tick[:, keep].reshape(
                self.ticks, -1, 4
            )
        return cached


def _segment_travel_spheres(
    problem: Problem, agent: int, segment: Segment, held: Optional[int]
) -> Optional[torch.Tensor]:
    """Return travel spheres for a segment."""
    spec = problem.agents[agent]
    if isinstance(segment, ManipSeg):
        return None
    if isinstance(segment, Free):
        assert segment.spheres is not None, "Free segments carry proposal spheres"
        return segment.spheres
    if isinstance(segment, Hold):
        if segment.node is not None:
            row = (
                pool_node_row(spec.spheres, None, segment.node)
                if held is None
                else pool_rows(
                    spec.spheres,
                    held,
                    pool_layout(spec.spheres).node_row(segment.node),
                )
            )
        else:
            assert segment.spheres is not None, "off-roadmap Holds carry spheres"
            row = segment.spheres
        return row.unsqueeze(0).expand(segment.ticks, -1, -1)
    if held is None:
        return pool_edge_rows(spec.spheres, None, segment.edge)
    return pool_rows(
        spec.spheres,
        held,
        pool_layout(spec.spheres).edge_rows(segment.edge),
    )


def _robot_plan_geometry(
    problem: Problem,
    agent: int,
    sequence: list[Segment],
    device: torch.device,
) -> tuple[torch.Tensor, list[TimedSet]]:
    """Build one robot's travel rows and manipulation obstacles."""
    timed: list[TimedSet] = []
    held_of = held_after_manips(problem, agent)
    bounds = sequence_boundaries(problem, agent, sequence)
    manips_done = 0
    chunks: list[torch.Tensor] = []
    for segment, at, seg_last in zip(sequence, bounds, bounds[1:]):
        if isinstance(segment, ManipSeg):
            prim = segment.prim
            assert prim.swept is not None, "preflight sets prim.swept"
            if agent == prim.agent:
                ts = TimedSet(prim.swept.to(device), at, seg_last, robot=agent,
                              participants=frozenset(prim.participants))
                timed.append(ts)
            chunks.append(pad_rows(seg_last - at, 1, device))
            manips_done += 1
        else:
            spheres = _segment_travel_spheres(
                problem, agent, segment, held_at(held_of, manips_done)
            )
            chunks.append(spheres.to(device))
    return pad_to_width(chunks), timed


def pack_robot_geometry(per_robot: list[torch.Tensor]) -> torch.Tensor:
    """Pack logical per-robot rows into one uniformly padded tensor."""
    total = {p.shape[0] for p in per_robot}
    assert len(total) == 1, f"robots must share the tick axis, got {total}"
    ticks = per_robot[0].shape[0]
    device = per_robot[0].device
    s_max = max(p.shape[1] for p in per_robot)
    stacked = pad_rows(ticks, len(per_robot) * s_max, device).reshape(
        ticks, len(per_robot), s_max, 4
    )
    for agent, spheres in enumerate(per_robot):
        stacked[:, agent, : spheres.shape[1]] = spheres
    return stacked


def build_plan_geometry(
    problem: Problem, sequences: list[list[Segment]], plan: TickPlan
) -> PlanGeometry:
    """Build geometry for one incumbent plan."""
    device = problem.agents[0].spheres.device
    built = [
        _robot_plan_geometry(problem, agent, sequence, device)
        for agent, sequence in enumerate(sequences)
    ]
    per_robot = [spheres for spheres, _ in built]
    timed = [ts for _, robot_timed in built for ts in robot_timed]
    timed.extend(member_timed_sets(problem, plan, device))
    return PlanGeometry(
        pack_robot_geometry(per_robot), timed,
        [int(spheres.shape[1]) for spheres in per_robot],
    )


def replace_robot_geometry(
    problem: Problem,
    previous: PlanGeometry,
    robot: int,
    sequence: list[Segment],
    plan: TickPlan,
) -> PlanGeometry:
    """Rebuild one changed robot and repack an independent geometry cache."""
    device = previous.per_tick.device
    assert not any(
        isinstance(segment, ManipSeg) and len(segment.prim.participants) > 1
        for segment in sequence
    ), (
        "pair participants take the full geometry rebuild (co-owned spans)")
    changed, changed_timed = _robot_plan_geometry(problem, robot, sequence, device)
    assert changed.shape[0] == previous.ticks
    widths = list(previous.sphere_widths)
    widths[robot] = int(changed.shape[1])
    s_max = max(widths)
    old_s_max = previous.per_tick.shape[2]
    if s_max == old_s_max:
        stacked = previous.per_tick.clone()
        if changed.shape[1] < old_s_max:
            stacked[:, robot, changed.shape[1] :] = pad_rows(
                previous.ticks, old_s_max - changed.shape[1], device
            )
    else:
        stacked = pad_rows(previous.ticks, len(widths) * s_max, device).reshape(
            previous.ticks, len(widths), s_max, 4
        )
        copied = min(old_s_max, s_max)
        stacked[:, :robot, :copied] = previous.per_tick[:, :robot, :copied]
        stacked[:, robot + 1 :, :copied] = previous.per_tick[:, robot + 1 :, :copied]
    stacked[:, robot, : changed.shape[1]] = changed

    peers = {agent: [] for agent in range(len(widths))}
    for ts in previous.timed:
        if ts.robot is not None and ts.robot != robot:
            peers[ts.robot].append(replace(ts))
    timed = [
        ts
        for agent in range(len(widths))
        for ts in (changed_timed if agent == robot else peers[agent])
    ]
    timed.extend(member_timed_sets(problem, plan, device))
    return PlanGeometry(stacked, timed, widths)


@dataclass
class FrozenPath:
    """Unique sphere rows and their per-tick indices for one robot."""

    row_of: np.ndarray  # [T] -> the row occupying tick t
    rows: torch.Tensor  # [U, S, 4] device, unique rows in first-visit order
    bounds: torch.Tensor  # [U, 4] device bounding spheres
    clusters: torch.Tensor  # [U, K, 4] device cluster bounds (the gate's mid phase)


def frozen_path(problem: Problem, robot: int, sequence: list[Segment]) -> FrozenPath:
    """Convert one committed sequence into unique sphere rows."""
    spec = problem.agents[robot]
    layout = pool_layout(spec.spheres)
    held_of = held_after_manips(problem, robot)
    bounds = sequence_boundaries(problem, robot, sequence)
    row_of = np.empty(bounds[-1], dtype=np.int64)
    entries: list = []  # first-visit order: (held, pool row) tuple | sphere tensor
    dedupe: dict[tuple[Optional[int], int], int] = {}
    manips_done = 0

    def pool_row(held: Optional[int], row: int) -> int:
        u = dedupe.get((held, row))
        if u is None:
            u = dedupe[(held, row)] = len(entries)
            entries.append((held, row))
        return u

    def extra(spheres: torch.Tensor) -> int:
        entries.append(spheres)
        return len(entries) - 1

    for segment, at, last in zip(sequence, bounds, bounds[1:]):
        held = held_at(held_of, manips_done)
        if isinstance(segment, ManipSeg):
            assert segment.prim.swept is not None, "preflight sets prim.swept"
            row_of[at:last] = extra(segment.prim.swept)
            manips_done += 1
        elif isinstance(segment, Free):
            assert segment.spheres is not None, "Free segments carry spheres"
            row_of[at:last] = [extra(s) for s in segment.spheres]
        elif isinstance(segment, Hold):
            if segment.node is None:
                assert segment.spheres is not None, "off-roadmap Holds carry spheres"
                row_of[at:last] = extra(segment.spheres)
            else:
                row_of[at:last] = pool_row(held, layout.node_row(segment.node))
        else:  # Edge: samples are source-exclusive, one row per tick
            row_of[at:last] = [pool_row(held, layout.edge_row(segment.edge, t))
                               for t in range(layout.ticks_per_edge)]

    assert entries, "an incumbent occupies at least one tick"
    device = spec.spheres.device
    gathered = {}
    for held in {e[0] for e in entries if isinstance(e, tuple)}:
        us = [u for u, e in enumerate(entries) if isinstance(e, tuple) and e[0] == held]
        rows = torch.tensor([entries[u][1] for u in us], device=device)
        gathered[held] = (torch.tensor(us, device=device), pool_rows(spec.spheres, held, rows))
    width = max([g.shape[1] for _, g in gathered.values()]
                + [e.shape[0] for e in entries if not isinstance(e, tuple)])
    stacked = pad_rows(len(entries), width, device)
    for us, g in gathered.values():
        stacked[us, : g.shape[1]] = g
    for u, entry in enumerate(entries):
        if not isinstance(entry, tuple):
            stacked[u, : entry.shape[0]] = entry.to(device)
    return FrozenPath(row_of, stacked, row_bounds(stacked), cluster_bounds(stacked))


def pair_tables(
    problem: Problem,
    robot: int,
    sequences: list[list[Segment]],
    cache,  # sit.PairTableCache
    deadline: Optional[float] = None,
) -> bool:
    """Populate the cached sparse collision pairs used by SIPP."""
    spec = problem.agents[robot]
    rows_pool = pool_layout(spec.spheres).rows_total
    device, margin = spec.spheres.device, problem.config.table.margin
    overdue = lambda: deadline is not None and time.monotonic() >= deadline  # noqa: E731
    if overdue():
        return False

    held_of = held_after_manips(problem, robot)
    legs = list(dict.fromkeys(held_of))
    prims = [p for stage in spec.stages for p in stage.manips]
    if robot not in cache.own:
        assert all(p.swept is not None for p in prims), "preflight sets prim.swept"
        rows = pad_to_width([piece for op in legs
                             for piece in all_sphere_rows(spec.spheres, op)])
        # Keep swept rows separate; their width can be much larger than pool rows.
        swept = pad_sphere_sets([p.swept for p in prims]) if prims else None
        own_blocks = [rows] + ([swept] if swept is not None else [])
        cache.own[robot] = (rows, swept,
                            torch.cat([row_bounds(b) for b in own_blocks]),
                            torch.cat([cluster_bounds(b) for b in own_blocks]))
    own_rows, swept, own_bounds, own_clusters = cache.own[robot]
    blocks = [(own_rows, 0)] + ([] if swept is None else [(swept, len(legs) * rows_pool)])

    with phase("refine/sit"):
        for j in range(problem.num_agents):
            if j != robot and j not in cache.frozen:
                cache.frozen[j] = frozen_path(problem, j, sequences[j])
        missing = [
            j for j in range(problem.num_agents) if j != robot and (robot, j) not in cache.pairs
        ]
        if missing:
            frozen_rows = pad_to_width([cache.frozen[j].rows for j in missing])
            frozen_bounds = torch.cat([cache.frozen[j].bounds for j in missing])
            frozen_clusters = torch.cat([cache.frozen[j].clusters for j in missing])
            u = frozen_rows.shape[0]
            keys = gate_pairs(
                own_bounds, frozen_bounds, own_clusters, frozen_clusters, margin)
            hit_parts = []
            for block, base in blocks:  # keys r * u + u_col; blocks tile the r axis
                seg = keys[(keys >= base * u) & (keys < (base + block.shape[0]) * u)]
                verdict = torch.empty(seg.shape[0], dtype=torch.bool, device=device)
                for c0 in range(0, seg.shape[0], PAIR_CHUNK):
                    if overdue():
                        return False
                    sub = seg[c0 : c0 + PAIR_CHUNK]
                    verdict[c0 : c0 + PAIR_CHUNK] = overlap_pairs(
                        block, frozen_rows, sub // u - base, sub % u, margin)
                hit_parts.append(seg[verdict])
            hits = torch.cat(hit_parts).sort().values  # (r, u) lex — nonzero order
            cols, at = hits % u, 0
            for j in missing:
                u_j = cache.frozen[j].rows.shape[0]
                part = hits[(cols >= at) & (cols < at + u_j)]
                cache.pairs[(robot, j)] = (part // u) * u_j + (part % u) - at
                at += u_j
        if bool(problem.members) and robot not in cache.member_pairs:
            if overdue():
                return False
            sets = pad_sphere_sets([m.spheres.to(device) for m in problem.members]).unsqueeze(1)
            pre = problem.config.preflight.member_margin
            member_hits = torch.cat(
                [overlap_any(block.unsqueeze(1), sets, pre) for block, _ in blocks]).nonzero()
            cache.member_pairs[robot] = (
                member_hits[:, 0] * len(problem.members) + member_hits[:, 1])
    return not overdue()


def op_completion_ticks(problem: Problem, plan: TickPlan) -> dict[int, int]:
    """Map executed manipulation ops to completion ticks (a multi-participant
    op completes when its LAST participant's segment ends, dwell included)."""
    out: dict[int, int] = {}
    for agent, spec in enumerate(problem.agents):
        for stage_idx, stage in enumerate(spec.stages):
            if stage.op is None:
                continue
            tick = plan.stage_completion_ticks.get((agent, stage_idx))
            if tick is not None:
                out[stage.op] = max(out.get(stage.op, -1), tick)
    return out


def member_window(
    member, op_completion: dict[int, int], total: int
):
    """Return the resting interval for one member."""
    first = 0
    if member.produced_by is not None:
        produced = op_completion.get(member.produced_by)
        if produced is None:
            return None
        first = produced + 1
    last = total
    if member.removed_by is not None:
        removed = op_completion.get(member.removed_by)
        if removed is not None:
            last = removed + 1
    return (first, last) if first < last else None


def member_gating(
    problem: Problem, op_completion: dict[int, int], total: int
) -> list[tuple]:
    """Return member windows, delimiters, and contact exemptions."""
    ignored_by: dict[int, set[int]] = {}  # member index -> ops ignoring it
    for spec in problem.agents:
        for stage in spec.stages:
            for prim in stage.manips:
                for index in prim.ignore_members:
                    ignored_by.setdefault(index, set()).add(prim.op)
    out = []
    for index, member in enumerate(problem.members):
        removed = (
            member.removed_by if op_completion.get(member.removed_by) is not None else None
        )
        exempt = frozenset(
            op for op in (member.produced_by, member.removed_by) if op is not None
        ) | frozenset(ignored_by.get(index, ()))
        out.append((member_window(member, op_completion, total),
                    (member.produced_by, removed), exempt))
    return out


def member_timed_sets(
    problem: Problem, plan: TickPlan, device: torch.device
) -> list[TimedSet]:
    """Build timed obstacles for members that exist in the plan."""
    if not problem.members:
        return []
    total = int(plan.paths[0].shape[0]) if plan.paths else 0
    completion = op_completion_ticks(problem, plan)
    gating = member_gating(problem, completion, total)
    out = []
    for member, (window, (produced_by, removed_by), exempt) in zip(problem.members, gating):
        if window is None:
            continue  # producer never executed / empty interval
        out.append(
            TimedSet(
                member.spheres.to(device), window[0], window[1],
                produced_by=produced_by, removed_by=removed_by,
                exempt_ops=exempt,
            )
        )
    return out


def certify_edits(
    geometry: PlanGeometry,
    robot: int,
    spheres: torch.Tensor,
    edit_of: torch.Tensor,
    tick_of: torch.Tensor,
    count: int,
    margin: float,
    member_margin: float,
    manip_op: Optional[torch.Tensor] = None,
    completion_shifts: Optional[list[dict]] = None,
    frozen_rows: Optional[torch.Tensor] = None,
    row_robot: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Return collision-free flags for a batch of edits. ``frozen_rows``
    overrides the incumbent peer rows — acceptance passes the hypothesis
    plan's rows so candidates are checked against the world as it would be.
    ``row_robot`` ([sum_T] cpu long) allows one call to mix edits of
    DIFFERENT robots: it replaces ``robot`` in the timed-set exemptions
    (frozen_rows must then be provided — there is no single owner to
    exclude from the incumbent gather)."""
    device = spheres.device
    bad = torch.zeros(count, dtype=torch.int64, device=device)
    if spheres.shape[0] == 0:
        return bad == 0
    assert row_robot is None or frozen_rows is not None, (
        "mixed-robot batches must bring their own opponent rows"
    )

    def paired(a: torch.Tensor, b: torch.Tensor, pair_margin: float) -> torch.Tensor:
        """Run the row-paired overlap kernel in bounded chunks."""
        out = torch.empty(a.shape[0], dtype=torch.bool, device=a.device)
        for start in range(0, a.shape[0], PAIRED_CHUNK):
            out[start : start + PAIRED_CHUNK] = overlap_per_tick(
                a[start : start + PAIRED_CHUNK].unsqueeze(0),
                b[start : start + PAIRED_CHUNK].unsqueeze(0),
                pair_margin,
            ).reshape(-1)
        return out

    # Other robots' travel spheres, opposed at t-1/t/t+1: the one-tick
    # slack rejects swap/rotation transitions (my new row on a volume a
    # peer occupies one tick away) — per-tick pairs cannot see them, the
    # search's swept pair tables never admit them, and they are exactly
    # what makes a fixed-precedence TPG unschedulable.
    if frozen_rows is None:
        others = geometry.others(robot)
        frozen = torch.cat([
            others[(tick_of - 1).clamp(min=0)],
            others[tick_of],
            others[(tick_of + 1).clamp(max=others.shape[0] - 1)],
        ], dim=1)
    else:
        frozen = frozen_rows  # caller-built, already t-1/t/t+1 widened
    bad.scatter_reduce_(
        0, edit_of, paired(spheres, frozen, margin).long(), reduce="amax"
    )

    if not geometry.timed:
        return bad == 0
    # TimedSet intervals are selected on the host before overlap checks
    # (the D2H syncs below are only paid when timed sets exist).
    tick_cpu = tick_of.cpu()
    edit_cpu = edit_of.cpu()
    manip_cpu = manip_op.cpu() if manip_op is not None else None
    # The travel between an edit's consecutive ticks against the resting objects (thin parts a
    # step can pass through), checked after the loop for all of them at once; a manipulation row
    # is its swept volume already.
    stepping = (edit_cpu[:-1] == edit_cpu[1:]) & (tick_cpu[1:] == tick_cpu[:-1] + 1)
    sweeps: list[tuple[torch.Tensor, torch.Tensor]] = []  # (resting object, its steps)
    for ts in geometry.timed:
        if row_robot is None:
            if ts.robot == robot or robot in ts.participants:
                continue
        if completion_shifts is not None and (
            ts.produced_by is not None or ts.removed_by is not None
        ):
            firsts = torch.tensor(
                [ts.first + s.get(ts.produced_by, 0) for s in completion_shifts]
            )
            lasts = torch.tensor(
                [ts.last + s.get(ts.removed_by, 0) for s in completion_shifts]
            )
            rows_cpu = (tick_cpu >= firsts[edit_cpu]) & (tick_cpu < lasts[edit_cpu])
        else:
            rows_cpu = (tick_cpu >= ts.first) & (tick_cpu < ts.last)
        if row_robot is not None:
            rows_cpu &= row_robot != ts.robot
            for participant in ts.participants:
                rows_cpu &= row_robot != participant
        if manip_cpu is not None:
            for op in ts.exempt_ops:
                rows_cpu &= manip_cpu != op
        count_rows = int(rows_cpu.sum())
        if count_rows == 0:
            continue
        idx = rows_cpu.nonzero().squeeze(-1).to(device)
        pair_margin = member_margin if ts.robot is None else margin
        hit = paired(
            spheres.index_select(0, idx),
            ts.spheres.to(device).reshape(1, -1, 4).expand(count_rows, -1, -1),
            pair_margin,
        )
        bad.scatter_reduce_(
            0, edit_of.index_select(0, idx), hit.long(), reduce="amax"
        )
        moving = rows_cpu if manip_cpu is None else rows_cpu & (manip_cpu < 0)
        steps = moving[:-1] & moving[1:] & stepping
        if ts.robot is None and bool(steps.any()):
            sweeps.append((ts.spheres, steps))

    if sweeps:
        eligible = torch.stack([steps for _, steps in sweeps], dim=1)  # [rows - 1, objects]
        at = eligible.any(dim=1).nonzero().squeeze(-1)
        moved = at.to(device)
        travel = torch.stack([spheres[moved], spheres[moved + 1]], dim=1)
        width = int((travel[..., 3] > 0).any(dim=0).any(dim=0).nonzero().max()) + 1  # drop the padding
        hits = overlap_swept(
            travel[:, :, :width],
            pad_sphere_sets([sphere_set.to(device) for sphere_set, _ in sweeps]),
            member_margin,
        )
        hit = (hits & eligible[at].to(device)).any(dim=1)
        bad.scatter_reduce_(0, edit_of[moved], hit.long(), reduce="amax")

    return bad == 0


def batch_cert_rows(group: list) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Flatten edit certification rows into batched tensors."""
    certs = [materialize_cert_rows(edit) for edit in group]
    spheres = pad_to_width([cert.spheres for cert in certs])
    device = spheres.device
    edit_of = torch.cat(
        [
            torch.full((cert.ticks.numel(),), k, dtype=torch.long)
            for k, cert in enumerate(certs)
        ]
    ).to(device)
    tick_of = torch.cat([cert.ticks for cert in certs]).to(device)
    manip_op = torch.cat(
        [
            cert.manip_op
            if cert.manip_op is not None
            else torch.full((cert.ticks.numel(),), -1, dtype=torch.long)
            for cert in certs
        ]
    ).to(device)
    return spheres, edit_of, tick_of, manip_op


def certify_candidate(
    problem: Problem, geometry: PlanGeometry, robot: int, segments: list[Segment], shifts: dict
) -> bool:
    """Certify a wholesale-replanned sequence against the incumbent."""
    device = problem.agents[0].spheres.device
    held_of = held_after_manips(problem, robot)
    bounds = sequence_boundaries(problem, robot, segments)
    chunks, ops, manips_done = [], [], 0
    for segment, at, seg_last in zip(segments, bounds, bounds[1:]):
        if isinstance(segment, ManipSeg):
            assert segment.prim.swept is not None, "preflight sets prim.swept"
            chunks.append(segment.prim.swept.to(device).unsqueeze(0).expand(seg_last - at, -1, -1))
            ops.extend([segment.prim.op] * (seg_last - at))
            manips_done += 1
        else:
            spheres = _segment_travel_spheres(problem, robot, segment, held_at(held_of, manips_done))
            chunks.append(spheres.to(device))
            ops.extend([-1] * (seg_last - at))
    tick_of = torch.arange(bounds[-1], dtype=torch.long, device=device)
    with phase("refine/certify_edits"):
        ok = certify_edits(
            geometry, robot, pad_to_width(chunks), torch.zeros_like(tick_of), tick_of, 1,
            problem.config.table.margin,
            member_margin=problem.config.preflight.member_margin,
            manip_op=torch.tensor(ops, dtype=torch.long, device=device),
            completion_shifts=[shifts])
    return bool(ok[0])
