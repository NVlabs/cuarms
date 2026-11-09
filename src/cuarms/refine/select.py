# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Select disjoint certified edits by exact batched cost.

Candidate sets hold edits with disjoint tick spans; each set is assembled into a full
plan to compute its exact cost, and a set is accepted only if it lowers that cost.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch

from cuarms.problem import Problem
from cuarms.refine import ragged
from cuarms.refine.moves.base import Edit
from cuarms.refine.score import PlanTimes, _candidate_floors, _replacement_costs
from cuarms.refine.stats import bump
from cuarms.retime import TickPlan, replay_floors_rows
from cuarms.segments import ManipSeg, Segment

# Selection is 1 DP set + _RANDOM_SETS coin-scanned sets, all gated.
_RANDOM_SETS = 3
_SET_COIN = 0.7


def draw_sets(
    starts: np.ndarray,
    ends: np.ndarray,
    num_sets: int,
    p: float,
    generator: torch.Generator,
) -> np.ndarray:
    """Draw coin-filtered, end-ordered disjoint sets."""
    count = starts.shape[0]
    order = np.argsort(ends, kind="stable")
    coins = torch.rand((num_sets, count), generator=generator).numpy()
    approved = coins < p
    kept = np.zeros((num_sets, count), dtype=bool)
    frontier = np.zeros(num_sets, dtype=np.int64)
    for k in order:
        take = approved[:, k] & (frontier <= starts[k])
        kept[:, k] = take
        frontier = np.where(take, ends[k], frontier)
    return kept


def _relocates_manip(edit: Edit) -> bool:
    return any(isinstance(s, ManipSeg) for s in edit.replacement)


def _dp_set(starts: np.ndarray, ends: np.ndarray, gains: np.ndarray) -> np.ndarray:
    """Maximum additive solo-gain interval set."""
    order = np.argsort(ends, kind="stable")
    s, e, g = starts[order], ends[order], np.maximum(gains[order], 0.0)
    prior = np.searchsorted(e, s, side="right") - 1  # last compatible index
    best = np.zeros(len(order) + 1)
    took = np.zeros(len(order), dtype=bool)
    for i in range(len(order)):
        with_i = best[prior[i] + 1] + g[i]
        took[i] = g[i] > 0.0 and with_i > best[i]
        best[i + 1] = with_i if took[i] else best[i]
    kept = np.zeros(len(order), dtype=bool)
    i = len(order) - 1
    while i >= 0:
        if took[i]:
            kept[order[i]] = True
            i = prior[i]
        else:
            i -= 1
    return kept


class _EditCosts(NamedTuple):
    """What each edit changes in the plan's cost: the durations of its replacement segments and
    its distance change, flattened once per selection so that set_costs computes the exact cost of
    every candidate set in one batch."""

    robot: torch.Tensor  # [K] long
    first: torch.Tensor  # [K] long, first replaced segment
    lengths: torch.Tensor  # [K] long, replaced segments
    times: torch.Tensor  # [sum lengths] float64 segment seconds
    distance: torch.Tensor  # [K] float64 distance change; meaningful where `distanced`
    distanced: torch.Tensor  # [K] bool
    slides: np.ndarray  # edits that relocate a manipulation (slide the plan tail)
    # (k, p): edit p ends where same-robot edit k starts, sharing its seam segment.
    seams: tuple[torch.Tensor, torch.Tensor]


def _edit_costs(
    problem: Problem, times: PlanTimes, plan: TickPlan, edits: list[Edit],
    members: set[int],
) -> _EditCosts:
    """Every edit's _EditCosts; distance changes only for `members`, the edits sets can hold."""
    w_sod = problem.config.cost.weights[2]
    replaced = [_replacement_costs(problem, edit.robot, plan, edit) for edit in edits]
    distanced = [
        bool(w_sod) and rows is not None and k in members
        for k, (_, _, rows) in enumerate(replaced)
    ]
    if any(distanced):
        assert times.per_robot_distance is not None
    distance = [
        float(rows.sum())
        - float(times.per_robot_distance[edit.robot, first : first + seconds.shape[0]].sum())
        if has else 0.0
        for edit, (first, seconds, rows), has in zip(edits, replaced, distanced)
    ]
    ends_at: dict[tuple[int, int], list[int]] = {}
    for k, edit in enumerate(edits):
        ends_at.setdefault((edit.robot, edit.last), []).append(k)
    seams = [
        (k, p) for k, edit in enumerate(edits) for p in ends_at.get((edit.robot, edit.first), ())
    ]
    return _EditCosts(
        robot=torch.tensor([edit.robot for edit in edits], dtype=torch.long),
        first=torch.tensor([first for first, _, _ in replaced], dtype=torch.long),
        lengths=torch.tensor([seconds.shape[0] for _, seconds, _ in replaced], dtype=torch.long),
        times=torch.cat([seconds for _, seconds, _ in replaced]).double(),
        distance=torch.tensor(distance, dtype=torch.float64),
        distanced=torch.tensor(distanced, dtype=torch.bool),
        slides=np.array([k for k, edit in enumerate(edits) if _relocates_manip(edit)], dtype=np.int64),
        seams=tuple(torch.tensor(column, dtype=torch.long) for column in zip(*seams))
        if seams else (torch.zeros(0, dtype=torch.long),) * 2,
    )


def set_costs(
    problem: Problem,
    times: PlanTimes,
    sequences: list[list[Segment]],
    edits: list[Edit],
    edit_costs: _EditCosts,
    kept: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The exact cost of every set of edits (each row of `kept`) in one batch, and its per-robot
    distance deltas.

    Adjacent edits share a zero-motion seam because their endpoints are
    pinned. The authoritative gate reuses the returned deltas instead of
    repeating sphere-distance FK.
    """
    w_mk, w_soc, w_sod = problem.config.cost.weights
    num_sets = kept.shape[0]
    rows = times.per_robot.double().unsqueeze(0).repeat(num_sets, 1, 1)
    sod_delta = torch.zeros(num_sets, len(sequences), dtype=torch.float64)
    membership = torch.from_numpy(kept)
    sets, members = membership.nonzero(as_tuple=True)
    of, at = ragged.owners(edit_costs.lengths[members])
    offsets = ragged.starts(edit_costs.lengths)
    edit = members[of]
    rows[sets[of], edit_costs.robot[edit], edit_costs.first[edit] + at] = edit_costs.times[offsets[edit] + at]
    if w_sod:
        distanced = edit_costs.distanced[members]
        sod_delta.view(-1).index_add_(
            0, (sets * len(sequences) + edit_costs.robot[members])[distanced],
            edit_costs.distance[members][distanced],
        )
    after, before = edit_costs.seams
    seam_set, seam = (membership[:, after] & membership[:, before]).nonzero(as_tuple=True)
    rows[seam_set, edit_costs.robot[after[seam]], edit_costs.first[after[seam]]] = 0.0
    # Disjoint spans admit at most ONE plan-tail relocation per set.
    floor_owner = np.full(num_sets, -1, dtype=np.int64)
    if edit_costs.slides.size:
        slides = kept[:, edit_costs.slides]
        assert (slides.sum(axis=1) <= 1).all(), "two suffix slides in one set"
        floor_owner = np.where(slides.any(axis=1), edit_costs.slides[slides.argmax(axis=1)], -1)
    base = rows.amax(dim=1)  # [M, T-1] shared-clock per-tick seconds
    floored = torch.empty_like(base)
    for owner in np.unique(floor_owner):
        group = torch.from_numpy(np.nonzero(floor_owner == owner)[0])
        floors = (
            [floor for _, floor in times.floors]
            if owner < 0
            else _candidate_floors(
                times, problem, edits[owner].robot,
                sequences[edits[owner].robot], edits[owner],
            )
        )
        floored[group] = replay_floors_rows(base[group], floors)
    makespan = floored.sum(dim=1)
    cost = w_mk * makespan
    if w_soc:
        moved = rows > 0
        ticks = torch.arange(1, rows.shape[2] + 1)
        completion = (moved.long() * ticks).amax(dim=2)  # [M, N]
        prefix = torch.cat(
            [torch.zeros(num_sets, 1, dtype=torch.float64),
             floored.cumsum(dim=1)],
            dim=1,
        )
        soc = prefix.gather(1, completion).sum(dim=1)
        cost = cost + w_soc * soc
    if w_sod:
        assert times.per_robot_distance is not None, "sod pricing needs rows"
        totals = times.per_robot_distance.double().sum(dim=1)
        cost = cost + w_sod * (totals.sum() + sod_delta.sum(dim=1))
    return cost, sod_delta


def select_sets(
    problem: Problem,
    times: PlanTimes,
    plan: TickPlan,
    sequences: list[list[Segment]],
    edits: list[Edit],
    candidates: list[list[int]],
    generator: torch.Generator,
    meta: dict,
) -> list[tuple[list[int], float, dict[int, float]]]:
    """Return candidate sets ordered by predicted exact cost."""
    if not candidates:
        return []
    starts = np.array(
        [min(edits[k].first for k in cand) for cand in candidates],
        dtype=np.int64,
    )
    ends = np.array(
        [max(edits[k].last for k in cand) for cand in candidates],
        dtype=np.int64,
    )
    kept = draw_sets(starts, ends, _RANDOM_SETS, _SET_COIN, generator)
    # Directed set: cost every candidate solo (one batched pass), then the
    # weighted-interval-scheduling DP composes the max-total-gain set.
    edit_costs = _edit_costs(
        problem, times, plan, edits, {k for cand in candidates for k in cand}
    )
    solo_edits = np.zeros((len(candidates), len(edits)), dtype=bool)
    for c, cand in enumerate(candidates):
        solo_edits[c, cand] = True
    solo_costs, _ = set_costs(problem, times, sequences, edits, edit_costs, solo_edits)
    incumbent_seconds = float(
        set_costs(
            problem, times, sequences, edits, edit_costs,
            np.zeros((1, len(edits)), dtype=bool),
        )[0][0]
    )
    gains = incumbent_seconds - solo_costs.numpy()
    kept = np.concatenate([_dp_set(starts, ends, gains)[None], kept])
    kept = kept[kept.any(axis=1)]
    if kept.shape[0] == 0:
        return []
    bump(meta, "sets_drawn", 1 + _RANDOM_SETS)
    kept_edits = np.zeros((kept.shape[0], len(edits)), dtype=bool)
    for c, cand in enumerate(candidates):
        rows = kept[:, c]
        for k in cand:
            kept_edits[rows, k] = True
    costs, sod_delta = set_costs(
        problem, times, sequences, edits, edit_costs, kept_edits
    )
    order = torch.argsort(costs).tolist()
    out = []
    for m in order:
        members = np.nonzero(kept_edits[m])[0].tolist()
        deltas = {
            robot: float(sod_delta[m, robot])
            for robot in range(sod_delta.shape[1])
            if float(sod_delta[m, robot]) != 0.0
        }
        out.append((members, float(costs[m]), deltas))
    return out
