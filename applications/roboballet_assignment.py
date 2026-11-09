# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Assign multigoal IK targets to arms with Hungarian matching."""
from __future__ import annotations

from itertools import combinations
from typing import AbstractSet, Dict, Iterator, List, Set, Tuple

import numpy as np

from cuarms.profiling import phase

Rounds = List[Dict[int, int]]
GoalSets = Dict[Tuple[int, int], List[List[float]]]
Assignment = Tuple[Rounds, GoalSets, Set[int]]

_INF = 1e9  # Hungarian padding for unreachable / padded cells


def dataset_round_robin_multigoal_hungarian(
    n_goals: np.ndarray,
    best_q: np.ndarray,
    start_q: np.ndarray,
    *,
    forbidden: AbstractSet[Tuple[int, int, int]] = frozenset(),
    verbose: bool = True,
) -> Assignment:
    """Return assignment rounds, goal sets, and skipped targets."""
    from scipy.optimize import linear_sum_assignment

    num_targets, num_arms = n_goals.shape[:2]
    cur_q = {a: np.asarray(start_q[a], dtype=np.float64)[:7] for a in range(num_arms)}

    def _goal_configs(arm: int, target: int) -> List[List[float]]:
        qs = []
        for k in range(int(n_goals[target, arm])):
            g = np.asarray(best_q[target, arm, k], dtype=np.float64)[:7]
            if np.all(np.isfinite(g)):
                qs.append(g.tolist())
        return qs

    def _min_cost(arm: int, target: int):
        """(cost, seed goal) of the nearest valid config, or None."""
        best = None
        for g in _goal_configs(arm, target):
            c = float(np.linalg.norm(cur_q[arm] - np.asarray(g)))
            if best is None or c < best[0]:
                best = (c, g)
        return best

    skipped: Set[int] = {
        t for t in range(num_targets)
        if not any(int(n_goals[t, a]) > 0 for a in range(num_arms))
    }
    if verbose:
        for t in sorted(skipped):
            print(
                f"[assignment] target{t} unreachable by ALL arms — skipping.",
                flush=True,
            )

    unreached = set(range(num_targets)) - skipped
    rounds: Rounds = []
    goal_sets: GoalSets = {}
    while unreached:
        candidates = sorted(unreached)
        n = max(num_arms, len(candidates))
        cost = np.full((n, n), _INF, dtype=np.float64)
        seeds: Dict[Tuple[int, int], List[float]] = {}
        for arm in range(num_arms):
            for ci, target in enumerate(candidates):
                if (len(rounds), arm, target) in forbidden:
                    continue
                mc = _min_cost(arm, target)
                if mc is not None:
                    cost[arm, ci] = mc[0]
                    seeds[(arm, ci)] = mc[1]

        rnd: Dict[int, int] = {}
        for ri, ci in zip(*linear_sum_assignment(cost)):
            ri, ci = int(ri), int(ci)
            if ri >= num_arms or ci >= len(candidates) or cost[ri, ci] >= _INF:
                continue
            target = candidates[ci]
            rnd[ri] = target
            goal_sets[(ri, target)] = _goal_configs(ri, target)
            # Thread the assignment seed into the next round.
            cur_q[ri] = np.asarray(seeds[(ri, ci)], dtype=np.float64)
        if not rnd:
            if verbose:
                print(
                    f"[assignment] no feasible assignment for remaining targets "
                    f"{sorted(unreached)}. Stopping.",
                    flush=True,
                )
            skipped |= unreached
            break
        rounds.append(rnd)
        unreached -= set(rnd.values())
        if verbose:
            print(f"[assignment] round {len(rounds) - 1}: {rnd}", flush=True)

    if verbose:
        print(
            f"[assignment] {len(rounds)} rounds, skipped={sorted(skipped)}",
            flush=True,
        )
    return rounds, goal_sets, skipped


def _assignment_map(rounds: Rounds) -> dict:
    """target -> (arm, round index)."""
    return {
        target: (arm, index)
        for index, rnd in enumerate(rounds)
        for arm, target in rnd.items()
    }


def _assignment_distance(a: dict, b: dict) -> float:
    """Schedule disagreement: 1 per target on a different arm, 0.5 per
    target on the same arm at a different tour position."""
    total = 0.0
    for target, (arm, position) in a.items():
        other = b.get(target)
        if other is None or other[0] != arm:
            total += 1.0
        elif other[1] != position:
            total += 0.5
    return total


def diverse_prefix(assignments: List[Assignment], count: int) -> List[Assignment]:
    """Reorder so the first ``count`` schedules are maximally mutually
    distant (greedy max-min). The enumeration emits the SMALLEST
    perturbations of the greedy baseline first, so a plain prefix is
    maximally similar to it — the opposite of what a best-of portfolio
    wants. Rank 0 (the baseline) stays first; unselected candidates keep
    their enumeration order behind the diverse head."""
    if len(assignments) <= count:
        return assignments
    maps = [_assignment_map(rounds) for rounds, _, _ in assignments]
    chosen = [0]
    remaining = list(range(1, len(assignments)))
    while len(chosen) < count and remaining:
        best = max(
            remaining,
            key=lambda k: min(
                _assignment_distance(maps[k], maps[c]) for c in chosen
            ),
        )
        chosen.append(best)
        remaining.remove(best)
    return [assignments[k] for k in chosen + remaining]


def assignment_candidates(
    n_goals: np.ndarray,
    best_q: np.ndarray,
    start_q: np.ndarray,
    limit: int,
) -> List[Assignment]:
    """Return a stable prefix of distinct Hungarian assignment schedules."""
    return list(iter_assignment_candidates(n_goals, best_q, start_q, limit))


def iter_assignment_candidates(
    n_goals: np.ndarray,
    best_q: np.ndarray,
    start_q: np.ndarray,
    limit: int,
    *,
    diverse_count: int | None = None,
) -> Iterator[Assignment]:
    """Suspend after each assignment; diverse ranking defers its full pool.

    Rank zero is the existing greedy schedule. Later schedules exclude the
    smallest possible combinations of its decisions, which preserves the
    baseline at K=1 and reaches beyond the number of baseline targets without
    adding a second assignment algorithm.
    """
    if limit < 1:
        raise ValueError("assignment candidate limit must be positive")
    if diverse_count is not None:
        candidates = iter_assignment_candidates(n_goals, best_q, start_q, limit)
        baseline = next(candidates)
        yield baseline
        yield from diverse_prefix([baseline, *candidates], diverse_count)[1:]
        return
    n_goals, best_q, start_q = n_goals.copy(), best_q.copy(), start_q.copy()
    with phase("schedule/assignment/first"):
        baseline = dataset_round_robin_multigoal_hungarian(
            n_goals, best_q, start_q
        )
    yield baseline
    if limit == 1:
        return

    baseline_rounds, _, baseline_skipped = baseline

    def key(rounds: Rounds) -> tuple:
        return tuple(
            tuple(sequence)
            for sequence in per_arm_sequences(rounds, start_q.shape[0])
        )

    seen = {key(baseline_rounds)}
    cells = [
        (round_index, arm, target)
        for round_index, rnd in enumerate(baseline_rounds)
        for arm, target in sorted(rnd.items())
    ]
    # Singles cover most 40-target episodes; pairs and, when deduplication is
    # heavy, triples let 10-target episodes reach K=32 without a power-set
    # search.
    for size in range(1, min(3, len(cells)) + 1):
        for forbidden in combinations(cells, size):
            with phase("schedule/assignment/alternative"):
                candidate = dataset_round_robin_multigoal_hungarian(
                    n_goals,
                    best_q,
                    start_q,
                    forbidden=frozenset(forbidden),
                    verbose=False,
                )
            rounds, _, skipped = candidate
            schedule = key(rounds)
            if skipped == baseline_skipped and schedule not in seen:
                seen.add(schedule)
                yield candidate
                if len(seen) == limit:
                    return


def per_arm_sequences(rounds: Rounds, num_arms: int) -> List[List[int]]:
    """Concatenate the Hungarian rounds into per-arm ordered target sequences."""
    seq: List[List[int]] = [[] for _ in range(num_arms)]
    for rnd in rounds:
        for arm, target in rnd.items():
            seq[arm].append(target)
    return seq


def union_goal_sets(assignments: List[Assignment]) -> GoalSets:
    """Collect the arm-target IK sets used by the assignments."""
    goals: GoalSets = {}
    for _, assignment_goals, _ in assignments:
        goals.update(assignment_goals)
    return goals
