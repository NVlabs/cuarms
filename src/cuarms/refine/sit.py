# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Safe-interval tables for SIPP: when each roadmap node and edge is free of the other robots.

The other robots' paths are fixed, so whether a node or edge is blocked at a tick is a table
lookup per robot pair. The tables are combined with static validity and resting-object
windows, and intervals are computed lazily and cached.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from cuarms.problem import Problem
from cuarms.refine.geometry import (
    FrozenPath, held_after_manips, member_gating, modes_after_manips,
    op_completion_ticks, pair_tables,
)
from cuarms.refine.schedule import earliest_starts, latest_completions
from cuarms.retime import TickPlan
from cuarms.segments import Segment
from cuarms.spheres import pool_layout


class PairTableCache:
    """Cached pair collisions and safe-interval inputs."""

    def __init__(self) -> None:
        self.frozen: dict[int, FrozenPath] = {}
        self.pairs: dict[tuple[int, int], torch.Tensor] = {}  # row * U_j + u keys
        self.member_pairs: dict[int, torch.Tensor] = {}  # row * members + m keys
        self.own: dict[int, tuple] = {}  # robot -> (rows, swept, bounds, clusters)
        self.csr: dict[int, tuple] = {}  # robot -> _pair_csr output (CSR + frozen inversion)

    def clear(self) -> None:
        """Clear all cached geometry."""
        for table in (self.frozen, self.pairs, self.member_pairs, self.own, self.csr):
            table.clear()

    def invalidate(self, robot: int) -> None:
        self.frozen.pop(robot, None)
        for key in [key for key in self.pairs if key[1] == robot]:
            del self.pairs[key]
        self.csr.clear()  # every query's global columns shift with the incumbent

    def drop_queries(self, robot: int) -> None:
        """Clear entries queried by ``robot``."""
        self.own.pop(robot, None)
        self.member_pairs.pop(robot, None)
        for key in [key for key in self.pairs if key[0] == robot]:
            del self.pairs[key]
        self.csr.pop(robot, None)


class _LazyTable:
    """Memoize table rows on first lookup."""

    def __init__(self, fn, count: int) -> None:
        self._fn, self._count, self._memo = fn, count, {}

    def __getitem__(self, row: int):
        if row not in self._memo:
            self._memo[row] = self._fn(row)
        return self._memo[row]

    def __iter__(self):
        return (self[row] for row in range(self._count))


def _intervals(blocked: np.ndarray) -> list[tuple[int, int]]:
    """[T] blocked -> sorted disjoint half-open free intervals."""
    step = np.diff(np.concatenate(([0], (~blocked).astype(np.int8), [0])))
    return list(zip(np.flatnonzero(step == 1).tolist(), np.flatnonzero(step == -1).tolist()))


@dataclass
class SafeIntervalTable:
    """One robot's safe intervals indexed by manipulation leg."""

    robot: int
    horizon: int  # the incumbent's tick count; nothing is known past it
    held_of: list[Optional[int]]  # held op after k completed manipulations
    node_intervals: list  # per leg k, per node
    edge_start_intervals: list  # per leg k, per edge: safe START ticks
    goal_holding: list  # per leg k, per node
    manip_start_intervals: list  # per stage/realization; eager, precedence-clipped
    earliest_start: list[int]  # per stage: precedence fold (incumbent ticks)
    pair_nnz: int = 0  # robot-robot CSR hits for this robot, cache-wide
    member_nnz: int = 0  # member hit-column entries


def _pair_csr(problem, robot, cache, frozen_js, num_rows, horizon):
    """Assemble cached collision hits into CSR form."""
    col_of, u_total = {}, 0
    for j in frozen_js:
        assert cache.frozen[j].row_of.shape[0] == horizon, "incumbents share one tick axis"
        col_of[j], u_total = u_total, u_total + cache.frozen[j].rows.shape[0]
    num_cols = u_total + len(problem.members)
    assert num_cols < 2**31, "global columns must fit the int32 ship"
    parts = []
    for j in frozen_js:
        width = cache.frozen[j].rows.shape[0]
        keys = cache.pairs[(robot, j)]
        parts.append((keys // width) * num_cols + keys % width + col_of[j])
    if problem.members:
        keys = cache.member_pairs[robot]
        m = len(problem.members)
        parts.append((keys // m) * num_cols + keys % m + u_total)
    if parts:
        merged = torch.cat(parts).sort().values
        csr_cols = (merged % num_cols).to(torch.int32).cpu().numpy()
        counts = torch.bincount(merged // num_cols, minlength=num_rows).cpu().numpy()
    else:
        csr_cols = np.zeros(0, dtype=np.int32)
        counts = np.zeros(num_rows, dtype=np.int64)
    indptr = np.zeros(num_rows + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    frozen_cols = (np.stack([cache.frozen[j].row_of + col_of[j] for j in frozen_js])
           if frozen_js else np.zeros((0, horizon), dtype=np.int64))
    # Index frozen hits by column so blocked lookups gather only collisions.
    flat = frozen_cols.ravel()
    order = np.argsort(flat, kind="stable")
    frozen_tick = order % horizon if horizon else order
    col_start = np.zeros(num_cols + 1, dtype=np.int64)
    np.cumsum(np.bincount(flat, minlength=num_cols), out=col_start[1:])
    return csr_cols, indptr, frozen_cols, u_total, frozen_tick, col_start


def build_sit(
    problem: Problem,
    robot: int,
    sequences: list[list[Segment]],
    plan: TickPlan,
    cache: Optional[PairTableCache] = None,
    deadline: Optional[float] = None,
) -> Optional[SafeIntervalTable]:
    """Build one robot's safe-interval table."""
    spec = problem.agents[robot]
    n, num_nodes, num_edges = (
        spec.roadmap.ticks_per_edge, spec.roadmap.num_nodes, spec.roadmap.num_edges)
    layout = pool_layout(spec.spheres)
    rows_pool = layout.rows_total
    horizon = int(plan.paths[robot].shape[0])
    cache = PairTableCache() if cache is None else cache
    if not pair_tables(problem, robot, sequences, cache, deadline):
        return None

    held_of = held_after_manips(problem, robot)
    legs = list(dict.fromkeys(held_of))
    realizations = [(s, p) for s, stage in enumerate(spec.stages) for p in stage.manips]
    frozen_js = [j for j in range(problem.num_agents) if j != robot]

    if robot not in cache.csr:
        cache.csr[robot] = _pair_csr(
            problem, robot, cache, frozen_js,
            len(legs) * rows_pool + len(realizations), horizon)
    csr_cols, indptr, frozen_cols, u_total, frozen_tick, col_start = cache.csr[robot]
    assert frozen_cols.shape[1] == horizon, "memoized CSR must share the incumbent tick axis"
    completion = op_completion_ticks(problem, plan)
    members = member_gating(problem, completion, horizon)
    sample_of = np.arange(n)

    def _frozen_hits(cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return frozen-hit positions and ticks."""
        lo = col_start[cols]
        counts = col_start[cols + 1] - lo
        total = int(counts.sum())
        if total == 0:
            empty = np.zeros(0, dtype=np.int64)
            return empty, empty
        ends = np.cumsum(counts)
        pos = np.repeat(np.arange(cols.shape[0]), counts)
        idx = np.repeat(lo - ends + counts, counts) + np.arange(total)
        return pos, frozen_tick[idx]

    def blocked_of(row: int, held: Optional[int], op: Optional[int]) -> np.ndarray:
        """Return blocked ticks for one roadmap row."""
        cols = csr_cols[indptr[row] : indptr[row + 1]]
        robot_cols = cols[cols < u_total] if members else cols
        out = np.zeros(horizon, bool)
        if robot_cols.size:
            out[_frozen_hits(robot_cols)[1]] = True
        if members:
            for c in cols[cols >= u_total] - u_total:
                window, delimits, exempt = members[c]
                skip = op in exempt if op is not None else held is not None and held in delimits
                if window is not None and not skip:
                    out[window[0] : window[1]] = True
        return out

    def edge_start_blocked(row0: int, held: Optional[int]) -> np.ndarray:
        """Return blocked departure ticks for one roadmap edge."""
        start = np.zeros(horizon, dtype=bool)
        start[max(horizon - n, 0) :] = True  # the edge must finish inside
        cols = csr_cols[indptr[row0] : indptr[row0 + n]]
        if not cols.size:
            return start
        sample = np.repeat(sample_of, np.diff(indptr[row0 : row0 + n + 1]))
        if members:
            robot_mask = cols < u_total
            robot_cols, sample_r = cols[robot_mask], sample[robot_mask]
            member_js = np.flatnonzero(~robot_mask)
        else:
            robot_cols, sample_r, member_js = cols, sample, ()
        if robot_cols.size:
            pos, ticks = _frozen_hits(robot_cols)
            s = ticks - sample_r[pos] - 1
            start[s[s >= 0]] = True  # s <= t - 1 < horizon always
        for j in member_js:
            window, delimits, _ = members[int(cols[j]) - u_total]
            if window is not None and not (held is not None and held in delimits):
                i = int(sample[j])
                start[max(window[0] - i - 1, 0) : max(window[1] - i - 1, 0)] = True
        return start

    modes_of = modes_after_manips(problem, robot)
    tables = {}  # (held, mode) -> lazy tables; legs sharing both share memoization
    for held, mode in dict.fromkeys(zip(held_of, modes_of)):
        if mode is None:  # falling open would route through statically invalid rows
            raise NotImplementedError(
                f"robot {robot} leg (held op {held}) has no mapped mode — static validity unknown"
            )
        node_ok = spec.validity.node[:, mode].numpy()
        edge_ok = spec.validity.edge[:, mode].numpy()
        base = legs.index(held) * rows_pool

        def node_fn(v: int, base=base, held=held, ok=node_ok):
            return _intervals(blocked_of(base + layout.node_row(v), held, None)) if ok[v] else []

        def edge_fn(e: int, base=base, held=held, ok=edge_ok):
            if not ok[e]:
                return []
            return _intervals(edge_start_blocked(base + layout.edge_row(e), held))

        nodes = _LazyTable(node_fn, num_nodes)

        def goal_fn(v: int, nodes=nodes):
            iv = nodes[v]
            return iv[-1][0] if iv and iv[-1][1] == horizon else horizon

        tables[(held, mode)] = (nodes, _LazyTable(edge_fn, num_edges), _LazyTable(goal_fn, num_nodes))
    by_leg = [tables[key] for key in zip(held_of, modes_of)]
    node_intervals, edge_intervals, goal_holding = map(list, zip(*by_leg))

    latest = latest_completions(problem, robot, sequences)
    manip_start: list[list] = [[] for _ in spec.stages]
    for m, (stage_idx, prim) in enumerate(realizations):
        blocked = blocked_of(len(legs) * rows_pool + m, None, prim.op)
        start = np.ones(horizon, dtype=bool)
        if prim.ticks <= horizon:  # start s blocked iff any of [s, s + ticks) is
            start[: horizon - prim.ticks + 1] = np.lib.stride_tricks.sliding_window_view(
                blocked, prim.ticks).any(axis=1)
        if prim.op in latest:  # legal starts live in [0, cap)
            start[max(latest[prim.op] - prim.ticks + 2, 0) :] = True
        manip_start[stage_idx].append(_intervals(start))

    return SafeIntervalTable(
        robot=robot, horizon=horizon, held_of=held_of,
        node_intervals=node_intervals, edge_start_intervals=edge_intervals,
        goal_holding=goal_holding, manip_start_intervals=manip_start,
        earliest_start=earliest_starts(problem, robot, completion),
        pair_nnz=sum(cache.pairs[(robot, j)].shape[0] for j in frozen_js),
        member_nnz=cache.member_pairs[robot].shape[0] if problem.members else 0,
    )
