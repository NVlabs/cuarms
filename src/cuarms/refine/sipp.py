# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""A* over (stage, roadmap node, safe interval) for replanning one robot.

The cost is the robot's own motion plus the time the rest of the team spends over each step;
the heuristic is the cost-to-go in the same units. The horizon is fixed: if the robot cannot
finish within it, the search returns no path.
"""
from __future__ import annotations

import heapq
import random
import time
from dataclasses import dataclass
from itertools import accumulate
from typing import Optional

from cuarms.candidates import Edge
from cuarms.heuristic import SequenceHeuristic
from cuarms.problem import Problem
from cuarms.refine.score import frozen_timeline
from cuarms.refine.sit import SafeIntervalTable
from cuarms.retime import TickPlan, cumulative_times
from cuarms.segments import Hold, ManipSeg, Segment


@dataclass
class SippStats:
    expansions: int = 0
    generated: int = 0
    dominated: int = 0
    completed: bool = False
    reason: str = ""  # "completed" | "cap" | "deadline" | "exhausted"


@dataclass
class SippPath:
    segments: list[Segment]
    g: float
    arrival: int


def _advance_travel(stages, stage: int, node: int) -> int:
    """Advance travel stages completed at the current node."""
    while stage < len(stages) - 1 and not stages[stage].manips and node in stages[stage].goals:
        stage += 1
    return stage


@dataclass(eq=False, slots=True)
class _Label:
    """One search label."""

    stage: int
    node: int
    interval: int  # index into node_intervals[leg][node]
    tick: int  # arrival tick on the shared timeline
    g: float  # accumulated cost so far (module docstring's currency)
    parent: Optional["_Label"]
    action: Optional[tuple]
    alive: bool = True


def sipp(problem: Problem, robot: int, sequences: list[list[Segment]], plan: TickPlan,
         table: SafeIntervalTable, seed: int = 0, max_expansions: Optional[int] = None,
         heuristic: Optional[SequenceHeuristic] = None, deadline: Optional[float] = None,
         ) -> tuple[Optional[SippPath], SippStats]:
    """Search for one robot's path within the incumbent horizon."""
    spec = problem.agents[robot]
    stages, roadmap, stats = spec.stages, spec.roadmap, SippStats()
    num_stages, n, horizon = len(stages), spec.roadmap.ticks_per_edge, table.horizon
    assert table.robot == robot and plan.paths[robot].shape[0] == horizon
    assert num_stages >= 1 and not stages[-1].manips, "final stage must be travel"
    first = sequences[robot][0]
    assert isinstance(first, Hold) and first.node is not None, "off-roadmap start: a refiner skip"
    heuristic = SequenceHeuristic(spec) if heuristic is None else heuristic

    # Safe-interval table key for each stage.
    leg_of_stage = list(accumulate((bool(s.manips) for s in stages[:-1]), initial=0))
    node_iv, edge_iv = table.node_intervals, table.edge_start_intervals

    # Clocking own moves keeps g monotone in the departure tick (the
    # earliest-start successor rule stays optimal) at the price of never
    # crediting own/frozen concurrency; a frozen-idle wait stays free.
    w_time = spec.cost.w_mk + spec.cost.w_soc
    edge_cost = heuristic.edge_weights.tolist()
    manip_cost = {}
    for s, stage in enumerate(stages):
        for r, m in enumerate(stage.manips):
            assert m.ticks >= 2, f"op {m.op}: a 1-segment trace cannot carry its dwell floor"
            manip_cost[s, r] = spec.cost.trace_cost(m.q_trace, m.min_duration)
    clock = cumulative_times(frozen_timeline(problem, robot, sequences, plan)).tolist()  # [T]

    heap, best_label, rng, counter = [], {}, random.Random(seed), 0

    def push(label):
        nonlocal counter
        h = heuristic.h(label.stage, label.node)
        if h == float("inf"):  # unreachable inside any horizon: prune, keep inf off the heap
            return
        key = (label.stage, label.node, label.interval)
        # One label per state is heuristic dominance, not a Pareto frontier:
        # the propagating invariant is own = g - w_time*clock[tick], so a
        # held label can dominate on (g, tick) yet carry strictly worse own
        # cost, or drop an earlier-but-pricier departure that alone catches a
        # closing window. A None result is therefore NOT an infeasibility
        # certificate and "completed" is not proven cheapest — fine: SIPP
        # only PROPOSES; the exact plan_cost gate decides.
        held = best_label.get(key)
        if held is not None:
            if (held.g, held.tick) <= (label.g, label.tick):
                stats.dominated += 1
                return
            held.alive = False
            stats.dominated += 1
        best_label[key] = label
        stats.generated += 1
        counter += 1
        heapq.heappush(heap, (label.g + h, rng.random(), counter, 0, label))

    # Label-independent successors, memoized per (stage, node): edges
    # depart inside the current interval; realizations land in the NEXT leg.
    def skeleton(stage, node):
        leg = leg_of_stage[stage]
        skel = [(edge_cost[e], edge_iv[leg][e], int(roadmap.edge_to[e]), leg, n,
                 _advance_travel(stages, stage, int(roadmap.edge_to[e])), ("edge", e), None)
                for e in roadmap.out_edges[node]]
        skel += [(manip_cost[stage, r], table.manip_start_intervals[stage][r], m.exit_node,
                  leg_of_stage[stage + 1], m.ticks - 1,
                  _advance_travel(stages, stage + 1, m.exit_node), ("manip", stage, r),
                  table.earliest_start[stage])
                 for r, m in enumerate(stages[stage].manips) if m.entry_node == node]
        return skel

    successors = {}

    def expand(label):
        nonlocal counter
        stage, tick = label.stage, label.tick
        leg = leg_of_stage[stage]
        _, until = node_iv[leg][label.node][label.interval]
        if (stage == num_stages - 1 and label.node in stages[stage].goals
                and tick >= table.goal_holding[leg][label.node]):
            counter += 1
            heapq.heappush(heap, (label.g, rng.random(), counter, 1, label))
        key = (stage, label.node)
        skel = successors.get(key)
        if skel is None:
            skel = successors[key] = skeleton(stage, label.node)
        clock0 = clock[tick]
        for move, intervals, target, tleg, arr, next_stage, action, floor in skel:
            t0, cap = (tick, until) if floor is None else (max(tick + 1, floor), until + 1)
            target_iv = node_iv[tleg][target]
            g0 = label.g + move
            for p, q_end in intervals:
                if p >= cap:
                    break
                lim = q_end if q_end < cap else cap
                for k, (c, e) in enumerate(target_iv):
                    ca = c - arr
                    if ca >= lim:
                        break
                    start = max(t0, p, ca)
                    if start < lim and start < e - arr:
                        push(_Label(next_stage, target, k, start + arr,
                                    g0 + w_time * (clock[start + arr] - clock0), label,
                                    action + (start,)))

    stage0 = _advance_travel(stages, 0, first.node)
    root_iv = node_iv[leg_of_stage[stage0]][first.node]
    root = next((i for i, (a, b) in enumerate(root_iv) if a <= 0 < b), None)
    assert root is not None, f"start node {first.node} blocked at tick 0: table contradicts plan"
    push(_Label(stage0, first.node, root, 0, 0.0, None, None))

    best = None
    while heap:
        _, _, _, kind, label = heapq.heappop(heap)
        if kind == 1:
            best, stats.completed, stats.reason = label, True, "completed"
            break
        if not label.alive:
            continue
        capped = max_expansions is not None and stats.expansions >= max_expansions
        if capped or (deadline is not None and time.monotonic() >= deadline):
            stats.reason = "cap" if capped else "deadline"
            done = [entry for entry in heap if entry[3] == 1]
            if done:
                best, stats.completed = min(done)[4], True
            break
        stats.expansions += 1
        expand(label)

    if best is None:
        stats.reason = stats.reason or "exhausted"
        return None, stats
    return SippPath(_emit_segments(problem, robot, horizon, best), best.g, best.tick), stats


def _emit_segments(problem: Problem, robot: int, horizon: int, done: _Label) -> list[Segment]:
    """Convert a completed label chain into horizon-length segments."""
    spec = problem.agents[robot]
    roadmap, n = spec.roadmap, spec.roadmap.ticks_per_edge
    actions, label = [], done
    while label.action is not None:
        actions.append(label.action)
        label = label.parent
    actions.reverse()
    segments, node, at = [], label.node, 0  # root start node; next uncovered tick

    def hold_until(tick):
        nonlocal at
        if tick > at:
            segments.append(Hold(config=roadmap.nodes[node], ticks=tick - at, node=node))
            at = tick

    for action in actions:
        if action[0] == "edge":
            _, edge, depart = action
            hold_until(depart + 1)  # at the source through tick `depart`
            segments.append(Edge(edge, int(roadmap.edge_to[edge])))
            node, at = int(roadmap.edge_to[edge]), depart + 1 + n
        else:
            _, stage, r, start = action
            prim = spec.stages[stage].manips[r]
            hold_until(start)  # at the entry through tick start - 1
            segments.append(ManipSeg(prim, pad=0))
            node, at = prim.exit_node, start + prim.ticks
    hold_until(horizon)  # trailing hold at the final config
    assert at == horizon, f"emitted {at} ticks for a {horizon}-tick horizon"
    return segments
