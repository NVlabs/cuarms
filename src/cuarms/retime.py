# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The timed plan (TickPlan) and retiming: from shared ticks to wall-clock trajectories.

Every robot's path is sampled on one shared tick axis. Each tick lasts as long as the slowest
robot's move in it at its velocity limits, so ticks in which everyone is still cost nothing.
Time floors keep minimum durations (welds, settling) and add only the time the robots' own
motion does not already cover. The paths are then resampled at a fixed time step.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping

import torch

from cuarms.config import joint_metrics
from cuarms.cost import CostModel, synchronized_tick_times
from cuarms.problem import Event


@dataclass(frozen=True)
class TimeFloor:
    """Minimum total wall time over segments [first, last] (inclusive
    indices into the [T-1] segment axis). Emitted from
    ManipPrimitive.min_duration over the trace's segments plus the
    contiguous still-at-exit ticks that follow (never post-manip
    motion). ``paced`` selects how a deficit is paid: scale the range's
    own motion uniformly (a slow-executed primitive) instead of the
    default dwell at the range's end (a settle/weld hold)."""

    first: int
    last: int
    seconds: float
    paced: bool = False


@dataclass(frozen=True)
class TickPlan:
    """One plan in the lockstep tick frame: paths, floors, and events all
    index the SAME tick axis, so they are meaningful only together —
    editing any field alone silently invalidates the others."""

    paths: list[torch.Tensor]  # per agent, lockstep [T, dof] tick configs
    # One wall-time floor per executed primitive with min_duration > 0;
    # retime() holds them open, or still ticks compress to zero.
    time_floors: tuple[TimeFloor, ...] = ()
    events: tuple[tuple[int, int, Event], ...] = ()  # (global tick, agent, event)
    stage_completion_rounds: Mapping[tuple[int, int], int] = field(default_factory=dict)
    # (agent, stage) -> the executed primitive's LAST tick, dwell included
    # (the op's completion tick; segments.assemble_segments emits it for
    # every executed manip, min_duration or not).
    stage_completion_ticks: Mapping[tuple[int, int], int] = field(default_factory=dict)
    # TPG adds synchronization points without changing geometric distance.
    distance_paths: tuple[torch.Tensor, ...] | None = None
    # Half-open spans aligned with events; empty means [tick - 1, tick).
    event_spans: tuple[tuple[int, int], ...] = ()


@dataclass
class RetimedPlan:
    paths: list[torch.Tensor]  # per agent [T', dof] at fixed dt
    dt: float
    tick_time: torch.Tensor  # [T] cumulative seconds of each ORIGINAL tick
    tick_index: torch.Tensor  # [T] corresponding fixed-rate replay row
    makespan: float
    sum_of_costs: float
    sum_of_distances: float
    distance_metric: str
    cost: float

    def cost_metrics(self, ndigits: int = 3) -> dict:
        """The reported cost columns every application row/metadata shares."""
        return {
            "sum_of_distances": round(self.sum_of_distances, ndigits),
            "distance_metric": self.distance_metric,
            "cost_total": round(self.cost, ndigits),
        }

    def physical_paths(self, dt: float | None = None) -> list[torch.Tensor]:
        """Resample on physical time instead of the padded waypoint replay grid."""
        dt = self.dt if dt is None else dt
        if dt <= 0:
            raise ValueError("replay dt must be positive")
        original = [path[self.tick_index] for path in self.paths]
        if len(self.tick_time) == 1:
            return [path[:1] for path in original]

        grid = torch.arange(
            math.ceil(self.makespan / dt) + 1,
            dtype=self.tick_time.dtype,
            device=self.tick_time.device,
        ) * dt
        upper = torch.searchsorted(self.tick_time, grid, right=True).clamp(
            1, len(self.tick_time) - 1
        )
        lower = upper - 1
        span = (self.tick_time[upper] - self.tick_time[lower]).clamp_min(1e-9)
        alpha = ((grid - self.tick_time[lower]) / span).clamp(0.0, 1.0).unsqueeze(-1)
        return [
            path[lower] * (1.0 - alpha) + path[upper] * alpha
            for path in original
        ]


def replay_floors_(ticks: torch.Tensor, floors) -> torch.Tensor:
    """Top up TimeFloor deficits in ``ticks`` in place. A paced floor with
    moving segments scales the range's segment times uniformly (the primitive
    plays slower end-to-end, no dead stop before its exit event); otherwise
    the deficit lands on the range's last segment (a settle/weld dwell — also
    where later-ending overlapping floors see it)."""
    for floor in sorted(floors, key=lambda f: (f.last, f.first)):
        assert 0 <= floor.first <= floor.last < ticks.shape[0], f"bad floor {floor}"
        span = ticks[floor.first : floor.last + 1]
        total = float(span.sum())
        if floor.seconds > total:
            if floor.paced and total > 0.0:
                span *= floor.seconds / total
            else:
                ticks[floor.last] += floor.seconds - total
    return ticks


def replay_floors(base: torch.Tensor, floors) -> torch.Tensor:
    """[T-1] segment times with TimeFloor deficits topped up, without
    mutating the input. Ascending by end: topping up a floor's LAST
    segment is seen by every later-ending overlapping floor's sum, and
    times only grow, so already-satisfied floors stay satisfied."""
    return replay_floors_(base.clone(), floors)


def replay_floors_rows(rows: torch.Tensor, floors) -> torch.Tensor:
    """``replay_floors_`` vectorized over [K, T-1] candidate rows sharing
    one floor list — the per-candidate replay loop was the scoring hot
    spot. Mutates and returns ``rows``."""
    for floor in sorted(floors, key=lambda f: (f.last, f.first)):
        assert 0 <= floor.first <= floor.last < rows.shape[1], f"bad floor {floor}"
        span = rows[:, floor.first : floor.last + 1]
        total = span.sum(dim=1)
        deficit = (floor.seconds - total).clamp_min(0.0)
        if floor.paced:
            moving = total > 0.0
            scale = torch.where(
                moving,
                (floor.seconds / total.clamp_min(1e-12)).clamp_min(1.0),
                torch.ones_like(total),
            )
            span *= scale.unsqueeze(1)
            rows[:, floor.last] += torch.where(
                moving, torch.zeros_like(deficit), deficit
            )
        else:
            rows[:, floor.last] += deficit
    return rows


def floored_tick_times(plan: TickPlan, cost_models: list[CostModel]) -> torch.Tensor:
    """[T-1] per-segment wall times with TimeFloor deficits topped up — the
    physical half shared by retime() and refine's cost evaluation."""
    tick_times = synchronized_tick_times(plan.paths, cost_models)  # [T-1]
    if plan.time_floors:
        tick_times = replay_floors(tick_times, plan.time_floors)
    spans = plan.event_spans or tuple(
        (tick - 1, tick) for tick, _, _ in plan.events
    )
    if len(spans) != len(plan.events):
        raise ValueError("event spans must align with events")
    event_floors = []
    for (_, _, event), (first, last) in zip(plan.events, spans):
        if event.duration <= 0.0:
            continue
        if not 0 <= first < last <= tick_times.shape[0]:
            raise ValueError(f"bad event span [{first}, {last})")
        event_floors.append(TimeFloor(first, last - 1, event.duration))
    if event_floors:
        replay_floors_(tick_times, event_floors)
    return tick_times


def cumulative_times(tick_times: torch.Tensor) -> torch.Tensor:
    """[T] cumulative seconds of each tick (leading zero)."""
    return torch.cat([torch.zeros(1), tick_times.cumsum(0)])


def last_active_index(active: torch.Tensor) -> int:
    """1 + the last True index (0 if none) — the per-agent completion rule
    sum_of_costs_seconds and the refine scorer share."""
    return int(torch.nonzero(active).max()) + 1 if bool(active.any()) else 0


def sum_of_costs_seconds(paths: list[torch.Tensor], cumulative: torch.Tensor) -> float:
    """Per-agent completion (last tick the agent still MOVES), summed.

    Dwells count as waiting, not work: a trailing dwell-floor deficit lands on
    a still segment after the agent's last motion tick, so an agent that ends
    on a weld is priced as complete at the weld's START, not its end. A PACED
    floor's deficit instead inflates its range's own motion segments, so a
    slow-executed primitive IS priced as work here (makespan is invariant to
    the distribution choice). This is the intended objective — refine/score.py
    shares the same rule (pinned by tests). retime()'s makespan still reflects
    the full floored wall time."""
    total = 0.0
    for path in paths:
        moved = (path[1:] - path[:-1]).abs().amax(dim=-1) > 0
        total += float(cumulative[last_active_index(moved)])
    return total


def plan_seconds(plan: TickPlan, cost_models: list[CostModel]) -> tuple[float, float]:
    """(makespan, sum_of_costs) of the floored plan — the cost block
    retime() and plan_cost share."""
    cumulative = cumulative_times(floored_tick_times(plan, cost_models))
    return float(cumulative[-1]), sum_of_costs_seconds(plan.paths, cumulative)


def sum_of_distances(plan: TickPlan, cost_models: list[CostModel]) -> float:
    """Selected path distance summed over all robots (holds contribute zero)."""
    paths = plan.distance_paths or plan.paths
    if len(paths) != len(cost_models):
        raise ValueError("distance paths must align with cost models")
    return sum(model.path_distance(path) for path, model in zip(paths, cost_models))


def weighted_cost(weights: tuple, makespan: float, soc: float, sod: float) -> float:
    """THE cost derivation (one home): w_mk*makespan + w_soc*soc + w_sod*sod."""
    w_mk, w_soc, w_sod = weights
    return w_mk * makespan + w_soc * soc + w_sod * sod


def plan_cost(plan: TickPlan, cost_models: list[CostModel]) -> float:
    """THE plan cost: floored wall times, weighted sum under the global cost
    spec (cost_models share one CostConfig): makespan + sum-of-costs +
    selected sum-of-distances."""
    weights = cost_models[0].config.weights  # already normalized in CostConfig
    makespan, soc = plan_seconds(plan, cost_models)
    sod = sum_of_distances(plan, cost_models) if weights[2] else 0.0
    return weighted_cost(weights, makespan, soc, sod)


def retime(plan: TickPlan, cost_models: list[CostModel], dt: float) -> RetimedPlan:
    paths = plan.paths
    tick_times = floored_tick_times(plan, cost_models)
    cumulative = cumulative_times(tick_times)
    steps = torch.ceil(tick_times / dt - 1e-6).clamp_min(0).to(torch.long)
    tick_index = torch.cat([torch.zeros(1, dtype=torch.long), steps.cumsum(0)])
    replay_cumulative = tick_index.to(torch.float32) * dt
    makespan = float(cumulative[-1])
    sum_of_costs = sum_of_costs_seconds(paths, cumulative)
    config = cost_models[0].config
    # Joint distance is free to report; callback metrics run only when weighted.
    distance = (
        sum_of_distances(plan, cost_models)
        if config.weights[2] or config.distance_metric in joint_metrics else 0.0
    )
    total_cost = weighted_cost(config.weights, makespan, sum_of_costs, distance)

    grid = torch.arange(int(tick_index[-1]) + 1, dtype=torch.float32) * dt
    upper = torch.searchsorted(
        replay_cumulative, grid, right=True
    ).clamp(1, len(cumulative) - 1)
    lower = upper - 1
    span = (replay_cumulative[upper] - replay_cumulative[lower]).clamp_min(1e-9)
    alpha = ((grid - replay_cumulative[lower]) / span).clamp(0.0, 1.0).unsqueeze(-1)
    resampled = []
    for path in paths:
        sampled = path[lower] * (1 - alpha) + path[upper] * alpha
        sampled[tick_index] = path
        resampled.append(sampled)
    return RetimedPlan(
        paths=resampled,
        dt=dt,
        tick_time=cumulative,
        tick_index=tick_index,
        makespan=makespan,
        sum_of_costs=sum_of_costs,
        sum_of_distances=distance,
        distance_metric=(
            "+".join(config.distance_metric)
            if isinstance(config.distance_metric, tuple)
            else config.distance_metric
        ),
        cost=total_cost,
    )
