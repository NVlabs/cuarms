# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Refinement cost accounting, budgets, and telemetry."""
from __future__ import annotations

import json
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from cuarms.config import RefineConfig
from cuarms.problem import Problem
from cuarms.retime import TickPlan
from cuarms.retime import plan_cost as _plan_cost
from cuarms.solve import Result

# Consecutive fresh solves allowed to miss before a branch gives up.
SOLVE_GIVE_UP = 3


def plan_cost(problem: Problem, plan: TickPlan) -> float:
    """Return the shared weighted plan cost."""
    return _plan_cost(plan, [spec.cost for spec in problem.agents])


def bump(meta: dict, key: str, n: int = 1) -> None:
    """Pipeline counter in the iteration's EventLog meta (where each candidate
    lived or died) — telemetry, not profiling (that is profiling.phase)."""
    meta[key] = meta.get(key, 0) + n


@dataclass
class MoveStats:
    attempts: int = 0
    proposed: int = 0
    certified: int = 0
    improving: int = 0
    accepted: int = 0
    delta_cost: float = 0.0
    seconds: float = 0.0
    attempt_seconds: list = field(default_factory=list)
    accept_gains: list = field(default_factory=list)

    def tally(self, proposed: int, certified: int, accepted: int, seconds: float,
              improving: Optional[int] = None) -> None:
        """Record one refiner attempt."""
        self.attempts += 1
        self.proposed += proposed
        self.certified += certified
        self.improving += accepted if improving is None else improving
        self.seconds += seconds
        self.attempt_seconds.append(seconds)

    def median_attempt_s(self) -> float:
        return statistics.median(self.attempt_seconds) if self.attempt_seconds else 0.0

    def median_gain(self) -> float:
        return statistics.median(self.accept_gains) if self.accept_gains else 0.0

    def as_dict(self) -> dict:
        return {
            "attempts": self.attempts,
            "proposed": self.proposed,
            "certified": self.certified,
            "improving": self.improving,
            "accepted": self.accepted,
            "delta_cost": round(self.delta_cost, 3),
            "seconds": round(self.seconds, 3),
            "median_attempt_s": round(self.median_attempt_s(), 4),
            "median_gain_s": round(self.median_gain(), 4),
        }


@dataclass
class RefineStats:
    """Aggregate refinement telemetry."""

    iterations: int = 0
    initial_cost: float = 0.0
    final_cost: float = 0.0
    seconds: float = 0.0
    # Setup is recorded separately because it is outside the budget.
    setup_seconds: float = 0.0
    # Lower-bound gap and termination reason.
    lower_bound: float = 0.0
    reason: str = ""
    moves: dict = field(default_factory=dict)
    curve: list = field(default_factory=list)
    metric_curve: list = field(default_factory=list)
    makespan_curve: list = field(default_factory=list)
    started_at: float = field(default=0.0, repr=False)

    def as_row(self) -> dict:
        # The ONE eval-row refine serialization — benches must not hand-roll it.
        """Serialize the shared evaluation row."""
        return {
            "initial_cost": round(self.initial_cost, 3),
            "final_cost": round(self.final_cost, 3),
            "iterations": self.iterations,
            "seconds": round(self.seconds, 3),
            "setup_seconds": round(self.setup_seconds, 3),
            "lower_bound": round(self.lower_bound, 3),
            "gap": round(self.final_cost - self.lower_bound, 3),
            "reason": self.reason,
            "curve": [(round(t, 3), round(c, 3)) for t, c in self.curve],
            **(
                {"makespan_curve": [(round(t, 3), round(m, 6))
                                    for t, m in self.makespan_curve]}
                if self.makespan_curve else {}
            ),
            **(
                {"plan_curve": [
                    {"seconds": t, "cost": cost, "makespan": makespan}
                    for (_, cost), (t, makespan) in zip(
                        [(0.0, self.initial_cost), *self.curve],
                        self.makespan_curve, strict=True,
                    )
                ]}
                if self.makespan_curve else {}
            ),
            **(
                {"metric_curve": [(round(t, 3), round(c, 3))
                                  for t, c in self.metric_curve]}
                if self.metric_curve else {}
            ),
            "moves": {label: s.as_dict() for label, s in self.moves.items()},
        }

    def summary(self, label: str = "refine") -> str:
        """Format a compact refinement summary."""
        total = max(self.seconds, 1e-9)
        lines = [
            f"{label}) cost {self.initial_cost:.3f} -> {self.final_cost:.3f}"
            f" ({100.0 * (self.final_cost - self.initial_cost) / max(self.initial_cost, 1e-9):+.1f}%)"
            f" iters={self.iterations} wall={self.seconds:.2f}s"
            f" (+{self.setup_seconds:.2f}s setup)"
            f" gap={self.final_cost - self.lower_bound:.3f}s ({self.reason})"
        ]
        for move_label, s in self.moves.items():
            lines.append(
                f"  {move_label:<9} acc/impr/cert/prop {s.accepted}/{s.improving}"
                f"/{s.certified}/{s.proposed}  share {s.seconds / total:>4.0%}"
                f"  med_attempt {s.median_attempt_s() * 1e3:.1f}ms"
                f"  med_gain {s.median_gain():+.3f}s  total {s.delta_cost:+.3f}s"
            )
        return "\n".join(lines)

    def finish(
        self,
        log: "EventLog",
        run_id: str,
        iterations: int,
        cost: float,
        started: float,
        verbose: bool,
        label: str = "refine",
    ) -> None:
        """Finalize telemetry and close the event log."""
        self.iterations = iterations
        self.final_cost = cost
        self.seconds = time.monotonic() - started
        log.write({"type": "final", "run_id": run_id, **self.as_row()})
        log.close()
        if verbose:
            print(self.summary(label))


def record_accept(
    stats: RefineStats,
    move_stats: MoveStats,
    old_cost: float,
    new_cost: float,
    started: float,
) -> None:
    """Record one accepted step."""
    move_stats.accepted += 1
    move_stats.delta_cost += new_cost - old_cost
    move_stats.accept_gains.append(old_cost - new_cost)
    stats.curve.append((time.monotonic() - started, new_cost))


def iter_record(
    iteration: int,
    started: float,
    move: str,
    proposed: int,
    improving: int,
    certified: int,
    accepted: int,
    cost: float,
    **meta,
) -> dict:
    """Build one iteration event record."""
    return {
        "type": "iter",
        "i": iteration,
        "t": round(time.monotonic() - started, 4),
        "move": move,
        "proposed": proposed,
        "improving": improving,
        "certified": certified,
        "accepted": accepted,
        "cost": round(cost, 4),
        **meta,
    }


def refine_enabled(config: RefineConfig, result: Result) -> bool:
    """Whether the result is eligible for refinement."""
    budgeted = config.budget_seconds > 0 or config.budget_iterations is not None
    return budgeted and result.stats.solved and bool(result.segments)


def budget_left(config: RefineConfig, started: float, iteration: int) -> bool:
    """Check the active refinement budget."""
    if config.budget_iterations is not None:
        return iteration < config.budget_iterations
    return time.monotonic() - started < config.budget_seconds


def solve_time_limit(config: RefineConfig, started: float) -> Optional[float]:
    """Return a solve limit for one refinement attempt."""
    if config.budget_iterations is not None:
        return None
    remaining = config.budget_seconds - (time.monotonic() - started)
    return max(0.1, min(remaining, config.solve_share * config.budget_seconds))


class EventLog:
    """Append-only JSONL refinement log."""

    def __init__(self, path: Optional[Path]) -> None:
        self._handle = None
        if path is not None:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = path.open("a")

    def write(self, record: dict) -> None:
        if self._handle is not None:
            self._handle.write(json.dumps(record) + "\n")
            self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
