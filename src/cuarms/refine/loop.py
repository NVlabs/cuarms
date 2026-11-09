# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The refinement loop shared by every refiner.

Refiners propose candidate plans. The loop prices each with the exact cost, accepts it only
if strictly cheaper, swaps the incumbent, and stops on the time budget, a proven optimum, or
when no refiner has anything left to try. It also records the shared telemetry.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Protocol

from cuarms.config import RefineConfig
from cuarms.overlap import warm as warm_overlap
from cuarms.problem import FkFn, Problem
from cuarms.profiling import phase
from cuarms.refine.geometry import build_plan_geometry, replace_robot_geometry
from cuarms.refine.score import cost_lower_bound, plan_times
from cuarms.refine.state import RefineState
from cuarms.refine.stats import (EventLog, MoveStats, RefineStats,
                                  budget_left, iter_record, plan_cost,
                                  record_accept, refine_enabled)
from cuarms.retime import TickPlan, plan_seconds
from cuarms.roadmap import ValidityFn
from cuarms.segments import Segment
from cuarms.solve import Result, SolveStats


def make_state(
    problem: Problem,
    sequences: list[list[Segment]],
    plan: TickPlan,
    fk: Optional[FkFn] = None,
    validity: Optional[list[ValidityFn]] = None,
) -> RefineState:
    """Build the incumbent caches used by proposal refiners."""
    return RefineState(
        problem=problem,
        sequences=sequences,
        plan=plan,
        geometry=build_plan_geometry(problem, sequences, plan),
        times=plan_times(problem, sequences, plan),
        fk=fk,
        validity=validity,
    )


def _replace_state(
    previous: RefineState,
    problem: Problem,
    sequences: list[list[Segment]],
    plan: TickPlan,
    robot: int,
) -> RefineState:
    """Build fresh state after changing exactly one robot sequence."""
    assert previous.geometry is not None
    return RefineState(
        problem=problem,
        sequences=sequences,
        plan=plan,
        geometry=replace_robot_geometry(
            problem, previous.geometry, robot, sequences[robot], plan
        ),
        times=plan_times(problem, sequences, plan),
        fk=previous.fk,
        validity=previous.validity,
    )


@dataclass
class Step:
    """One refiner-produced candidate"""

    problem: Problem
    sequences: list[list[Segment]]
    plan: TickPlan
    cost: float # must be computed from plan_cost(problem, plan)
    robot: Optional[int] = None
    rounds: Optional[list] = None
    solve_stats: Optional[SolveStats] = None
    # The changed robots when several were edited at once (robot is None
    # then); refiners use it for granular cache invalidation.
    robots: Optional[frozenset] = None


@dataclass
class StepResult:
    """One refiner iteration's outcome. move='' = nothing was attempted (no
    tally, no iter_record); improving=None mirrors accepted (strict-accept
    refiners); the edit refiner passes its analytic count explicitly."""

    move: str
    step: Optional[Step] = None
    proposed: int = 0
    certified: int = 0
    improving: Optional[int] = None
    meta: dict = field(default_factory=dict)
    exhausted: bool = False


class Refiner(Protocol):
    """Interface implemented by each refiner."""

    label: str  # stats.finish summary label (refine/rebuild/sipp)
    log_stem: str  # EventLog filename stem when run_id is empty
    needs_times: bool  # deep incumbent state (geometry + times) vs bare
    # Registered before iteration 1 so zero-iteration runs keep the schema.
    eager_moves: tuple

    def header(self) -> dict: ...
    def step(self, loop: "Loop") -> StepResult: ...
    def on_accept(self, loop: "Loop", step: Step, own: bool) -> None: ...
    def exhausted(self, loop: "Loop") -> bool: ...
    def bound_is_certificate(self) -> bool: ...


@dataclass
class Incumbent:
    """The current plan, provenance, and derived caches."""

    problem: Problem
    sequences: list[list[Segment]]
    plan: TickPlan
    rounds: list
    solve_stats: SolveStats
    cost: float
    fk: Optional[FkFn] = None
    validity: Optional[list[ValidityFn]] = None
    needs_times: bool = True
    state: RefineState = field(init=False)

    def __post_init__(self) -> None:
        self.state = self._build_state()

    def _build_state(self) -> RefineState:
        if not self.needs_times:
            return RefineState(problem=self.problem, sequences=self.sequences,
                               plan=self.plan, fk=self.fk, validity=self.validity)
        return make_state(self.problem, self.sequences, self.plan, self.fk,
                          self.validity)

    def makespan(self) -> float:
        if self.state.times is not None:
            return self.state.times.makespan
        return plan_seconds(self.plan, [spec.cost for spec in self.problem.agents])[0]

    def _can_replace_robot_geometry(
        self, step: Step, previous: RefineState, promoted: Problem
    ) -> bool:
        """Whether an accepted step changed only one robot's geometry."""
        robot = step.robot
        return (
            self.needs_times
            and previous.geometry is not None
            and robot is not None
            and 0 <= robot < len(self.sequences)
            # A pair participant's shared volume is co-owned: full rebuild.
            and not promoted.agents[robot].in_pair
            and step.problem is self.problem
            and len(step.sequences) == len(self.sequences)
            and all(
                new is old
                for i, (new, old) in enumerate(zip(step.sequences, self.sequences))
                if i != robot
            )
            and len(step.plan.paths) == len(self.sequences)
            and {int(path.shape[0]) for path in step.plan.paths}
            == {previous.geometry.ticks}
            and promoted is previous.problem
        )

    def commit(self, step: Step) -> None:
        robot = step.robot
        previous = self.state
        if step.problem is not self.problem:
            assert all(
                new.cost is old.cost
                for new, old in zip(step.problem.agents, self.problem.agents)
            ), "problem swap changed the cost model under the plan_cost gate"
        promoted = step.problem
        replace_geometry = self._can_replace_robot_geometry(
            step, previous, promoted
        )
        self.problem = promoted
        self.sequences, self.plan, self.cost = step.sequences, step.plan, step.cost
        if step.rounds is not None:
            self.rounds = step.rounds
        if step.solve_stats is not None:
            self.solve_stats = step.solve_stats
        with phase("refine/make_state"):
            label = (
                "refine/make_state:robot"
                if replace_geometry else "refine/make_state:full"
            )
            with phase(label):
                self.state = (
                    _replace_state(previous, self.problem, self.sequences,
                                   self.plan, robot)
                    if replace_geometry
                    else self._build_state()
                )


def iteration_seed(refiner_seed: int, iteration: int) -> int:
    """Disjoint per-row seed streams: plain refiner_seed + iteration would
    give adjacent rows shifted-by-one copies of one cascade."""
    return refiner_seed * 1_000_003 + iteration


@dataclass
class Loop:
    """State shared by all refiners."""

    config: RefineConfig
    stats: RefineStats
    log: EventLog
    incumbent: Incumbent
    started: float
    iteration: int = 0

    def deadline(self) -> Optional[float]:
        """Return the wall deadline, or None in iteration mode."""
        if self.config.budget_iterations is not None:
            return None
        return self.started + self.config.budget_seconds


class Scheduler:
    """Meta-Algorithm for selecting different refiner
    Currrently uses round-robin strategy to draw refiners"""

    def __init__(self, refiners: list[Refiner]) -> None:
        self.refiners = refiners
        self.parked = [False] * len(refiners)
        self._next = 0

    def park(self, refiner: Refiner) -> None:
        self.parked[self.refiners.index(refiner)] = True

    def revive(self) -> None:
        self.parked = [False] * len(self.refiners)

    def all_parked(self) -> bool:
        return all(self.parked)

    def draw(self, loop: Loop) -> Optional[Refiner]:
        """Return the next runnable refiner."""
        live = [i for i, refiner in enumerate(self.refiners)
                if not self.parked[i] and not refiner.exhausted(loop)]
        if not live:
            return None
        for offset in range(len(self.refiners)):
            at = (self._next + offset) % len(self.refiners)
            if at in live:
                self._next = at + 1
                return self.refiners[at]
        return None


def _gate(step: Optional[Step], incumbent: Incumbent) -> int:
    """Apply the single strict cost gate."""
    if step is None:
        return 0
    return int(step.cost < incumbent.cost)


def run_refiners(
    problem: Problem,
    result: Result,
    refiners: list[Refiner],
    fk: Optional[FkFn] = None,
    validity: Optional[list[ValidityFn]] = None,
    run_id: str = "",
    verbose: bool = True,
    curve_metric=None,
) -> tuple[Result, RefineStats]:
    """Run refiners without mutating the input result."""
    steps = iter_refiners(problem, result, refiners, fk, validity, run_id, verbose, curve_metric)
    while True:
        try:
            next(steps)
        except StopIteration as done:
            return done.value


def iter_refiners(
    problem: Problem,
    result: Result,
    refiners: list[Refiner],
    fk: Optional[FkFn] = None,
    validity: Optional[list[ValidityFn]] = None,
    run_id: str = "",
    verbose: bool = True,
    curve_metric=None,
):
    """Yield each accepted incumbent; return (refined, stats) when the budget ends."""

    config = problem.config.refine
    stats = RefineStats()
    if not refine_enabled(config, result):
        return result, stats
    warm_overlap(
        problem.agents[0].spheres.device,
        "rebuild" in config.algorithm or any(r.label == "rebuild" for r in refiners),
    )

    single = refiners[0] if len(refiners) == 1 else None
    label = single.label if single else f"refine({config.algorithm})"
    cost = plan_cost(problem, result.plan)
    stats.initial_cost = stats.final_cost = cost
    
    # log header
    header: dict = {}
    for refiner in refiners:
        header.update(refiner.header())
        for move in refiner.eager_moves:
            stats.moves.setdefault(move, MoveStats())
    # Write the header before cache construction so setup failures are logged.
    stem = single.log_stem if single else config.algorithm
    log = EventLog(Path(config.log_dir) / f"{run_id or stem}.jsonl"
                   if config.log_dir else None)
    # Header BEFORE the expensive incumbent cache build: a run dying in
    # build_plan_geometry still leaves an identifiable log.
    log.write({"type": "header", "run_id": run_id, "initial_cost": round(cost, 4),
               **header})
    setup_t0 = time.monotonic()
    
    # start state
    incumbent = Incumbent(
        problem=problem, sequences=[list(seq) for seq in result.segments],
        plan=result.plan, rounds=result.rounds, solve_stats=result.stats,
        cost=cost, fk=fk, validity=validity,
        needs_times=any(refiner.needs_times for refiner in refiners),
    )
    started = time.monotonic()
    stats.started_at = started
    stats.setup_seconds = started - setup_t0
    stats.makespan_curve.append((0.0, incumbent.makespan()))
    if curve_metric is not None:
        stats.metric_curve.append((0.0, float(curve_metric(incumbent.plan.paths))))
    # Stop when the relaxed lower bound is reached.
    stats.lower_bound = cost_lower_bound(problem, incumbent.plan)
    loop = Loop(config=config, stats=stats, log=log, incumbent=incumbent,
                started=started)
    
    
    scheduler = Scheduler(refiners)
    stats.reason = "budget"
    while budget_left(config, started, loop.iteration):
        if incumbent.cost <= stats.lower_bound + 1e-6 and all(
                refiner.bound_is_certificate() for refiner in refiners):
            stats.reason = "optimal"
            break
        refiner = scheduler.draw(loop)  # pre-draw vetoes fire pre-increment
        if refiner is None:
            stats.reason = "exhausted"
            break
        
        loop.iteration += 1
        assert incumbent.state.problem is incumbent.problem
        t0 = time.monotonic()
        res = refiner.step(loop)
        if res.exhausted:
            if res.move:
                stats.moves.setdefault(res.move, MoveStats()).tally(
                    res.proposed, res.certified, 0, time.monotonic() - t0,
                    improving=res.improving,
                )
            scheduler.park(refiner)
            if scheduler.all_parked():
                stats.reason = "exhausted"
                break
            continue
        move_stats = stats.moves.setdefault(res.move, MoveStats())
        accepted = _gate(res.step, incumbent)
        if accepted:
            record_accept(stats, move_stats, incumbent.cost, res.step.cost, started)
            incumbent.commit(res.step)
            stats.makespan_curve.append(
                (time.monotonic() - started, incumbent.makespan())
            )
            if curve_metric is not None:
                stats.metric_curve.append(
                    (time.monotonic() - started,
                     float(curve_metric(incumbent.plan.paths)))
                )
            scheduler.revive()  # a parked refiner's dead-end was scoped to the OLD incumbent
            for peer in refiners:  # every refiner invalidates its cross-refiner caches
                peer.on_accept(loop, res.step, own=peer is refiner)
            yield Result(rounds=incumbent.rounds, plan=incumbent.plan,
                           stats=incumbent.solve_stats, segments=incumbent.sequences,
                           problem=incumbent.problem)
        move_stats.tally(res.proposed, res.certified, accepted,
                         time.monotonic() - t0, improving=res.improving)
        log.write(
            iter_record(
                loop.iteration, started, res.move,
                proposed=res.proposed,
                improving=accepted if res.improving is None else res.improving,
                certified=res.certified, accepted=accepted,
                incumbent_makespan=stats.makespan_curve[-1][1],
                cost=incumbent.cost, **res.meta,
            )
        )

    stats.finish(log, run_id, loop.iteration, incumbent.cost, started, verbose,
                 label=label)
    refined = Result(
        rounds=incumbent.rounds,
        plan=incumbent.plan,
        stats=incumbent.solve_stats,
        segments=incumbent.sequences,
        problem=incumbent.problem,
    )
    return refined, stats
