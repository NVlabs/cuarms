# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Refinement and TPG scheduling for one solved cuArms skeleton.

Refinement shortens the solved paths with certified edits; the optional TPG pass then
keeps each robot's geometry and collision order but schedules every step as early as
its dependencies allow. Each step is kept only if the exact weighted cost improves.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import time

from cuarms.problem import FkFn, Problem
from cuarms.profiling import phase, phase_detail_enabled, phase_report
from cuarms.refine import run_refinement
from cuarms.refine.stats import refine_enabled
from cuarms.retime import plan_seconds, sum_of_distances, weighted_cost
from cuarms.roadmap import ValidityFn
from cuarms.solve import Result
from cuarms.tpg import TemporalPlanGraph, TPGScheduleError


@dataclass(frozen=True)
class PlanMetrics:
    """Exact objective channels for one postprocessing checkpoint."""

    cost: float
    makespan: float
    sum_of_costs: float
    sum_of_distances: float


@dataclass(frozen=True)
class PostprocessStats:
    initial: PlanMetrics
    refined: PlanMetrics
    final: PlanMetrics
    refine: dict | None
    tpg: dict | None
    accepted: bool
    seconds: float
    refine_start_seconds: float | None = None

    def as_row(self) -> dict:
        return asdict(self)


def _metrics(problem: Problem, plan) -> PlanMetrics:
    models = [spec.cost for spec in problem.agents]
    makespan, sum_of_costs = plan_seconds(plan, models)
    weights = models[0].config.weights
    distance = sum_of_distances(plan, models) if weights[2] else 0.0
    return PlanMetrics(
        cost=weighted_cost(weights, makespan, sum_of_costs, distance),
        makespan=makespan,
        sum_of_costs=sum_of_costs,
        sum_of_distances=distance,
    )


def tpg_schedule(problem: Problem, result: Result, validity: list[ValidityFn] | None):
    """Execute the TPG of a solved result: (plan or None, row, graph)."""
    with phase("tpg/build"):
        graph = TemporalPlanGraph.build(problem, result.segments)
    timing = {}
    try:
        with phase("tpg/execute", timing, "execute_seconds"):
            plan = graph.execute()
    except TPGScheduleError as error:
        return None, {"skipped": str(error)}, graph
    static_valid = None
    if validity is not None:
        with phase("tpg/static"):
            static_valid = all(
                bool(check(path).all())
                for check, path in zip(validity, plan.paths, strict=True)
            )
    return plan, {**timing, "static_valid": static_valid}, graph


def postprocess_result(
    problem: Problem,
    result: Result,
    *,
    fk: FkFn | None = None,
    validity: list[ValidityFn] | None = None,
    run_id: str = "",
    verbose: bool = True,
) -> tuple[Result, PostprocessStats]:
    """Refine a solved path, then execute its best accepted TPG schedule."""
    started = time.monotonic()
    if not result.stats.solved:
        raise ValueError("postprocessing needs a solved cuArms result")
    current_problem = problem
    initial = _metrics(current_problem, result.plan)
    current = result
    refine_stats = None
    if refine_enabled(current_problem.config.refine, current):
        if fk is None or validity is None:
            raise ValueError("refinement needs FK and validity callbacks")
        current, refine_stats = run_refinement(
            current_problem,
            current,
            fk=fk,
            validity=validity,
            run_id=run_id,
            verbose=verbose,
        )
        current_problem = current.problem or current_problem
    refined = _metrics(current_problem, current.plan)
    current_metrics = refined

    tpg_row = None
    if current_problem.config.tpg:
        candidate_plan, tpg_row, graph = tpg_schedule(current_problem, current, validity)
        if candidate_plan is None:
            if verbose:
                print(f"tpg) SKIPPED: {tpg_row['skipped']}", flush=True)
        else:
            build_stats = asdict(graph.stats)
            execute_timing = {"execute_seconds": tpg_row["execute_seconds"]}
            candidate_metrics = _metrics(current_problem, candidate_plan)
            candidate_cost = candidate_metrics.cost
            static_valid = tpg_row["static_valid"]
            accepted = (
                static_valid is not False
                and candidate_cost < refined.cost - 1e-9
            )
            tpg_row = {
                **build_stats,
                **execute_timing,
                "candidate_cost": candidate_cost,
                "candidate_makespan": candidate_metrics.makespan,
                "static_valid": static_valid,
                "accepted": accepted,
            }
            if verbose:
                edges = sum(
                    build_stats[key]
                    for key in ("sequence_edges", "collision_edges", "task_edges")
                )
                print(
                    f"tpg) robots={len(graph.paths)} nodes={build_stats['nodes']}"
                    f" edges={edges}"
                    f" [sequence={build_stats['sequence_edges']}"
                    f" collision={build_stats['collision_edges']}"
                    f" task={build_stats['task_edges']}]"
                    f" build={graph.stats.seconds:.3f}s"
                    f" execute={execute_timing['execute_seconds']:.3f}s"
                    f" makespan={refined.makespan:.3f}->{candidate_metrics.makespan:.3f}s"
                    f" cost={refined.cost:.3f}->{candidate_cost:.3f}"
                    f" accepted={'yes' if accepted else 'no'}",
                    flush=True,
                )
            if verbose and phase_detail_enabled():
                print(f"tpg timing) {phase_report()}", flush=True)
            if accepted:
                current = replace(
                    current, plan=candidate_plan, problem=current_problem
                )
                current_metrics = candidate_metrics

    current = replace(current, problem=current_problem)
    accepted = current_metrics.cost <= initial.cost + 1e-9
    if accepted:
        final = current_metrics
    else:
        current = replace(result, problem=problem)
        final = initial
    return current, PostprocessStats(
        initial=initial,
        refined=refined,
        final=final,
        refine=None if refine_stats is None else refine_stats.as_row(),
        tpg=tpg_row,
        accepted=accepted,
        seconds=time.monotonic() - started,
        refine_start_seconds=(
            refine_stats.started_at - started
            if refine_stats is not None and refine_stats.started_at else None
        ),
    )
