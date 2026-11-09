# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Anytime refinement: improve a solved plan while time remains.

`run_refiners` (loop.py) runs the refiners and keeps a candidate only if it lowers the exact
cost. The edit refiner (engine.py, moves/) shortcuts and retimes paths, the batched refiner
(batched.py) shortcuts a population of travel-only plans together, the rebuild refiner
(rebuild.py) re-solves on a small roadmap around the current plan, and the SIPP refiner
(sipp_refiner.py) replans one robot against the others.
"""
from __future__ import annotations

from typing import Optional

from cuarms.config import refine_algorithm_names
from cuarms.problem import FkFn, Problem
from cuarms.profiling import phase, phase_report
from cuarms.refine.engine import refine
from cuarms.refine.loop import make_state
from cuarms.refine.stats import EventLog, MoveStats, RefineStats, plan_cost
from cuarms.roadmap import ValidityFn
from cuarms.solve import Result

__all__ = [
    "refine_algorithm_names",
    "EventLog",
    "MoveStats",
    "RefineStats",
    "make_state",
    "plan_cost",
    "refine",
    "run_refinement",
]


def _build_refiners(
    problem: Problem,
    names: list[str],
    fk: Optional[FkFn],
    validity: Optional[list[ValidityFn]],
    verbose: bool,
):
    """Build the configured refiners for the current incumbent."""
    from cuarms.refine.engine import EditRefiner
    from cuarms.refine.rebuild import RebuildRefiner, rebuild_supported

    if "rebuild" in names and not rebuild_supported(problem, fk, validity, verbose):
        return None
    refiners = []
    for name in names:
        if name == "edit":
            refiners.append(EditRefiner(problem, fk))
        elif name == "sipp":
            from cuarms.refine.sipp_refiner import SippRefiner

            refiners.append(SippRefiner(problem))
        elif name == "rebuild":
            refiners.append(RebuildRefiner(problem, fk, validity))
        elif name == "batched":
            from cuarms.refine.batched import BatchedRefiner

            refiners.append(BatchedRefiner(problem, fk, validity))
        else:
            raise AssertionError(name)
    return refiners


def _refine_mixture(
    problem: Problem,
    result: Result,
    fk: Optional[FkFn],
    validity: Optional[list[ValidityFn]],
    run_id: str,
    verbose: bool,
    curve_metric=None,
) -> tuple[Result, "RefineStats"]:
    """Run the configured refiner mixture."""
    from cuarms.refine.loop import run_refiners
    from cuarms.refine.stats import refine_enabled

    config = problem.config.refine
    if not refine_enabled(config, result):
        return result, RefineStats()
    refiners = _build_refiners(problem, config.algorithm.split("+"), fk,
                               validity, verbose)
    if refiners is None:
        return result, RefineStats()
    return run_refiners(problem, result, refiners, fk=fk, validity=validity,
                        run_id=run_id, verbose=verbose,
                        curve_metric=curve_metric)


def iter_refinement(
    problem: Problem,
    result: Result,
    fk: Optional[FkFn],
    validity: Optional[list[ValidityFn]],
    verbose: bool = False,
):
    """Yield each accepted incumbent of the configured refiner mixture."""
    from cuarms.refine.loop import iter_refiners

    refiners = _build_refiners(problem, problem.config.refine.algorithm.split("+"), fk,
                               validity, verbose)
    if refiners is None:
        return
    yield from iter_refiners(problem, result, refiners, fk=fk, validity=validity, verbose=verbose)


def run_refinement(
    problem: Problem,
    result: Result,
    fk: Optional[FkFn] = None,
    validity: Optional[list[ValidityFn]] = None,
    run_id: str = "",
    verbose: bool = True,
    curve_metric=None,
) -> tuple[Result, RefineStats]:
    """Run refinement, optionally logging an application-priced curve."""
    algorithm = problem.config.refine.algorithm
    if algorithm not in refine_algorithm_names:
        raise NotImplementedError(
            f"refine.algorithm={algorithm!r}: supported = "
            f"{' | '.join(refine_algorithm_names)}"
        )
    with phase("refine"):
        refined = _refine_mixture(
            problem, result, fk, validity, run_id, verbose,
            curve_metric=curve_metric,
        )
    if verbose:
        print(f"refine timing) {phase_report()}")
    return refined
