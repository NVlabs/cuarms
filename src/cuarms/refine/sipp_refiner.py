# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The SIPP refiner: replan one robot at a time against the rest of the team's fixed paths."""
from __future__ import annotations

import random
from typing import Optional

from cuarms.problem import FkFn, Problem
from cuarms.profiling import phase
from cuarms.refine.certify import candidate_ok
from cuarms.refine.loop import (Loop, Step, StepResult, iteration_seed,
                                 run_refiners)
from cuarms.refine.replan import HeuristicCache, replan
from cuarms.refine.score import blame_pick
from cuarms.refine.sit import PairTableCache
from cuarms.refine.stats import RefineStats, plan_cost, refine_enabled
from cuarms.roadmap import ValidityFn
from cuarms.segments import assemble_segments
from cuarms.solve import Result


class SippRefiner:
    """Replan each robot until an accepted plan changes the incumbent."""

    label = "sipp"
    log_stem = "sipp"
    needs_times = True
    eager_moves = ("sipp",)

    def __init__(self, problem: Problem) -> None:
        config = problem.config.refine
        assert not any(spec.in_pair for spec in problem.agents), (
            "the sipp refiner replans ONE robot against a frozen team; a"
            " multi-participant primitive couples robots across that boundary"
            " (a coupled span cannot re-time per robot) — use edit/rebuild"
        )
        assert config.sipp_pick in ("blame", "uniform"), config.sipp_pick
        self.config = config
        self.refiner_seed = config.seed + problem.config.search.seed
        self.rng = random.Random(self.refiner_seed)
        self.cache, self.heuristics = PairTableCache(), HeuristicCache()
        self.replanned = [False] * problem.num_agents  # skip-until-accept flags
        self._last_search = ""

    def header(self) -> dict:
        return {"algo": "sipp", "pick": self.config.sipp_pick}

    def bound_is_certificate(self) -> bool:
        return True

    def exhausted(self, loop: Loop) -> bool:
        return all(self.replanned)

    def on_accept(self, loop: Loop, step: Step, own: bool) -> None:
        self.replanned = [False] * len(self.replanned)
        if step.robot is None:
            for robot in range(len(self.replanned)):
                self.cache.invalidate(robot)
        else:
            self.replanned[step.robot] = own and self._last_search == "completed"
            self.cache.invalidate(step.robot)

    def step(self, loop: Loop) -> StepResult:
        config, incumbent = self.config, loop.incumbent
        problem, state = incumbent.problem, incumbent.state
        sequences, plan = incumbent.sequences, incumbent.plan
        deadline = loop.deadline()
        available = [r for r in range(problem.num_agents) if not self.replanned[r]]
        assert available
        iter_seed = iteration_seed(self.refiner_seed, loop.iteration)
        meta, step, proposed, certified = {}, None, 0, 0
        robot = (available[self.rng.randrange(len(available))]
                 if config.sipp_pick == "uniform"
                 else blame_pick(state.times, available))
        meta["robot"], self.replanned[robot] = robot, True
        segments = replan(problem, robot, sequences, plan, iter_seed, meta,
                          deadline, heuristics=self.heuristics, cache=self.cache)
        self._last_search = meta.get("search", "")
        if segments is not None:
            proposed = 1
            candidate = list(sequences)
            candidate[robot] = segments
            with phase("refine/assemble"):
                new_plan = assemble_segments(problem, candidate)
            if candidate_ok(problem, state.geometry, robot, sequences, candidate,
                            plan, new_plan, meta):
                certified = 1
                with phase("refine/plan_cost"):
                    step = Step(problem=problem, sequences=candidate,
                                plan=new_plan, cost=plan_cost(problem, new_plan),
                                robot=robot)
            elif meta["cert"] == "table_bug":
                print(f"sipp) robot {robot}: certification rejected table-safe rows")
        return StepResult("sipp", step=step, proposed=proposed, certified=certified,
                          meta=meta)


def refine_sipp(problem: Problem, result: Result, fk: Optional[FkFn] = None,
                validity: Optional[list[ValidityFn]] = None,
                run_id: str = "", verbose: bool = True
                ) -> tuple[Result, RefineStats]:
    """Run the SIPP refiner directly."""
    if not refine_enabled(problem.config.refine, result):
        return result, RefineStats()
    return run_refiners(problem, result, [SippRefiner(problem)], fk=fk,
                        validity=validity, run_id=run_id, verbose=verbose)
