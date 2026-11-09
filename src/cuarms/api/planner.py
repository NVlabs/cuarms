# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Anytime multi-arm planning for one scene.

    planner = Planner(scene)
    with planner.solve(skeleton, cost, deadline=time.monotonic() + 5.0) as run:
        for solution in run:      # the first solution, then each improvement
            ...
    run.status, run.best, run.error, run.dead_ends

`deadline` is absolute (time.monotonic()), so repeated calls share one budget.
Search runs until the first solution; refinement uses the rest of the time, or
`refine_seconds` after the first solution.
Leaving the `with` block stops planning. `not_found` means no plan was found
on the sampled roadmaps before the deadline, not that none exists.
"""
from __future__ import annotations

import dataclasses
import re
import time
from typing import Callable, Iterator, Optional

import numpy as np
import torch

from cuarms.skeletons import PreparedPool
from cuarms.config import (
    Config,
    RefineConfig,
    RoadmapConfig,
    SearchConfig,
    SelectConfig,
    TableConfig,
    with_cost_spec,
    with_seed,
)
from cuarms.overlap import warm as warm_overlap
from cuarms.postprocess import tpg_schedule
from cuarms.preflight import PreflightError
from cuarms.refine import iter_refinement
from cuarms.retime import floored_tick_times, cumulative_times, plan_seconds, sum_of_distances, weighted_cost
from cuarms.solve import Result, solve as solve_problem

from cuarms.api._compile import SkeletonError, compile_skeleton
from cuarms.api._problems import CompiledSkeletonProblems, DeadEndError
from cuarms.api.geometry import CellResources, Geometry
from cuarms.api.scene import Collision, Scene, build_solo_world, build_world, set_start
from cuarms.api.skeleton import Cost, DeadEnd, Skeleton
from cuarms.api.solution import Solution

ROADMAP_NODES = 1024  # the one scene-sensitive setting
MAX_HL_NODES = 100_000  # a memory guard on the high-level search; the deadline bounds its time


def canonical_config(roadmap_nodes: int = ROADMAP_NODES, seed: int = 0, scene: Optional[Scene] = None) -> Config:
    """The fixed planner preset every caller shares; its collision table follows the
    scene's `collision` (clearance as the margin, and its swept-volume voxel)."""
    collision = scene.collision if scene is not None else Collision()
    return Config(
        roadmap=RoadmapConfig(num_nodes=roadmap_nodes, knn=20, max_edge_distance=4.0),
        search=SearchConfig(horizon=1, seed=seed, select=SelectConfig(k_top=20, k_per_end=1),
                            max_hl_nodes=MAX_HL_NODES),
        refine=RefineConfig(algorithm="edit", seed=seed),
        table=TableConfig(margin=collision.clearance, swept_voxel=collision.swept_voxel),
        tpg=True,
    )


def explain(message: str) -> str:
    """A planner error with the rule behind it, where the message alone does not say."""
    if "ordering constraints are cyclic" in message:
        message += (". Besides each robot's own order and `before`, an action whose trace passes"
                    " through a resting object must run while that object is elsewhere (before it"
                    " arrives or after it is picked up); change a trace or the order to break the cycle")
    return message


class Run:
    """One solve call: iterate for solutions; use as a context manager."""

    def __init__(self, steps: Callable[["Run"], Iterator[Solution]]) -> None:
        """`steps(run)` yields the solutions and records the status and error on `run`."""
        self._steps = steps(self)
        self.status = "running"
        self.best: Optional[Solution] = None
        self.error: Optional[str] = None
        self.dead_ends: tuple[DeadEnd, ...] = ()  # why an "invalid" skeleton cannot be planned

    def __iter__(self):
        for solution in self._steps:
            if self.best is None or solution.cost < self.best.cost:
                self.best = solution  # the lowest cost so far; the stream need not be monotone
            yield solution

    def __enter__(self) -> "Run":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self._steps.close()
        if self.status == "running":
            self.status = "cancelled"
        torch.cuda.empty_cache()


class Planner:
    """Plans skeletons in one scene, reusing its roadmaps across calls. reset() starts a new task,
    or a new scene in the same cell, keeping what is already built; prepare() builds it now."""

    def __init__(self, scene: Scene, *, roadmap_nodes: int = ROADMAP_NODES, seed: int = 0,
                 config: Optional[Config] = None) -> None:
        """`config`: a full planner Config in place of the canonical preset."""
        self.scene = scene
        self.config = config if config is not None else canonical_config(roadmap_nodes, seed, scene)
        self.world = build_world(scene)
        self._cell = CellResources()
        self._new_task({})
        warm_overlap(self.world.device)

    def prepare(self) -> None:
        """Build now what the first solves would build on demand: each robot's isolated world,
        its IK and Cartesian-path solvers (CUDA graphs captured), and the sampled roadmaps.
        Optional; call it before timing a solve."""
        for robot in self.scene.robots:
            start = np.asarray(robot.start, dtype=np.float32)
            tool = self.geometry.fk(robot.id, start)[0][0]
            self.geometry.ik(robot.id, tool, n=1)
            self.geometry.cartesian_path(robot.id, start, [tool])
        self._problems.sample_roadmaps()

    def reset(self, scene: Optional[Scene] = None, *, seed: Optional[int] = None) -> None:
        """Start a new task: forget the skeletons solved so far and the roadmap nodes they added.
        `scene`: a new instance of the same cell (Scene.same_cell). `seed`: sample the roadmaps
        with this seed. reset keeps each robot's collision world and its IK and motion solvers,
        which depend only on the cell; it also keeps the sampled roadmaps when neither the
        objects nor the seed change, since a new Planner would sample the same ones."""
        roadmap_bases = self._problems.roadmap_bases
        if scene is not None and scene != self.scene:
            if not scene.same_cell(self.scene):
                raise ValueError("reset(scene) keeps the robots, obstacles, and collision of the planner's "
                                 "scene; plan another cell with a new Planner")
            if scene.objects != self.scene.objects:
                self.world, roadmap_bases = build_world(scene), {}
            else:
                set_start(self.world, scene.robots)
            self.scene = scene
            self.__dict__.pop("_geometry", None)
        if seed is not None and seed != self.config.search.seed:
            self.config, roadmap_bases = with_seed(self.config, seed), {}
        self._new_task(roadmap_bases)

    def _new_task(self, roadmap_bases: dict) -> None:
        self._skeletons: list = []
        self._problems = CompiledSkeletonProblems(
            self.world, self.config,
            PreparedPool(lambda: len(self._skeletons),
                         lambda indices: {i: self._skeletons[i] for i in indices}),
            lambda index: build_solo_world(self.scene, index),
            self._cell.solo_worlds, roadmap_bases, scene=self.scene,
        )

    @property
    def geometry(self):
        """FK, IK, Cartesian paths, and collision checks in this scene (see cuarms.api.geometry)."""
        if not hasattr(self, "_geometry"):
            self._geometry = Geometry(self.scene, world=self.world, cell=self._cell)
        return self._geometry

    def solve(self, skeleton: Skeleton, cost: Cost = Cost(), *, deadline: float,
              refine_seconds: Optional[float] = None) -> Run:
        """`refine_seconds`: stop refining this long after the first solution (default: at `deadline`)."""
        return Run(lambda run: self._steps(run, skeleton, cost, deadline, refine_seconds))

    def _cost_config(self, cost: Cost) -> Config:
        return with_cost_spec(self.config, (cost.makespan, cost.completion, cost.distance), cost.metric)

    def _steps(self, run: Run, skeleton: Skeleton, cost: Cost, deadline: float, refine_seconds: Optional[float]):
        started = time.monotonic()
        config = self._cost_config(cost)
        try:
            self._skeletons.append(compile_skeleton(
                self.world, self.scene, skeleton, config.roadmap.tick_step, config.preflight.q_trace_atol))
            index = len(self._skeletons) - 1
            self._problems.config = config
            problem, fk, statics = self._problems.build(index)  # the first build samples the roadmaps
            problem = dataclasses.replace(problem, config=dataclasses.replace(
                problem.config, search=dataclasses.replace(
                    problem.config.search, time_limit=max(0.0, deadline - time.monotonic()))))
        except SkeletonError as error:
            run.status, run.error = "invalid", str(error)
            return
        except PreflightError as error:
            run.status, run.error = "invalid", self._named(str(error), index)
            if isinstance(error, DeadEndError):
                run.dead_ends = error.dead_ends
            return
        try:
            result = solve_problem(problem, fk_spheres=fk, verbose=False)
        except PreflightError as error:
            run.status, run.error = "invalid", self._named(str(error), index)
            return
        if not result.stats.solved:
            run.status = "not_found"
            run.error = f"search ended: {result.stats.termination}"
            return
        names = {op.index: op.action.id for op in self._skeletons[index].ops}
        # The first plan and the final one are TPG-scheduled (config.tpg) where that lowers their
        # cost; refined plans stream out as refinement times them.
        final = (problem, result)
        yield self._solution(problem, result, names, started, tpg=problem.config.tpg)
        if refine_seconds is not None:
            deadline = min(deadline, time.monotonic() + refine_seconds)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            run.status = "deadline"
        else:
            problem = dataclasses.replace(problem, config=dataclasses.replace(
                problem.config, refine=dataclasses.replace(problem.config.refine,
                                                           budget_seconds=remaining)))
            for refined in iter_refinement(problem, result, fk, statics):
                final = (refined.problem or problem, refined)
                yield self._solution(*final, names, started, tpg=False)
            run.status = "deadline" if time.monotonic() >= deadline else "converged"
        if problem.config.tpg:
            scheduled = self._solution(*final, names, started, tpg=True)
            if scheduled.cost < run.best.cost - 1e-9:
                yield scheduled

    def _named(self, message: str, index: int) -> str:
        """Replace internal op numbers in a planner message with action ids."""
        names = {op.index: op.action.id for op in self._skeletons[index].ops}
        name = lambda m: names.get(int(m.group(0)), m.group(0))  # noqa: E731
        message = re.sub(r"(?<=\bop )\d+", name, message)
        message = re.sub(r"\[ops: [\d, ]+\]", lambda m: re.sub(r"\d+", name, m.group(0)), message)
        return explain(re.sub(r"\(\d+( -> \d+)+\)", lambda m: re.sub(r"\d+", name, m.group(0)), message))

    def _solution(self, problem, result: Result, names, started, tpg: bool) -> Solution:
        """The plan of `result`, or its TPG schedule where that costs less (`tpg`; it re-times
        the same paths, so their fixed-scene validity is unchanged)."""
        plan = result.plan
        metrics = _metrics(problem, plan)
        candidate = None
        if tpg:
            try:
                candidate, _row, _graph = tpg_schedule(problem, result, None)
            except NotImplementedError:  # TPG lacks pair and exchange actions; keep the timed plan
                candidate = None
            if candidate is not None:
                scheduled = _metrics(problem, candidate)
                if _cost(problem, scheduled) < _cost(problem, metrics) - 1e-9:
                    plan, metrics = candidate, scheduled
        models = [spec.cost for spec in problem.agents]
        times = cumulative_times(floored_tick_times(plan, models)).cpu().numpy()
        robots = [r.id for r in self.scene.robots]
        chosen, completed = {}, {}
        for agent, sequence in enumerate(result.segments):
            for segment in sequence:
                prim = getattr(segment, "prim", None)
                if prim is None:
                    continue
                spec_stage = next(i for i, s in enumerate(problem.agents[agent].stages) if s.op == prim.op)
                options = problem.agents[agent].stages[spec_stage].manips
                chosen[names[prim.op]] = next(i for i, p in enumerate(options) if p is prim)
                tick = plan.stage_completion_ticks.get((agent, spec_stage))
                if tick is not None:
                    completed[names[prim.op]] = float(times[tick])
        events = []
        for tick, agent, event in plan.events:
            if event.kind not in ("attach", "detach"):
                continue
            kind = "grasp" if event.kind == "attach" else "release"
            hands = [(robots[agent], event.payload.get("ee_T_obj"))]
            hands += list(event.payload.get("partners", ()))  # the other hands of a carry
            for robot, grasp in hands:
                events.append({"time": float(times[tick]), "robot": robot, "kind": kind,
                               "obj": event.payload["obj"],
                               **({"ee_T_obj": list(grasp)} if kind == "grasp" else {})})
        makespan, completion, distance = metrics
        return Solution(
            times=times,
            paths={r: p.cpu().numpy() for r, p in zip(robots, plan.paths, strict=True)},
            completed_at=completed, events=events, chosen_option=chosen,
            makespan=makespan, cost=_cost(problem, metrics), elapsed=time.monotonic() - started,
            completion=completion, distance=distance,
        )


def _metrics(problem, plan) -> tuple[float, float, float]:
    """(makespan, sum of completion times, summed path length) of a timed plan."""
    models = [spec.cost for spec in problem.agents]
    makespan, completion = plan_seconds(plan, models)
    return makespan, completion, sum_of_distances(plan, models)


def _cost(problem, metrics: tuple[float, float, float]) -> float:
    return weighted_cost(problem.agents[0].cost.config.weights, *metrics)
