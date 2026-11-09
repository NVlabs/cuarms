# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Planner reuse: prepare and reset keep what is built, and plan as a fresh planner would."""
from __future__ import annotations

import dataclasses
import time

import numpy as np
import pytest
import torch

import cuarms

FRANKA_START = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def reach(*joint0: float) -> cuarms.Skeleton:
    """Visit configurations that differ from the start in the first joint."""
    actions = []
    for i, q0 in enumerate(joint0):
        q = np.asarray(FRANKA_START, dtype=np.float32)
        q[0] = q0
        actions.append(cuarms.Action(f"reach{i}", ("arm0",), (cuarms.Option({"arm0": q[None]}),)))
    return cuarms.Skeleton(tuple(actions))


def first_paths(planner: cuarms.Planner, skeleton: cuarms.Skeleton) -> dict:
    with planner.solve(skeleton, deadline=time.monotonic() + 10.0, refine_seconds=0.0) as run:
        solution = next(iter(run))
    return {robot: path.tolist() for robot, path in solution.paths.items()}


def cell(*objects: cuarms.Box, post_x: float = 0.45) -> cuarms.Scene:
    """One Franka and a post; `objects` vary between scenes of the cell."""
    return cuarms.Scene(
        robots=(cuarms.Robot("arm0", "franka", (0.0, 0.0, 0.0, 1, 0, 0, 0), FRANKA_START),),
        obstacles=(cuarms.Box("post", (0.04, 0.04, 0.4), (post_x, 0.0, 0.2, 1, 0, 0, 0)),),
        objects=objects,
    )


@cuda
def test_a_reset_planner_plans_a_new_task_as_a_fresh_one():
    scene = cell()
    planner = cuarms.Planner(scene, roadmap_nodes=256)
    first_paths(planner, reach(-1.0, 0.8))
    bases = dict(planner._problems.roadmap_bases)
    planner.reset()
    reused = first_paths(planner, reach(1.2))
    assert planner._problems.roadmap_bases == bases  # not resampled
    assert reused == first_paths(cuarms.Planner(scene, roadmap_nodes=256), reach(1.2))


@cuda
def test_prepare_and_reset_to_another_scene_plan_as_fresh_planners():
    planner = cuarms.Planner(cell(), roadmap_nodes=256)
    planner.prepare()
    assert first_paths(planner, reach(-1.0)) == first_paths(cuarms.Planner(cell(), roadmap_nodes=256), reach(-1.0))
    other = cell(cuarms.Box("cube", (0.04, 0.04, 0.04), (0.0, -0.5, 0.02, 1, 0, 0, 0)))
    solo_worlds = dict(planner._cell.solo_worlds)
    planner.reset(other, seed=3)
    assert planner._cell.solo_worlds == solo_worlds  # kept, not rebuilt
    fresh = cuarms.Planner(other, roadmap_nodes=256, seed=3)
    assert first_paths(planner, reach(1.2)) == first_paths(fresh, reach(1.2))


@cuda
def test_reset_refuses_another_cell():
    planner = cuarms.Planner(cell(), roadmap_nodes=256)
    with pytest.raises(ValueError, match="keeps the robots, obstacles, and collision"):
        planner.reset(cell(post_x=0.6))
    moved = dataclasses.replace(cell(), robots=tuple(
        dataclasses.replace(r, base=(r.base[0] + 0.1, *r.base[1:])) for r in cell().robots))
    with pytest.raises(ValueError, match="keeps the robots, obstacles, and collision"):
        planner.reset(moved)


@cuda
def test_reset_to_new_starts_keeps_the_roadmaps_and_plans_as_a_fresh_planner():
    """Queries from other starts in the same cell reuse its roadmaps (and plan as a fresh one),
    also when another robot's start moves."""
    def pair(start1: tuple) -> cuarms.Scene:
        return cuarms.Scene(robots=(cuarms.Robot("arm0", "franka", (0.0, 0.0, 0.0, 1, 0, 0, 0), FRANKA_START),
                                    cuarms.Robot("arm1", "franka", (0.0, 1.2, 0.0, 1, 0, 0, 0), start1)),
                            obstacles=cell().obstacles)

    planner = cuarms.Planner(pair(FRANKA_START), roadmap_nodes=256)
    first_paths(planner, reach(-1.0))
    bases = dict(planner._problems.roadmap_bases)
    moved = pair((0.6, *FRANKA_START[1:]))
    planner.reset(moved)
    reused = first_paths(planner, reach(1.2))
    assert planner._problems.roadmap_bases == bases  # not resampled
    assert reused["arm1"][0] == pytest.approx([0.6, *FRANKA_START[1:]])
    assert reused == first_paths(cuarms.Planner(moved, roadmap_nodes=256), reach(1.2))
