# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Skeleton compilation on a kinematic stub (CPU): a robot's configuration is its tool pose."""
from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cuarms
from cuarms.api import _compile
from cuarms.api._compile import SkeletonError, compile_skeleton
from cuarms.config import PreflightConfig

IDENTITY = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
TABLE = cuarms.Box("table", (2.0, 2.0, 0.02), (0.0, 0.0, -0.01, 1, 0, 0, 0))


class PoseWorld:
    """Seven 'joints' that are the tool pose (x, y, z, qw, qx, qy, qz)."""

    def __init__(self, robots: int) -> None:
        self.arms = [f"arm{i}" for i in range(robots)]

    def get_arm_joints(self, arm):
        return [f"{arm}_{i}" for i in range(7)]

    def get_tool_link(self, arm):
        return f"{arm}_tool"

    def get_object(self, obj):
        return SimpleNamespace(spheres_tensor=torch.tensor([[0.0, 0.0, 0.0, 0.05]]))


@pytest.fixture(autouse=True)
def pose_fk(monkeypatch):
    monkeypatch.setattr(_compile, "arm_fk", lambda world, arm: lambda q: (torch.zeros(len(q), 1, 4), q.float()))


def at(x, y, z):
    return np.array([x, y, z, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def scene(robots: int, *cubes) -> cuarms.Scene:
    return cuarms.Scene(
        robots=tuple(cuarms.Robot(f"a{i}", "franka", IDENTITY, tuple(at(0, i, 1))) for i in range(robots)),
        obstacles=(TABLE,),
        objects=tuple(cuarms.Box(name, (0.1, 0.1, 0.1), tuple(at(x, 0, 0.05))) for name, x in cubes))


def compile_(world_scene: cuarms.Scene, *actions, **skeleton):
    world = PoseWorld(len(world_scene.robots))
    return compile_skeleton(world, world_scene, cuarms.Skeleton(tuple(actions), **skeleton), tick_step=0.05,
                            atol=PreflightConfig.q_trace_atol)


def pick(robot, obj, x, id_=None):
    return cuarms.Action(id_ or f"pick_{obj}", (robot,), (cuarms.Option({robot: np.stack([at(x, 0, 0.05)])}, 0),),
                         cuarms.Grasp(obj, robot, IDENTITY))


def test_a_pair_chain_runs_as_one_unit_and_before_waits_at_its_lift():
    """A third robot's action listed between a lift and its carry, and ordered before the carry."""
    lift = cuarms.Action("lift", ("a0", "a1"), (cuarms.Option(
        {r: np.stack([at(0, 0, 0.05), at(0, 0, 0.2)]) for r in ("a0", "a1")}, 0),), cuarms.Grasp("cube", "a0", IDENTITY))
    wait = cuarms.Action("wait", ("a2",), (cuarms.Option({"a2": at(0, 2, 1)}),))
    carry = cuarms.Action("carry", ("a0", "a1"), (cuarms.Option(
        {r: np.stack([at(0, 0, 0.2), at(0.3, 0, 0.2)]) for r in ("a0", "a1")}),))
    down = cuarms.Action("down", ("a0", "a1"), (cuarms.Option(
        {r: np.stack([at(0.3, 0, 0.2), at(0.3, 0, 0.05)]) for r in ("a0", "a1")}, 1),), cuarms.Release("cube", "a0"))
    compiled = compile_(scene(3, ("cube", 0.0)), lift, wait, carry, down, before=(("wait", "carry"),))
    ops = {op.action.id: op for op in compiled.ops}
    assert [op.action.id for op in compiled.ops] == ["wait", "lift", "carry", "down"]
    assert ops["carry"].chained and ops["down"].chained
    assert ops["wait"].index in ops["lift"].requires and not ops["carry"].requires


def test_a_handover_receiver_must_have_a_free_hand():
    give = cuarms.Action("give", ("a0",), (cuarms.Option({"a0": np.stack([at(0, 0, 0.3), at(0, 0, 0.5)])}, 0),),
                         cuarms.Release("c0", "a0"))
    take = cuarms.Action("take", ("a1",), (cuarms.Option({"a1": np.stack([at(0, 0, 0.3)])}, 0),),
                         cuarms.Grasp("c0", "a1", IDENTITY))
    with pytest.raises(SkeletonError, match="a1 already holds c1"):
        compile_(scene(2, ("c0", 0.0), ("c1", 0.5)), pick("a0", "c0", 0.0), pick("a1", "c1", 0.5), give, take,
                 exchanges=(("take", "give"),))


def test_a_move_while_holding_carries_the_object():
    move = cuarms.Action("move", ("a0",), (cuarms.Option({"a0": np.stack([at(0, 0, 0.05), at(0, 0, 0.3)])}),))
    compiled = compile_(scene(1, ("cube", 0.0)), pick("a0", "cube", 0.0), move)
    (dwell,) = [op for op in compiled.ops if op.kind == "dwell"]
    assert dwell.obj == "cube" and torch.equal(dwell.grasp, torch.tensor(IDENTITY))


def test_a_released_object_stays_where_it_is_released():
    """Released over nothing, an object stays there, touching nothing."""
    bricks = cuarms.Scene(robots=scene(1).robots, obstacles=(TABLE,),
                          objects=(cuarms.Box("brick", (0.1, 0.1, 0.1), tuple(at(0, 0, 0.05))),))
    raised = cuarms.Action("raise", ("a0",), (cuarms.Option({"a0": np.stack([at(0, 0, 0.05), at(0, 0, 0.5)])}, 1),),
                           cuarms.Release("brick", "a0"))
    compiled = compile_(bricks, pick("a0", "brick", 0), raised)
    assert [op.contacts for op in compiled.ops] == [("table",), ()]


def test_an_action_that_begins_where_its_robot_stopped_holds_it_there():
    """A support released after another robot's work: the release begins where the support
    ended, so it is chained to it (the robot holds still in between) and keeps its own `before`
    requirement. A release elsewhere, or after a support with options ending apart, is free."""
    two = scene(2)
    support = cuarms.Action("support", ("a0",), (cuarms.Option({"a0": np.stack([at(0.2, 0, 0.3), at(0.2, 0, 0.2)])}),))
    work = cuarms.Action("work", ("a1",), (cuarms.Option({"a1": np.stack([at(0.5, 1, 0.3), at(0.5, 1, 0.2)])}),))
    release = cuarms.Action("release", ("a0",), (cuarms.Option({"a0": np.stack([at(0.2, 0, 0.2), at(0.2, 0, 0.3)])}),))
    order = (("support", "work"), ("work", "release"))
    ops = {op.action.id: op for op in compile_(two, support, work, release, before=order).ops}
    assert ops["release"].chained and ops["work"].index in ops["release"].requires
    assert not ops["support"].chained and not ops["support"].requires
    elsewhere = dataclasses.replace(release, options=(cuarms.Option({"a0": np.stack([at(0.3, 0, 0.2), at(0.3, 0, 0.3)])}),))
    two_ends = dataclasses.replace(support, options=support.options + (
        cuarms.Option({"a0": np.stack([at(0.2, 0, 0.3), at(0.3, 0, 0.2)])}),))
    for skeleton in ((support, work, elsewhere), (two_ends, work, release)):
        ops = {op.action.id: op for op in compile_(two, *skeleton, before=order).ops}
        assert not ops["release"].chained
