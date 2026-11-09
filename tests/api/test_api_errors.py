# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The API rejects malformed input where it is written, with messages that say what to do.

Each case comes from an agent session that hit the problem late or got a cryptic error.
"""
from __future__ import annotations

import time

import numpy as np
import pytest
import torch

import cuarms
from cuarms.api.planner import Run, explain

FRANKA_START = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)
IDENTITY = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_effect_tick_without_an_effect_says_to_drop_it():
    with pytest.raises(ValueError, match="no effect .*drop effect_tick"):
        cuarms.Action("move", ("arm0",), (cuarms.Option({"arm0": np.zeros((3, 7))}, effect_tick=1),))


def test_an_effect_without_effect_tick_says_which_row_is_missing():
    with pytest.raises(ValueError, match="need effect_tick, the trace row where the Grasp happens"):
        cuarms.Action("pick", ("arm0",), (cuarms.Option({"arm0": np.zeros((3, 7))}),),
                      cuarms.Grasp("cube", "arm0", IDENTITY))


def test_effect_tick_must_be_a_row_of_the_trace():
    with pytest.raises(ValueError, match="outside the trace's 3 rows"):
        cuarms.Option({"arm0": np.zeros((3, 7))}, effect_tick=3)


def test_a_single_configuration_is_a_one_row_trace():
    option = cuarms.Option({"arm0": np.zeros(7)})
    assert option.trace["arm0"].shape == (1, 7)
    with pytest.raises(ValueError, match=r"\[T, dof\]"):
        cuarms.Option({"arm0": np.zeros((2, 3, 7))})


def test_grasp_poses_are_seven_numbers_with_a_unit_quaternion():
    with pytest.raises(ValueError, match=r"must be a pose \(x, y, z, qw, qx, qy, qz\), not an array of shape \(4, 4\)"):
        cuarms.Grasp("cube", "arm0", np.eye(4))
    with pytest.raises(ValueError, match="not unit length"):
        cuarms.Grasp("cube", "arm0", (0, 0, 0, 1, 1, 0, 0))
    assert cuarms.Grasp("cube", "arm0", np.array(IDENTITY)).ee_T_obj == IDENTITY


def test_run_best_is_the_lowest_cost_solution_not_the_last():
    def solution(cost):
        return cuarms.Solution(np.zeros(1), {}, {}, [], {}, makespan=cost, cost=cost, elapsed=0.0)

    run = Run(lambda run: iter([solution(3.0), solution(2.0), solution(2.5)]))
    assert [s.cost for s in run] == [3.0, 2.0, 2.5]
    assert run.best.cost == 2.0


def test_ordering_cycles_explain_the_implicit_rule():
    message = explain("ordering constraints are cyclic around op pick_a (pick_a -> place_b -> pick_a)")
    assert "passes through a resting object" in message


@pytest.fixture(scope="module")
def scene():
    return cuarms.Scene(
        robots=(cuarms.Robot("arm0", "franka", (0.0, 0.0, 0.0, 1, 0, 0, 0), FRANKA_START),),
        obstacles=(cuarms.Box("table", (0.6, 0.6, 0.04), (0.5, 0.0, -0.02, 1, 0, 0, 0)),),
    )


@cuda
def test_geometry_stands_alone_and_validates_poses(scene):
    geo = cuarms.Geometry(scene)
    low, high, velocity = geo.limits("arm0")
    assert low.shape == high.shape == velocity.shape == (7,) and (velocity > 0).all()
    tool = geo.fk("arm0", FRANKA_START)[0][0]
    assert isinstance(geo.ik("arm0", tool, n=2), list)
    with pytest.raises(ValueError, match="ik pose must be a pose"):
        geo.ik("arm0", tool[:3])
    with pytest.raises(ValueError, match="cartesian_path pose 0 must be a pose"):
        geo.cartesian_path("arm0", np.asarray(FRANKA_START), [tool[:3]])


def test_dead_ends_carry_their_steps_and_name_them():
    from cuarms.api._problems import DeadEndError

    error = DeadEndError((cuarms.DeadEnd("a0", "t2", "t1"), cuarms.DeadEnd("a1", None, None)))
    assert [(d.robot, d.action, d.after) for d in error.dead_ends] == [("a0", "t2", "t1"), ("a1", None, None)]
    assert str(error).startswith("a0 cannot reach t2 from the end of t1; "
                                 "a1 cannot reach its final configuration from its start configuration: ")


@cuda
def test_trace_clear_catches_collisions_between_rows():
    """Rows on either side of a post are clear; swinging between them is not."""
    geo = cuarms.Geometry(cuarms.Scene(
        robots=(cuarms.Robot("arm0", "franka", (0.0, 0.0, 0.0, 1, 0, 0, 0), FRANKA_START),),
        obstacles=(cuarms.Box("post", (0.04, 0.04, 0.6), (0.3, 0.0, 0.3, 1, 0, 0, 0)),),
    ))
    left, right = np.asarray(FRANKA_START), np.asarray(FRANKA_START)
    left[0], right[0] = -1.2, 1.2
    assert geo.trace_clear("arm0", left) and geo.trace_clear("arm0", right)
    assert not geo.trace_clear("arm0", np.stack([left, right]))


@cuda
def test_trace_rows_must_match_the_robot(scene):
    planner = cuarms.Planner(scene)
    action = cuarms.Action("reach", ("arm0",), (cuarms.Option({"arm0": np.zeros((2, 6))}),))
    with planner.solve(cuarms.Skeleton((action,)), deadline=time.monotonic() + 5.0) as run:
        assert list(run) == []
    assert run.status == "invalid"
    assert "arm0 has 7 joints, but its trace rows have 6 values" in run.error
