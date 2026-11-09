# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Geometry: object collisions and IK tolerances (GPU)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

import cuarms
from cuarms.api.kinematics import compose_pose, invert_pose, sphere_clearance

FRANKA_START = (0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785)
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def geo():
    far = (1.5, 1.5, 0.5, 1.0, 0.0, 0.0, 0.0)  # out of the arm's way
    return cuarms.Geometry(cuarms.Scene(
        robots=(cuarms.Robot("arm0", "franka", (0.0, 0.0, 0.0, 1, 0, 0, 0), FRANKA_START),),
        objects=(cuarms.Box("held", (0.05, 0.05, 0.05), far), cuarms.Box("resting", (0.05, 0.05, 0.05), far)),
    ))


def test_a_held_object_hits_a_resting_one(geo):
    """Held where the other rests; resting objects alone may touch."""
    tool = torch.as_tensor(geo.fk("arm0", FRANKA_START)[0][0], dtype=torch.float32)
    ee_T_obj = tuple(compose_pose(invert_pose(tool), torch.tensor(geo.scene.shape("resting").pose)).tolist())
    start = {"arm0": np.asarray(FRANKA_START)}
    assert not geo.collides(start)
    assert geo.collides(start, resting={"resting": geo.scene.shape("resting").pose}, held={"held": ("arm0", ee_T_obj)})


def test_sphere_clearance_is_the_closest_pair_per_row():
    """Least surface distance per row, padding (radius <= 0) ignored, inf without a pair."""
    a = torch.tensor([[[0.0, 0.0, 0.0, 0.1], [9.0, 0.0, 0.0, -1.0]], [[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, -1.0]]])
    b = torch.tensor([[[0.5, 0.0, 0.0, 0.1], [0.0, 0.3, 0.0, 0.05]]])
    assert torch.allclose(sphere_clearance(a, b, chunk=1)[:1], torch.tensor([0.15]))
    assert torch.isinf(sphere_clearance(a, b)[1])


def test_clearance_measures_the_robot_and_what_it_holds(geo):
    """The arm's clearance from a far box is its closest sphere pair; holding a copy of the box
    where the box rests closes it."""
    resting = geo.scene.shape("resting").pose
    others = geo.object_spheres("resting", resting)
    spheres = geo.fk("arm0", FRANKA_START)[1][0]
    spheres = spheres[spheres[:, 3] > 0]
    pairs = np.linalg.norm(spheres[:, None, :3] - others[None, :, :3], axis=-1) - spheres[:, None, 3] - others[None, :, 3]
    assert geo.clearance("arm0", FRANKA_START, others)[0] == pytest.approx(pairs.min(), abs=1e-5)
    tool = torch.as_tensor(geo.fk("arm0", FRANKA_START)[0][0], dtype=torch.float32)
    ee_T_obj = tuple(compose_pose(invert_pose(tool), torch.tensor(resting)).tolist())
    assert geo.clearance("arm0", FRANKA_START, others, held=("held", ee_T_obj))[0] < 0


def test_ik_leaves_the_solvers_tolerances(geo):
    config = geo._solo(0).ik_solver.config
    before = config.position_tolerance, config.orientation_tolerance
    geo.ik("arm0", geo.fk("arm0", FRANKA_START)[0][0], n=1)
    assert (config.position_tolerance, config.orientation_tolerance) == before
