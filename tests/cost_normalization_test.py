# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
import pytest
import torch

import cuarms.distance


def test_sphere_distance_scale_uses_reference_motion_units():
    assert cuarms.distance._sphere_distance_scale(
        2.0, reference_length=0.1
    ) == pytest.approx(5.0)


def test_sphere_distance_scale_rejects_invalid_reference_geometry():
    with pytest.raises(ValueError):
        cuarms.distance._sphere_distance_scale(2.0, reference_length=0.0)
    with pytest.raises(ValueError):
        cuarms.distance._sphere_distance_scale(0.0)


def test_sphere_normalization_leaves_ee_distance_raw(monkeypatch):
    class World:
        device = torch.device("cpu")
        active_joints = ["joint"]

        def get_arm_joints(self, arm):
            return self.active_joints

        def active_joint_indices(self, joints):
            return [0]

        def get_tool_link(self, arm):
            return f"{arm}_tool"  # pose metrics resolve their frame up front

        def get_spheres(self):
            raise AssertionError("EE distance must not query sphere geometry")

    monkeypatch.setattr(
        cuarms.distance,
        "compute_distances",
        lambda *args, **kwargs: torch.tensor([0.2]),
    )
    distance = cuarms.distance.make_arm_distance_fn(
        World(), "arm", torch.zeros(1), "ee-position", normalize_spheres=True
    )
    assert distance(torch.zeros((1, 1)), torch.ones((1, 1))).item() == pytest.approx(0.2)


def test_arm_distance_callback_adds_weighted_metrics(monkeypatch):
    class World:
        device = torch.device("cpu")
        active_joints = ["joint"]

        def get_arm_joints(self, arm):
            return self.active_joints

        def active_joint_indices(self, joints):
            return [0]

        def get_tool_link(self, arm):
            return f"{arm}_tool"

    values = {"ee": 2.0, "sphere": 4.0}
    monkeypatch.setattr(
        cuarms.distance,
        "compute_distances",
        lambda *args, metric, **kwargs: torch.tensor([values[metric]]),
    )
    distance = cuarms.distance.make_arm_distance_fn(
        World(), "arm", torch.zeros(1), ("ee", "sphere"), weights=(0.25, 0.75)
    )
    assert distance(torch.zeros((1, 1)), torch.ones((1, 1))).item() == pytest.approx(3.5)


def test_multi_arm_sphere_normalization_uses_only_the_scored_arm(monkeypatch):
    class World:
        device = torch.device("cpu")
        active_joints = ["a", "b"]

        def get_arm_joints(self, arm):
            return [arm]

        def active_joint_indices(self, joints):
            return [self.active_joints.index(joints[0])]

        def get_spheres(self):
            return torch.tensor([[
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 2.0],
            ]])

        def get_arm_sphere_indices(self, arm):
            return [self.active_joints.index(arm)]

    monkeypatch.setattr(
        cuarms.distance,
        "compute_distances",
        lambda _world, state1, _state2, **_kwargs: torch.ones(
            state1.position.shape[0]
        ),
    )
    distance = cuarms.distance.make_arm_distance_fn(
        World(), "a", torch.zeros(2), "sphere", normalize_spheres=True
    )
    expected = cuarms.distance._sphere_distance_scale(4.0 / 3.0 * torch.pi)
    assert distance(torch.zeros(1, 1), torch.ones(1, 1)).item() == pytest.approx(
        expected
    )


def test_norm_clocks_and_joint_distances():
    """l1_time / l2_time: a segment lasts its displacement's L1 / L2 norm over joint_speed;
    max_joint_time: its slowest joint at the joint's limit. "joint" / "joint-l1": L2 / L1 norm."""
    from cuarms.config import CostConfig
    from cuarms.cost import CostModel

    q_from, q_to = torch.zeros(1, 3), torch.tensor([[0.3, -0.4, 1.2]])
    limits = torch.tensor([1.0, 2.0, 4.0])
    for law, seconds in (("l1_time", 1.9 / 2), ("l2_time", 1.3 / 2), ("max_joint_time", 0.3)):
        model = CostModel(CostConfig(retime_law=law, joint_speed=2.0), limits)
        assert float(model.segment_time(q_from, q_to)) == pytest.approx(seconds)
    for metric, length in (("joint", 1.3), ("joint-l1", 1.9)):
        model = CostModel(CostConfig(distance_metric=metric, weights=(1.0, 0.0, 1.0)), limits)
        assert float(model.segment_distance(q_from, q_to)) == pytest.approx(length)


@pytest.mark.parametrize("shape,dtype", [((4000, 7), torch.float32), ((50, 81, 6), torch.float32),
                                         ((4000, 9), torch.float64), ((300, 1), torch.float32)])
def test_joint_l1_norm_matches_torch_bit_for_bit(shape, dtype):
    from cuarms.cost import joint_norm

    generator = torch.Generator().manual_seed(0)
    scale = torch.exp(6 * torch.randn(shape, generator=generator, dtype=torch.float64))  # many decades: rounding
    dq = ((torch.rand(shape, generator=generator, dtype=torch.float64) - 0.5) * scale).to(dtype)
    for rows in (dq, dq.transpose(0, -1).contiguous().transpose(0, -1)):
        assert torch.equal(joint_norm(rows, 1), torch.linalg.vector_norm(rows, ord=1, dim=-1))
