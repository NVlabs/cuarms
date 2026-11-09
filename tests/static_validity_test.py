# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Static-scene validity: exact fixed-scene queries and configuration checks."""
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from cuarms import static_validity
from cuarms.static_validity import FixedScene


class _FixedWorld:
    object_names = ["table", "wall", "payload"]

    def __init__(self):
        self.enabled = []
        self.queries = []

    def active_context(self):
        return nullcontext()

    def enable_objects_active(self, names):
        self.enabled.append(tuple(names))

    def get_sphere_distances(self, spheres):
        self.queries.append(spheres.clone())
        if "table" in self.enabled[-1]:
            return spheres[..., 0]
        return torch.zeros_like(spheres[..., 0])


def test_fixed_scene_uses_exact_named_obstacles_and_positive_tolerance():
    world = _FixedWorld()
    scene = FixedScene(
        world,
        ("table", "wall"),
        allowed_penetration=0.001,
        pairs=frozenset((frozenset(("payload", "table")),)),
        chunk=2,
    )
    spheres = torch.tensor([
        [[-0.1, 0.0, 0.0, 0.1]],
        [[0.001, 0.0, 0.0, 0.1]],
        [[0.002, 0.0, 0.0, 0.1]],
    ])

    assert scene.clear(spheres, moving="payload").tolist() == [True, True, False]
    assert world.enabled == [("table",)]
    assert [len(block) for block in world.queries] == [2, 1]
    with pytest.raises(ValueError, match="nonnegative"):
        FixedScene(world, ("table",), allowed_penetration=-0.001)


def test_static_validity_reuses_checked_spheres():
    calls = []
    world = _FixedWorld()
    scene = FixedScene(world, ("table",), allowed_penetration=0.001)

    def check_rows(q, keep_geometry, arm_clear):
        calls.append(keep_geometry)
        spheres = q[:, None, :1].repeat(1, 1, 4)
        valid = torch.ones(q.shape[0], dtype=torch.bool)
        if arm_clear is not None:
            valid &= arm_clear(spheres)
        if keep_geometry:
            return SimpleNamespace(
                valid=valid, spheres=spheres, tools=torch.zeros(q.shape[0], 7)
            )
        return valid

    validity = static_validity.StaticValidity(
        check_rows, scene, {}, arm_clear=lambda spheres: scene.clear(
            spheres, obstacles=scene.names
        )
    )
    q = torch.tensor([[-1.0], [0.002]])

    assert validity(q).tolist() == [True, False]
    assert calls == [False]
    checked = validity.check(q)
    assert checked.valid.tolist() == [True, False]
    assert calls == [False, True]

