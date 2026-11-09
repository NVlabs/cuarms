# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Support detection: gravity-based, orientation-independent, never a side neighbor."""
from __future__ import annotations

import math

import cuarms
from cuarms.api.scene import supports

PLATE = cuarms.Box("plate", (0.4, 0.4, 0.01), (0.0, 0.0, 0.005, 1, 0, 0, 0))  # top at z = 0.01
WALL = cuarms.Box("wall", (0.02, 0.4, 0.2), (0.1, 0.0, 0.1, 1, 0, 0, 0))  # x in [0.09, 0.11]
SCENE = cuarms.Scene(robots=(), obstacles=(PLATE, WALL),
                     objects=(cuarms.Box("part", (0.08, 0.03, 0.016), (0, 0, 0.018, 1, 0, 0, 0)),))
FLIPPED = (math.cos(math.pi / 2), math.sin(math.pi / 2), 0.0, 0.0)  # 180 deg about x


def test_flush_and_flipped_objects_rest_on_the_plate():
    assert supports(SCENE, "part", (0.0, 0.0, 0.018, 1, 0, 0, 0), {}) == ("plate",)
    assert supports(SCENE, "part", (0.0, 0.0, 0.018, *FLIPPED), {}) == ("plate",)


def test_floating_objects_and_side_neighbors_are_not_supports():
    assert supports(SCENE, "part", (0.0, 0.0, 0.05, 1, 0, 0, 0), {}) == ()
    beside_wall = (0.0485, 0.0, 0.10, 1, 0, 0, 0)  # 0.5 mm from the wall, in the air
    assert supports(SCENE, "part", beside_wall, {}) == ()
