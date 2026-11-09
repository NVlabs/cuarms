# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Renderer: presets, custom cameras, tiling, markers, and held objects following the tool (GPU)."""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

import cuarms
from cuarms.api.render import PRESETS, Camera, Marker, Renderer
from cuarms.api.scene import Scene

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(scope="module")
def renderer():
    franka = (0.0, -0.6, 0.0, -2.2, 0.0, 1.6, 0.8)
    scene = cuarms.Scene(
        robots=(cuarms.Robot("left", "franka", (0, -0.5, 0, 1, 0, 0, 0), franka),
                cuarms.Robot("right", "franka", (0, 0.5, 0, 0, 0, 0, 1), franka)),
        obstacles=(cuarms.Box("table", (0.6, 0.6, 0.04), (0.5, 0, 0.1, 1, 0, 0, 0)),),
        objects=(cuarms.Box("cube", (0.05, 0.05, 0.05), (0.5, 0, 0.145, 1, 0, 0, 0)),),
    )
    return Renderer(scene)


def test_presets_and_tiles(renderer):
    for name in PRESETS:
        image = renderer.image(camera=name, size=(160, 120))
        assert image.shape == (120, 160, 3) and image.dtype == np.uint8
        assert image.std() > 5, f"{name} renders a blank image"
    assert renderer.image(camera=["front", "top", "iso"], size=(160, 120)).shape == (240, 320, 3)
    with pytest.raises(ValueError):
        renderer.camera("behind")


def test_custom_camera_and_highlight(renderer):
    close = Camera(eye=(0.9, -0.4, 0.5), target=(0.5, 0.0, 0.15), fov=30)
    plain = renderer.image(camera=close, size=(160, 120))
    marked = renderer.image(camera=close, size=(160, 120), highlight=["table"], markers=[(0.5, 0, 0.2)])
    assert (plain != marked).any()
    with pytest.raises(ValueError):
        renderer.image(highlight=["shelf"])


def test_weld_targets_vanish_once_held(renderer):
    plan = {"times": [0.0, 1.0], "paths": {r.id: [r.start] * 2 for r in renderer.scene.robots}}
    tool = renderer._plan(plan).tool("left", [0.0])[0][0]
    problem = {"scene": renderer.scene.to_dict(), "task": {"kind": "weld", "tolerance": [0.01, 0.1], "targets": [
        {"pose": tool.tolist(), "dwell": 0.5}, {"pose": [0.5, 0.0, 0.6, 1, 0, 0, 0], "dwell": 0.5}]}}
    (held, never), _ = renderer.annotations(problem, plan)
    assert held.until == pytest.approx(0.5, abs=0.02) and never.until == float("inf")
    close = Camera(eye=(0.9, -0.4, 0.5), target=(0.5, 0.0, 0.15), fov=30)
    plain = renderer.image(plan, 1.0, camera=close, size=(160, 120))
    marker = [Marker((0.5, 0, 0.2), until=0.5)]
    for t in (0.0, 0.2):  # earlier frames, as a video or the window draws them, leave nothing behind
        assert (renderer.image(plan, t, camera=close, size=(160, 120), markers=marker) != plain).any()
    assert (renderer.image(plan, 1.0, camera=close, size=(160, 120), markers=marker) == plain).all()


def test_held_object_follows_the_tool(renderer):
    start = np.asarray(renderer.scene.robots[0].start)
    moved = start + np.array([0.6, 0, 0, 0, 0, 0, 0])
    plan = {"times": [0.0, 1.0, 2.0],
            "paths": {"left": [start, start, moved], "right": [renderer.scene.robots[1].start] * 3},
            "events": [{"time": 1.0, "robot": "left", "kind": "grasp", "obj": "cube", "ee_T_obj": None}]}
    held = renderer._plan(plan)
    before, after = held.objects(0.5)["cube"], held.objects(2.0)["cube"]
    assert np.allclose(before[:3, 3], (0.5, 0, 0.145))
    assert np.linalg.norm(after[:3, 3] - before[:3, 3]) > 0.1


def test_shapes_are_drawn_in_their_colors(renderer):
    """A shape's color repaints it, object or obstacle; the scene's JSON keeps it."""
    close = Camera(eye=(0.9, -0.4, 0.5), target=(0.5, 0.0, 0.15), fov=30)
    scene = renderer.scene
    painted = dataclasses.replace(
        scene, objects=tuple(dataclasses.replace(o, color=(1.0, 1.0, 1.0)) for o in scene.objects),
        obstacles=tuple(dataclasses.replace(o, color=(0.8, 0.1, 0.1)) for o in scene.obstacles))
    assert (Renderer(painted).image(camera=close, size=(160, 120)) != renderer.image(camera=close, size=(160, 120))).any()
    assert Scene.from_dict(painted.to_dict()) == painted
