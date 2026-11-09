# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The cuArms API: scenes, skeletons of actions, anytime multi-arm planning, geometry, and rendering.

Names are imported on first use, so the geometry and rendering tools work
without loading the planner.
"""
import importlib

_MODULES = {
    "Planner": "planner",
    "Solution": "solution",
    "Geometry": "geometry",
    "Camera": "render", "Renderer": "render",
    "Box": "scene", "Collision": "scene", "Mesh": "scene", "Robot": "scene", "Scene": "scene",
    "Action": "skeleton", "Cost": "skeleton", "DeadEnd": "skeleton", "Grasp": "skeleton", "Option": "skeleton",
    "Release": "skeleton", "Skeleton": "skeleton",
}
__all__ = sorted(_MODULES)


def __getattr__(name: str):
    if name in _MODULES:
        return getattr(importlib.import_module(f"cuarms.api.{_MODULES[name]}"), name)
    raise AttributeError(f"module 'cuarms.api' has no attribute {name!r}")
