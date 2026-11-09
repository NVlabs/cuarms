# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""cuArms: GPU-accelerated multi-arm manipulation planning.

`cuarms.api` (also importable from the top level: `cuarms.Planner`, `cuarms.Scene`,
`cuarms.Action`, ...) describes robots, objects, and a skeleton of actions, and plans
coordinated trajectories anytime. Start there.

The core modules implement the planner: per-arm roadmaps, LaCAM/PIBT search over the
robots' joint state with GPU collision tables, anytime refinement, and retiming. A
`Problem` holds everything the search needs; `solve` returns tick-aligned joint paths.
"""

from cuarms import api as _api

__all__ = list(_api.__all__)


def __getattr__(name: str):
    """API names are imported on first use (the API pulls in the World backend)."""
    if name in _api.__all__:
        return getattr(_api, name)
    raise AttributeError(f"module 'cuarms' has no attribute {name!r}")
