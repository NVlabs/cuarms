# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The acceptance check every refiner applies to a changed robot path.

A candidate passes if its geometry clears the other robots' fixed paths, it is continuous,
and it keeps every ordering and resting-object window (`schedule_ok`). A rejected candidate
records why in meta["cert"].
"""
from __future__ import annotations

import torch

from cuarms.problem import Problem
from cuarms.refine.geometry import certify_candidate
from cuarms.refine.moves.base import completion_shifts
from cuarms.refine.schedule import schedule_ok


def continuity_ok(problem: Problem, path: torch.Tensor) -> bool:
    """Consecutive ticks never jump more than the densification step —
    the bound the collision certificate's margin actually relies on
    (segment configs exclude their entry, so boundary equality is the
    wrong test); continuity_slack covers fp and trace-densification wobble."""
    step = (path[1:] - path[:-1]).abs().amax()
    slack = problem.config.refine.continuity_slack
    return float(step) <= problem.config.roadmap.tick_step * slack + 1e-6


def candidate_ok(problem, geometry, robot, sequences, candidate, plan, new_plan,
                 meta) -> bool:
    """Run geometry, continuity, and schedule checks for one candidate."""
    shifts = completion_shifts(problem, robot, sequences[robot], candidate[robot])
    if not certify_candidate(problem, geometry, robot, candidate[robot], shifts):
        meta["cert"] = "stale_window" if shifts else "table_bug"
        return False
    if not continuity_ok(problem, new_plan.paths[robot]):
        meta["cert"] = "continuity"
        return False
    if not schedule_ok(problem, geometry, candidate, robot, plan, new_plan,
                       problem.config.preflight.member_margin):
        meta["cert"] = "schedule"
        return False
    return True
