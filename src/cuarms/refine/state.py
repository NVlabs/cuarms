# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The current plan and its derived data, shared by the edit proposals."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from cuarms.problem import FkFn, Problem
from cuarms.refine.geometry import PlanGeometry
from cuarms.retime import TickPlan
from cuarms.roadmap import ValidityFn
from cuarms.segments import Segment


@dataclass
class RefineState:
    """The incumbent data used by move proposals."""

    problem: Problem
    sequences: list[list[Segment]]
    plan: TickPlan
    geometry: Optional[PlanGeometry] = None
    times: Optional[object] = None
    fk: Optional[FkFn] = None
    validity: Optional[list[ValidityFn]] = None
