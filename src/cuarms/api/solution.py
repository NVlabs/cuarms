# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""A timed multi-arm plan, as the planner returns it and as plan.json stores it."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Solution:
    """A timed multi-arm plan. paths[robot][i] is reached at times[i]; motion
    between consecutive waypoints is linear in joint space."""

    times: np.ndarray  # [T] seconds
    paths: dict[str, np.ndarray]  # robot -> [T, dof]
    completed_at: dict[str, float]  # action id -> completion time
    events: list[dict]  # {"time", "robot", "kind": "grasp" | "release", "obj", "ee_T_obj"}
    chosen_option: dict[str, int]  # action id -> option index
    makespan: float
    cost: float  # the Cost's weighted sum of makespan, completion, and distance
    elapsed: float  # seconds from solve() to this solution
    completion: float = float("nan")  # sum of the robots' finish times (s)
    distance: float = float("nan")  # summed path length under the Cost's metric

    def to_dict(self) -> dict:
        """plan.json's content (what validate.py checks)."""
        return {
            "times": self.times.tolist(),
            "paths": {r: p.tolist() for r, p in self.paths.items()},
            "completed_at": self.completed_at,
            "events": self.events,
            "chosen_option": self.chosen_option,
            "makespan": self.makespan,
            "cost": self.cost,
            "elapsed": self.elapsed,
            "completion": self.completion,
            "distance": self.distance,
        }

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f)

    @staticmethod
    def load(path: str) -> "Solution":
        with open(path) as f:
            data = json.load(f)
        return Solution(
            times=np.asarray(data["times"]),
            paths={r: np.asarray(p) for r, p in data["paths"].items()},
            completed_at=data["completed_at"],
            events=data["events"],
            chosen_option={k: int(v) for k, v in data["chosen_option"].items()},
            makespan=data["makespan"], cost=data["cost"], elapsed=data["elapsed"],
            completion=data.get("completion", float("nan")), distance=data.get("distance", float("nan")),
        )
