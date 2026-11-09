# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Skeleton description: actions, their realizations, dependencies, and cost.

An Action is one grounded skill: which robots execute it, how (alternative
joint traces), and what it does to an object (one effect, shared by every
option). Robots travel between their actions on cuArms' roadmaps; the
skeleton only states the actions and their order. A Skeleton is JSON data
via to_dict / from_dict (an action's fields at their defaults are omitted).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from cuarms.api.scene import Pose7


def as_pose(value, name: str) -> Pose7:
    """A pose (x, y, z, qw, qx, qy, qz) with a unit quaternion, or a ValueError saying what is wrong."""
    pose = np.asarray(value, dtype=np.float64)
    if pose.shape != (7,):
        raise ValueError(f"{name} must be a pose (x, y, z, qw, qx, qy, qz), not an array of shape {pose.shape}")
    if abs(np.linalg.norm(pose[3:]) - 1.0) > 1e-3:
        raise ValueError(f"{name}: the quaternion (qw, qx, qy, qz) = {pose[3:].round(4).tolist()} is not unit length")
    return tuple(pose.tolist())


@dataclass(frozen=True)
class Grasp:
    """`robot` takes `obj`, held at `ee_T_obj` (object pose in the tool frame)."""

    obj: str
    robot: str
    ee_T_obj: Pose7
    duration: float = 0.0  # gripper closing time

    def __post_init__(self) -> None:
        object.__setattr__(self, "ee_T_obj", as_pose(self.ee_T_obj, f"Grasp({self.obj}).ee_T_obj"))


@dataclass(frozen=True)
class Release:
    """`robot` lets go of `obj`, which then rests where it was released."""

    obj: str
    robot: str
    duration: float = 0.0  # gripper opening time


Effect = Grasp | Release


def _explicit(obj) -> dict:
    """The dataclass fields of `obj` that differ from their defaults (JSON has no inf `due`),
    tuples as lists."""
    fields = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)
              if f.default is dataclasses.MISSING or getattr(obj, f.name) != f.default}
    return {k: list(v) if isinstance(v, tuple) else v for k, v in fields.items()}


@dataclass(frozen=True)
class Option:
    """One way to realize an action: a joint trace per robot (same length,
    time-synchronized), with the effect at `effect_tick`. A trace may be a single
    configuration [dof]: the robot goes there."""

    trace: dict[str, np.ndarray]  # robot -> [T, dof] (or [dof])
    effect_tick: Optional[int] = None

    def __post_init__(self) -> None:
        traces = {}
        for robot, rows in self.trace.items():
            rows = np.asarray(rows, dtype=np.float32)
            rows = rows[None] if rows.ndim == 1 else rows
            if rows.ndim != 2 or not len(rows):
                raise ValueError(f"trace for {robot} must be [T, dof] joint rows or one [dof] configuration, "
                                 f"not shape {np.shape(self.trace[robot])}")
            if not np.isfinite(rows).all():
                raise ValueError(f"trace for {robot} has non-finite values")
            traces[robot] = rows
        object.__setattr__(self, "trace", traces)
        length = len(next(iter(traces.values()))) if traces else 0
        if self.effect_tick is not None and not 0 <= self.effect_tick < length:
            raise ValueError(f"effect_tick {self.effect_tick} is outside the trace's {length} rows")


@dataclass(frozen=True)
class Action:
    id: str
    robots: tuple[str, ...]
    options: tuple[Option, ...]
    effect: Optional[Effect] = None
    min_duration: float = 0.0  # seconds the action lasts at least, e.g. a weld dwell
    paced: bool = False  # fill min_duration by slowing the motion uniformly (else wait at its end)
    due: float = math.inf  # schedule hint: earlier-due actions get priority

    def __post_init__(self) -> None:
        if not self.options:
            raise ValueError(f"{self.id}: an action needs at least one option")
        for option in self.options:
            if set(option.trace) != set(self.robots):
                raise ValueError(f"{self.id}: option traces must cover robots {self.robots}")
            if len({len(t) for t in option.trace.values()}) != 1:
                raise ValueError(f"{self.id}: option traces must share one length")
            if self.effect is None and option.effect_tick is not None:
                raise ValueError(f"{self.id}: effect_tick is set but the action has no effect "
                                 "(drop effect_tick, or give the action a Grasp or Release)")
            if self.effect is not None and option.effect_tick is None:
                raise ValueError(f"{self.id}: options need effect_tick, the trace row where the "
                                 f"{type(self.effect).__name__} happens")

    def to_dict(self) -> dict:
        data = _explicit(self)
        data["options"] = [{**_explicit(o), "trace": {r: t.tolist() for r, t in o.trace.items()}}
                           for o in self.options]
        if self.effect is not None:
            data["effect"] = {"type": "grasp" if isinstance(self.effect, Grasp) else "release",
                              **_explicit(self.effect)}
        return data

    @staticmethod
    def from_dict(data: dict) -> "Action":
        data = dict(data)
        effect = data.pop("effect", None)
        if effect is not None:
            effect = dict(effect)
            effect = (Grasp if effect.pop("type") == "grasp" else Release)(**effect)
        options = tuple(Option(**o) for o in data.pop("options"))  # Option makes the traces float32 arrays
        return Action(robots=tuple(data.pop("robots")), options=options, effect=effect, **data)


@dataclass(frozen=True)
class Skeleton:
    actions: tuple[Action, ...]  # each robot runs its actions in this order
    before: tuple[tuple[str, str], ...] = ()  # (a, b): a finishes before b starts
    exchanges: tuple[tuple[str, str], ...] = ()  # (take, release) handover ties
    end: dict[str, np.ndarray] = field(default_factory=dict)  # robot -> final config; default start

    def __post_init__(self) -> None:
        ids = [a.id for a in self.actions]
        if len(set(ids)) != len(ids):
            raise ValueError("action ids must be unique")
        known = set(ids)
        for pair in self.before + self.exchanges:
            missing = set(pair) - known
            if missing:
                raise ValueError(f"unknown actions in {pair}: {sorted(missing)}")

    def to_dict(self) -> dict:
        return {"actions": [a.to_dict() for a in self.actions],
                "before": [list(p) for p in self.before], "exchanges": [list(p) for p in self.exchanges],
                "end": {r: np.asarray(q).tolist() for r, q in self.end.items()}}

    @staticmethod
    def from_dict(data: dict) -> "Skeleton":
        return Skeleton(actions=tuple(Action.from_dict(a) for a in data["actions"]),
                        before=tuple(tuple(p) for p in data.get("before", ())),
                        exchanges=tuple(tuple(p) for p in data.get("exchanges", ())),
                        end={r: np.asarray(q) for r, q in data.get("end", {}).items()})


@dataclass(frozen=True)
class DeadEnd:
    """A step of a skeleton that no roadmap path covers: `robot` cannot reach `action` (None: its
    final configuration) from the end of `after` (None: its start configuration), clear of the
    obstacles and of the objects resting then."""

    robot: str
    action: Optional[str]
    after: Optional[str]

    def __str__(self) -> str:
        start = f"the end of {self.after}" if self.after else "its start configuration"
        return f"{self.robot} cannot reach {self.action or 'its final configuration'} from {start}"


@dataclass(frozen=True)
class Cost:
    """J = makespan * w_mk + completion * w_soc + distance * w_dist."""

    makespan: float = 1.0
    completion: float = 1.0
    distance: float = 0.1
    metric: str = "joint"  # "joint" (L2), "joint-l1", "ee", "ee-position", "ee-rotation", "sphere"
