# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""A simple task planner for the tabletop tasks: which arm moves which cube, how, and where to.

Every cube is grasped from above (four yaws about its vertical axis) and released on its goal:
a free spot sampled on the goal surface (pack, unpack), the top of the cube below (stack), or
nowhere: the arm keeps holding it (hold). Each action is one vertical stroke: down from LIFT
above the grasp or release, then back up. An arm takes a cube only if it can both pick and
place it there, and each cube goes to the capable arm with the fewest cubes so far, so the arms
share the work (ties: the nearest arm in the first skeleton, a random one after); successive
skeletons vary the cubes' order, those ties, and the spots, and cuArms plans the motions between
the strokes and coordinates the arms.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

import cuarms

LIFT = 0.12  # m: a stroke starts and ends this far above the grasp or release
PLACE_GAP = 0.003  # m: a released cube's bottom face above its surface
SPOT_MARGIN = 0.01  # m: free space kept around a sampled spot
GRIPPER_SECONDS = 0.2  # closing or opening the gripper
OPTIONS = 4  # IK solutions offered per action (cuArms picks one)
SPOT_TRIES = 30  # spots sampled per cube before giving up on a skeleton


def tool_pose(xyz, yaw: float) -> tuple:
    """The tool pointing down at `xyz`, turned `yaw` about the vertical axis."""
    rotation = Rotation.from_euler("z", yaw) * Rotation.from_euler("x", np.pi)
    x, y, z, w = rotation.as_quat()
    return (*map(float, xyz), float(w), float(x), float(y), float(z))


def yaw_of(pose) -> float:
    return float(Rotation.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_euler("zyx")[0])


def top(box: cuarms.Box) -> float:
    return box.pose[2] + box.size[2] / 2.0


def radius(box: cuarms.Box) -> float:
    """The cube's footprint as a circle (its half diagonal)."""
    return float(np.hypot(box.size[0], box.size[1])) / 2.0


@dataclass
class Sampler:
    """Skeletons for one tabletop problem (its scene and task), from `planner.geometry`."""

    scene: cuarms.Scene
    task: dict
    geometry: cuarms.Geometry
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    _picks: dict = field(default_factory=dict, init=False)  # (cube, robot, resting) -> pick action or None

    def __post_init__(self):
        self.cubes = {c.id: c for c in self.scene.objects}
        self.robots = [r.id for r in self.scene.robots]
        self.start = {c.id: tuple(c.pose) for c in self.scene.objects}

    def skeletons(self, count: int):
        """Up to `count` distinct skeletons (the first is the nearest-arm, nearest-first one); stops
        when `count` attempts in a row found nothing new (small tasks have few skeletons)."""
        seen, stale, randomized = set(), 0, False
        while len(seen) < count and stale < count:
            sampled, randomized = self._skeleton(randomized), True
            stale += 1
            if sampled is not None and sampled[1] not in seen:
                seen.add(sampled[1])
                stale = 0
                yield sampled[0]

    def _skeleton(self, randomized: bool):
        """(skeleton, the decisions that tell it from others), or None if some cube has no arm."""
        if self.task["kind"] == "hold":
            picks = [self._pick(cube, goal["held_by"], self.start) for cube, goal in self.task["goals"].items()]
            return None if None in picks else (cuarms.Skeleton(actions=tuple(picks)), ())
        goals = self.task["goals"]
        order = _stack_order(goals) if any(g["on"] in goals for g in goals.values()) else list(goals)
        if randomized and len(order) > 1 and order == list(goals):
            order = list(self.rng.permutation(order))
        final = {}  # cube -> its pose once placed
        per_robot = {r: [] for r in self.robots}
        before = []
        for cube in order:
            resting = {**self.start, **final}  # the cubes earlier in the order are already placed
            picks = {r: self._pick(cube, r, resting) for r in self.robots}
            arms = [r for r in self.robots if picks[r] is not None]
            if randomized:
                arms = list(self.rng.permutation(arms))
            else:
                arms.sort(key=lambda r: self._reach(r, self.start[cube]))
            arms.sort(key=lambda r: len(per_robot[r]))  # the least-loaded first; stable, so ties keep the order above
            placed = next((p for r in arms for p in [self._place(cube, picks[r], goals[cube]["on"], final)] if p),
                          None)
            if placed is None:
                return None
            robot, place, pose = placed
            final[cube] = pose
            per_robot[robot] += [picks[robot], place]
            below = goals[cube]["on"]
            if below in goals:  # a stack: the cube below must be in place first
                before.append((f"place_{below}", f"place_{cube}"))
        actions = tuple(a for r in self.robots for a in per_robot[r])
        decisions = tuple((a.id, a.robots) for a in actions) + tuple(
            (c, round(p[0], 2), round(p[1], 2)) for c, p in sorted(final.items()))
        return cuarms.Skeleton(actions=actions, before=tuple(before)), decisions

    def _reach(self, robot: str, pose) -> float:
        base = next(r.base for r in self.scene.robots if r.id == robot)
        return float(np.linalg.norm(np.asarray(pose[:2]) - np.asarray(base[:2])))

    def _pick(self, cube: str, robot: str, resting: dict):
        """The pick of `cube` by `robot` at its start pose among the cubes `resting` (cached), or
        None if out of reach."""
        key = (cube, robot, tuple(sorted(resting.items())))
        if key not in self._picks:
            pose = self.start[cube]
            options, grasp = [], None
            for k in range(4):
                tool = tool_pose(pose[:3], yaw_of(pose) + k * np.pi / 2)
                strokes = self._strokes(robot, tool, ignore=(cube,), resting=resting)
                if len(strokes) > len(options):
                    options, grasp = strokes, tool
                if len(options) == OPTIONS:
                    break  # no later yaw offers more
            self._picks[key] = None if not options else cuarms.Action(
                f"pick_{cube}", (robot,), tuple(cuarms.Option({robot: trace}, tick) for trace, tick in options),
                cuarms.Grasp(cube, robot, _relative(grasp, pose), GRIPPER_SECONDS))
        return self._picks[key]

    def _place(self, cube: str, pick: cuarms.Action, surface: str, final: dict):
        """(robot, place action, the cube's pose) for a release on `surface` after `pick`, or None."""
        robot, grasp = pick.robots[0], pick.effect.ee_T_obj
        resting = {c: p for c, p in {**self.start, **final}.items() if c != cube}
        for pose in self._spots(cube, surface, final):
            tool = _compose(pose, _invert(grasp))
            strokes = self._strokes(robot, tool, ignore=(cube,) + ((surface,) if surface in self.cubes else ()),
                                    resting=resting, held={cube: (robot, grasp)})
            if strokes:
                return robot, cuarms.Action(
                    f"place_{cube}", (robot,), tuple(cuarms.Option({robot: t}, k) for t, k in strokes),
                    cuarms.Release(cube, robot, GRIPPER_SECONDS)), pose
        return None

    def _spots(self, cube: str, surface: str, final: dict):
        """Candidate poses of `cube` resting on `surface` (a cube's final pose, or a free spot)."""
        size = self.cubes[cube].size
        if surface in self.cubes:  # on top of the cube below, aligned with it
            below = final[surface]
            yield (below[0], below[1], below[2] + (self.cubes[surface].size[2] + size[2]) / 2 + PLACE_GAP, *below[3:])
            return
        box = next(o for o in self.scene.obstacles if o.id == surface)
        z = top(box) + size[2] / 2 + PLACE_GAP
        blocked = [o for o in self.scene.obstacles if o.id != surface and top(o) > top(box)]
        taken = [(final.get(c, self.start[c]), radius(self.cubes[c])) for c in self.cubes if c != cube]
        r = radius(self.cubes[cube]) + SPOT_MARGIN
        half = np.asarray(box.size[:2]) / 2 - r
        for _ in range(SPOT_TRIES):
            xy = np.asarray(box.pose[:2]) + self.rng.uniform(-half, half)
            if any(_overlaps(xy, r, o) for o in blocked):
                continue
            if any(np.linalg.norm(xy - np.asarray(p[:2])) < r + q for p, q in taken):
                continue
            yaw = self.rng.uniform(-np.pi, np.pi)
            x, y, zq, w = Rotation.from_euler("z", yaw).as_quat()
            yield (float(xy[0]), float(xy[1]), float(z), float(w), float(x), float(y), float(zq))

    def _strokes(self, robot: str, tool, *, ignore, resting, held=None) -> list:
        """Up to OPTIONS vertical strokes reaching `tool`: (trace [T, dof], index of the bottom row)."""
        above = (tool[0], tool[1], tool[2] + LIFT, *tool[3:])
        qs = self.geometry.ik(robot, tool, n=2 * OPTIONS, ignore=ignore, resting=resting, held=held)
        if not qs:
            return []
        strokes = []
        for path in self.geometry.cartesian_path(robot, np.stack(qs), [above]):
            if path is None:
                continue
            trace = np.concatenate([path[::-1], path[1:]]).astype(np.float32)
            if self.geometry.trace_clear(robot, trace):
                strokes.append((trace, len(path) - 1))
            if len(strokes) == OPTIONS:
                break
        return strokes


def _stack_order(goals: dict) -> list:
    """The cubes bottom-up: each one after the cube it goes on."""
    order = []
    while len(order) < len(goals):
        order += [c for c, g in goals.items() if c not in order and (g["on"] not in goals or g["on"] in order)]
    return order


def _overlaps(xy, r: float, box: cuarms.Box) -> bool:
    """Whether a circle at `xy` meets the (axis-aligned) footprint of `box`."""
    low, high = np.asarray(box.pose[:2]) - np.asarray(box.size[:2]) / 2, np.asarray(box.pose[:2]) + np.asarray(box.size[:2]) / 2
    return float(np.linalg.norm(xy - np.clip(xy, low, high))) < r


def _matrix(pose) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = Rotation.from_quat([pose[4], pose[5], pose[6], pose[3]]).as_matrix()
    m[:3, 3] = pose[:3]
    return m


def _pose(m: np.ndarray) -> tuple:
    x, y, z, w = Rotation.from_matrix(m[:3, :3]).as_quat()
    return (*map(float, m[:3, 3]), float(w), float(x), float(y), float(z))


def _relative(tool, obj) -> tuple:
    """The object's pose in the tool frame (a Grasp's ee_T_obj)."""
    return _pose(np.linalg.inv(_matrix(tool)) @ _matrix(obj))


def _compose(a, b) -> tuple:
    return _pose(_matrix(a) @ _matrix(b))


def _invert(pose) -> tuple:
    return _pose(np.linalg.inv(_matrix(pose)))
