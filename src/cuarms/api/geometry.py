# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Geometry helpers for writing actions: FK, IK, Cartesian paths, collision checks.

    geo = Geometry(scene)            # or planner.geometry, which shares the planner's worlds
    pose, spheres = geo.fk("arm0", q)                 # tool pose (x, y, z, qw, qx, qy, qz)
    low, high, velocity = geo.limits("arm0")          # joint position and velocity limits
    qs = geo.ik("arm0", pose, n=8, others={"arm1": q1}, resting=..., ignore=("cube1",))
    path = geo.cartesian_path("arm0", q0, [pose_a, pose_b])
    paths = geo.cartesian_paths({"arm0": q0, "arm1": q1}, {"arm0": [...], "arm1": [...]})  # carry
    geo.collides({"arm0": q0, "arm1": q1}, resting=..., held={"cube1": ("arm0", ee_T_obj)})
    geo.trace_clear("arm0", trace)                    # the check an action's options should pass

Collision checks are explicit about the world state: `resting` maps object
ids to their poses (default: the scene's initial poses, without feeder parts), `held` maps object ids
to (robot, ee_T_obj), and `ignore` lists objects whose contact is intended
(e.g. the object being grasped). Robots not given keep their start
configuration. Static obstacles are always checked.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import math
from typing import Optional, Sequence

import numpy as np
import torch

from cuarms.api.kinematics import (ALLOWED_PENETRATION, arm_fk, compose_pose, interpolate_pose, pose_error,
                                   scene_check, sphere_clearance, transform_spheres)
from cuarms.api.scene import Pose7, Scene, build_solo_world, build_world, object_spheres
from cuarms.api.skeleton import as_pose

IK_POSITION_TOLERANCE = 1e-3  # m
IK_ORIENTATION_TOLERANCE = 0.01  # rad
CLEARANCE = 0.0  # m, surface distance that counts as contact
PATH_BATCH = 256  # waypoints per cuRobo solve of cartesian_path
MAX_JOINT_STEP = 0.1  # rad between successive path rows; more is a jump to another IK branch


@dataclass
class CellResources:
    """What a scene's robots and static obstacles alone determine, built on first use: each
    robot's isolated world (with its IK solver), its static collision check, and its
    Cartesian-path solver. Every scene of one cell (the same robots, obstacles, and collision
    contract) can share them; Planner.reset(scene) does."""

    solo_worlds: dict = field(default_factory=dict)  # robot index -> World (robot + obstacles)
    checks: dict = field(default_factory=dict)  # (robot, tolerance) -> fixed-scene check of its isolated world
    path_ik: dict = field(default_factory=dict)  # robot -> cuRobo IK solver for cartesian_path's waypoints


class Geometry:
    """`Geometry(scene)` stands alone; `planner.geometry` shares the planner's worlds."""

    def __init__(self, scene: Scene, *, world=None, cell: Optional[CellResources] = None) -> None:
        self.scene = scene
        self._world = world if world is not None else build_world(scene)
        self._cell = cell if cell is not None else CellResources()
        self._arm = {r.id: arm for r, arm in zip(scene.robots, self._world.arms, strict=True)}
        self._fk = {}

    def _solo(self, index: int):
        """Robot `index` alone with the static obstacles."""
        if index not in self._cell.solo_worlds:
            self._cell.solo_worlds[index] = build_solo_world(self.scene, index)
        return self._cell.solo_worlds[index]

    # Kinematics.

    def fk(self, robot: str, q) -> tuple[np.ndarray, np.ndarray]:
        """Tool poses [N, 7] and collision spheres [N, S, 4] for configurations [N, dof] or [dof]."""
        spheres, tools = self._fk_tensors(robot, q)
        return tools.cpu().numpy(), spheres.cpu().numpy()

    def clearance(self, robot: str, q, spheres, *, held: Optional[tuple] = None) -> np.ndarray:
        """Least surface distance [N] from the robot at configurations [N, dof] (or [dof]), and
        the object it carries (`held`: (obj, ee_T_obj)), to world spheres [S, 4] (negative:
        penetration)."""
        cloud, tools = self._fk_tensors(robot, q)
        if held is not None:
            cloud = torch.cat([cloud, self._carried(*held, tools)], dim=1)
        others = torch.as_tensor(np.asarray(spheres, dtype=np.float32).reshape(-1, 4), device=cloud.device)
        return sphere_clearance(cloud, others[None]).cpu().numpy()

    def _fk_tensors(self, robot: str, q) -> tuple[torch.Tensor, torch.Tensor]:
        """fk() on the world's device: spheres [N, S, 4], tool poses [N, 7]."""
        if robot not in self._fk:
            self._fk[robot] = arm_fk(self._world, self._arm[robot])
        spheres, tools = self._fk[robot](torch.as_tensor(np.atleast_2d(q), dtype=torch.float32))
        return spheres.to(self._world.device), tools.to(self._world.device)

    def _carried(self, obj: str, ee_T_obj, tools: torch.Tensor) -> torch.Tensor:
        """Spheres [N, S, 4] of `obj` held at `ee_T_obj` by tools at poses [N, 7]."""
        grasp = torch.as_tensor(as_pose(ee_T_obj, f"ee_T_obj of {obj}"), dtype=torch.float32, device=tools.device)
        return transform_spheres(compose_pose(tools, grasp), object_spheres(self._world, obj).to(tools.device))

    def _obstacle_depth(self, robot: str, spheres: torch.Tensor) -> torch.Tensor:
        """How deep spheres [N, S, 4] reach into the static obstacles, per row [N]; `robot`'s
        isolated world holds the obstacles."""
        depth = self._solo(self.scene.robot_index(robot)).get_sphere_distances(spheres)
        return depth.reshape(len(spheres), -1).max(dim=1).values

    def limits(self, robot: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Joint position limits (low, high) and velocity limits, each [dof] (rad, rad/s)."""
        joints = self._world.get_arm_joints(self._arm[robot])
        low, high = (t.reshape(-1).cpu().numpy() for t in self._world.get_joint_limits(joints))
        return low, high, self._world.get_velocity_limits(joints).reshape(-1).cpu().numpy()

    def ik(self, robot: str, pose: Pose7, n: int = 8, *, others: Optional[dict] = None,
           resting: Optional[dict] = None, held: Optional[dict] = None,
           ignore: Sequence[str] = ()) -> list[np.ndarray]:
        """Up to `n` distinct collision-free configurations reaching `pose` (1 mm, 0.01 rad);
        an empty list if none is found.
        `others` maps other robots to the configurations to check against (default: start)."""
        from curobo.types import GoalToolPose, JointState, Pose

        from cuarms.world.world import ik_seed_solutions

        index = self.scene.robot_index(robot)
        solo = self._solo(index)
        arm = solo.arms[0]
        tool = solo.get_tool_link(arm)
        pose = np.asarray(as_pose(pose, "ik pose"), dtype=np.float32)
        goal = Pose(position=torch.tensor(pose[None, :3], device=solo.device),
                    quaternion=torch.tensor(pose[None, 3:], device=solo.device))
        goal = GoalToolPose.from_poses({tool: goal}, ordered_tool_frames=[tool])
        start = torch.tensor([self.scene.robots[index].start], dtype=torch.float32, device=solo.device)
        js = JointState.from_position(start, joint_names=solo.get_arm_joints(arm))
        with _tolerances(solo.ik_solver.config, IK_POSITION_TOLERANCE, IK_ORIENTATION_TOLERANCE):
            solutions, success = ik_seed_solutions(solo.ik_solver, goal, js, num_seeds=solo.ik_seeds)
        if solutions is None:
            return []
        qs = solo.ik_solver.get_active_js(solutions).position[success.reshape(-1)].cpu().numpy()
        if not len(qs):
            return []
        reached = np.array([_reaches(tool_pose, pose) for tool_pose in self.fk(robot, qs)[0]])
        clear = ~self._colliding({**(others or {}), robot: qs}, resting=resting, held=held, ignore=ignore)
        found: list[np.ndarray] = []
        for q in qs[reached & clear]:
            if any(np.abs(q - other).max() < 1e-3 for other in found):
                continue
            found.append(q)
            if len(found) == n:
                break
        return found

    def cartesian_path(self, robot: str, q0, poses: Sequence[Pose7], step: float = 0.005,
                       steps: Optional[Sequence[int]] = None):
        """Joint path [T, dof] from q0 through `poses` with the tool moving in straight lines;
        None if a waypoint is missed or the arm would jump between IK branches. `steps` fixes
        the number of rows per segment (default: one per `step` meters). For starts q0
        [B, dof], the B paths (each [T, dof] or None), through the same `poses` or through
        poses [B, n, 7] of their own. Every waypoint of every path is one batched cuRobo IK
        solve, seeded at its path's start."""
        starts = np.atleast_2d(np.asarray(q0, dtype=np.float32))
        current = self.fk(robot, starts)[0].astype(np.float64)
        targets = np.asarray(poses, dtype=np.float64)
        if targets.ndim == 2:  # one waypoint sequence for every start
            targets = np.broadcast_to(targets, (len(starts), *targets.shape))
        if targets.ndim != 3 or targets.shape[0] != len(starts):
            raise ValueError(f"cartesian_path poses must be [n, 7] or [{len(starts)}, n, 7], not {targets.shape}")
        goals = []  # per segment: [B, rows, 7]
        for segment in range(targets.shape[1]):
            target = np.array([as_pose(t, f"cartesian_path pose {segment}") for t in targets[:, segment]])
            count = (steps[segment] if steps is not None else
                     max(1, int(np.ceil(np.linalg.norm(target[:, :3] - current[:, :3], axis=1).max() / step))))
            goals.append(np.stack([[interpolate_pose(c, t, k / count) for k in range(1, count + 1)]
                                   for c, t in zip(current, target)]))
            current = target
        goals = np.concatenate(goals, axis=1)
        rows, reached = self._solve_waypoints(robot, starts, goals)
        paths = np.concatenate([starts[:, None], rows], axis=1).astype(np.float64)
        continuous = np.abs(np.diff(paths, axis=1)).max(axis=(1, 2)) <= MAX_JOINT_STEP
        paths = [path if ok else None for path, ok in zip(paths, reached & continuous)]
        return paths if np.ndim(q0) == 2 else paths[0]

    def _solve_waypoints(self, robot: str, starts: np.ndarray, goals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """IK of goals [B, T, 7], each row seeded at its start [B, dof]: (q [B, T, dof], all reached [B])."""
        from curobo.types import GoalToolPose, JointState, Pose

        solver, tool, joints = self._path_solver(robot)
        device = solver.device_cfg.device
        count, rows = goals.shape[:2]
        flat_goals = torch.as_tensor(goals.reshape(-1, 7), dtype=torch.float32, device=device)
        flat_seeds = torch.as_tensor(np.repeat(starts, rows, axis=0), dtype=torch.float32, device=device)
        solutions, success = [], []
        for begin in range(0, len(flat_goals), PATH_BATCH):
            goal, seed = flat_goals[begin:begin + PATH_BATCH], flat_seeds[begin:begin + PATH_BATCH]
            size, pad = len(goal), PATH_BATCH - len(goal)  # full batches: the solver's CUDA graph has one shape
            goal, seed = torch.cat([goal, goal[:1].expand(pad, -1)]), torch.cat([seed, seed[:1].expand(pad, -1)])
            pose = Pose(position=goal[:, :3].contiguous(), quaternion=goal[:, 3:].contiguous())
            state = JointState.from_position(seed, joint_names=joints)
            state.velocity, state.acceleration = torch.zeros_like(seed), torch.zeros_like(seed)
            result = solver.solve_pose(GoalToolPose.from_poses({tool: pose}, ordered_tool_frames=[tool]), state,
                                       seed_config=seed[:, None])
            solutions.append(solver.get_active_js(result.js_solution).position.reshape(PATH_BATCH, -1)[:size])
            success.append(result.success.reshape(PATH_BATCH)[:size])
        q = torch.cat(solutions).reshape(count, rows, -1).cpu().numpy()
        return q, torch.cat(success).reshape(count, rows).all(dim=1).cpu().numpy()

    def _path_solver(self, robot: str):
        """(solver, tool frame, joints): local IK from a seed, without collision costs, for path waypoints."""
        if robot not in self._cell.path_ik:
            from curobo._src.solver.solver_ik import IKSolver
            from curobo._src.solver.solver_ik_cfg import IKSolverCfg

            solo = self._solo(self.scene.robot_index(robot))
            config = IKSolverCfg.create(
                robot=solo._robot_config_ref, optimizer_configs=["ik/lbfgs_ik.yml"], self_collision_check=False,
                num_seeds=1, seed_solver_num_seeds=1, position_tolerance=IK_POSITION_TOLERANCE,
                orientation_tolerance=IK_ORIENTATION_TOLERANCE, max_batch_size=PATH_BATCH, use_cuda_graph=True)
            arm = solo.arms[0]
            self._cell.path_ik[robot] = (IKSolver(config, None), solo.get_tool_link(arm), solo.get_arm_joints(arm))
        return self._cell.path_ik[robot]

    def cartesian_paths(self, starts: dict, poses: dict, step: float = 0.005) -> Optional[dict]:
        """Time-synchronized Cartesian paths for several robots (e.g. a two-robot carry):
        robot -> [T, dof], all the same length; segment k of every robot uses the same
        number of rows, so tools that move together stay rigidly together."""
        tools = {r: self.fk(r, q)[0][0] for r, q in starts.items()}
        counts = []
        for segment in range(len(next(iter(poses.values())))):
            longest = 0.0
            for r, waypoints in poses.items():
                before = tools[r] if segment == 0 else np.asarray(waypoints[segment - 1])
                longest = max(longest, float(np.linalg.norm(np.asarray(waypoints[segment])[:3] - before[:3])))
            counts.append(max(1, int(np.ceil(longest / step))))
        paths = {r: self.cartesian_path(r, starts[r], poses[r], steps=counts) for r in poses}
        return None if any(p is None for p in paths.values()) else paths

    # Collision checks.

    def _static_clear(self, robot: str, q) -> bool:
        """Joint limits, self-collision, and the static obstacles (the planner's own check)."""
        return bool(self._static_clear_rows(robot, q).all())

    def _static_clear_rows(self, robot: str, q, tolerance: float = 0.0) -> np.ndarray:
        """The static check per configuration [N] of q [N, dof] or [dof], obstacles penetrated
        by at most `tolerance` (m) more than the planner allows."""
        key = (robot, tolerance)
        if key not in self._cell.checks:
            solo = self._solo(self.scene.robot_index(robot))
            self._cell.checks[key] = scene_check(solo, solo.arms[0], ALLOWED_PENETRATION + tolerance)
        return self._cell.checks[key](torch.as_tensor(np.atleast_2d(q), dtype=torch.float32)).cpu().numpy()

    def trace_clear(self, robot: str, trace, step: Optional[float] = None, *,
                    held: Optional[tuple] = None) -> bool:
        """Whether a joint trace [T, dof] stays within joint limits and clear of the static
        obstacles and itself at every step of at most `step` rad per joint between rows
        (default: the scene's `collision.resolution`, the final validation's step; the
        planner checks at its coarser tick). `held`: (obj, ee_T_obj), an object the robot
        carries, which must stay clear of the static obstacles too."""
        rows = torch.as_tensor(np.atleast_2d(np.asarray(trace, dtype=np.float32)))
        dense, _ = densify_trace(rows, self.scene.collision.resolution if step is None else step)
        if not self._static_clear(robot, dense.numpy()):
            return False
        if held is None or not self.scene.obstacles:
            return True
        _, tools = self._fk_tensors(robot, dense)
        return bool(self._obstacle_depth(robot, self._carried(*held, tools)).max() <= CLEARANCE)

    def object_spheres(self, obj: str, pose: Pose7) -> np.ndarray:
        """Collision spheres [S, 4] of object `obj` at `pose`."""
        local = object_spheres(self._world, obj)
        pose = as_pose(pose, f"pose of {obj}")
        return transform_spheres(torch.as_tensor(pose, dtype=torch.float32)[None], local)[0].numpy()

    def collides(self, configs: dict, *, resting: Optional[dict] = None, held: Optional[dict] = None,
                 ignore: Sequence[str] = (), tolerance: float = 0.0) -> bool:
        """Whether robots at `configs` (others at start) hit obstacles, each other, or objects
        (held objects included; resting objects may touch each other) deeper than `tolerance` (m),
        or break their joint limits or self-collide. A robot's configuration is [dof], or N rows
        [N, dof] that move together with every other robot given N rows: True if any row collides."""
        return bool(self._colliding(configs, resting=resting, held=held, ignore=ignore, tolerance=tolerance).any())

    def _colliding(self, configs: dict, *, resting: Optional[dict], held: Optional[dict],
                   ignore: Sequence[str], tolerance: float = 0.0) -> np.ndarray:
        """collides() for each of N configurations at once: `configs` values are [dof] or
        [N, dof]; -> [N] bool."""
        if resting is None:  # the initial state: feeder parts are not there yet
            resting = {s.id: s.pose for s in self.scene.objects if not s.feeder}
        held = held or {}
        device = self._world.device
        hit = torch.zeros(max((len(np.atleast_2d(q)) for q in configs.values()), default=1),
                          dtype=torch.bool, device=device)
        clouds, tools = {}, {}  # name -> spheres [1 or N, S, 4]; robot -> tool poses [1 or N, 7]
        for robot in self.scene.robots:
            q = np.atleast_2d(configs.get(robot.id, np.asarray(robot.start)))
            clouds[robot.id], tools[robot.id] = self._fk_tensors(robot.id, q)
            if robot.id in configs:
                hit |= ~torch.as_tensor(self._static_clear_rows(robot.id, q, tolerance), device=device)
        for obj, (robot, ee_T_obj) in held.items():
            clouds[obj] = self._carried(obj, ee_T_obj, tools[robot])
            if self.scene.obstacles:  # (a world without obstacles has no scene collision checker)
                hit |= self._obstacle_depth(robot, clouds[obj]) > CLEARANCE + tolerance
        resting_spheres = [torch.as_tensor(self.object_spheres(obj, pose), device=device)
                           for obj, pose in resting.items() if obj not in held and obj not in ignore]
        moving = [name for name in clouds if name not in ignore]  # robots and held objects
        for i, a in enumerate(moving):
            if resting_spheres:  # resting objects may touch each other, not what moves
                hit |= sphere_clearance(clouds[a], torch.cat(resting_spheres)[None]) < -CLEARANCE - tolerance
            for b in moving[i + 1:]:
                if (a in held and held[a][0] == b) or (b in held and held[b][0] == a):
                    continue  # a robot and the object it holds
                hit |= sphere_clearance(clouds[a], clouds[b]) < -CLEARANCE - tolerance
        return hit.cpu().numpy()


def densify_trace(trace: torch.Tensor, tick_step: float) -> tuple[torch.Tensor, list[int]]:
    """Rows at most `tick_step` apart per joint, and each source row's dense index.
    Source rows land verbatim."""
    dense, mapping = [trace[0]], [0]
    for row in range(1, trace.shape[0]):
        steps = max(1, math.ceil(float((trace[row] - trace[row - 1]).abs().max()) / tick_step))
        dense += [trace[row - 1] + (trace[row] - trace[row - 1]) * (s / steps) for s in range(1, steps)]
        dense.append(trace[row])
        mapping.append(len(dense) - 1)
    return torch.stack(dense), mapping


def _reaches(tool: np.ndarray, pose: np.ndarray) -> bool:
    error = pose_error(tool, pose)
    return np.linalg.norm(error[:3]) <= IK_POSITION_TOLERANCE and np.linalg.norm(error[3:]) <= IK_ORIENTATION_TOLERANCE


@contextlib.contextmanager
def _tolerances(ik_config, position: float, orientation: float):
    """Tighter IK acceptance for one call: cuRobo otherwise accepts 5 mm / 0.05 rad and exits on
    the seed, and the planner shares the solo worlds' solvers."""
    saved = ik_config.position_tolerance, ik_config.orientation_tolerance
    ik_config.position_tolerance, ik_config.orientation_tolerance = position, orientation
    try:
        yield
    finally:
        ik_config.position_tolerance, ik_config.orientation_tolerance = saved
