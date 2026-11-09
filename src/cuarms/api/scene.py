# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Scene description: robots, static obstacles, and movable objects.

A Scene is plain data (JSON via to_dict / from_dict). The functions below are
the one place that turns it into geometry: the cuRobo-backed World cuArms plans
in, each robot's isolated world for roadmap validity, object collision spheres,
and support queries. Poses are 7-tuples (x, y, z, qw, qx, qy, qz) in the world
frame; joint values are radians in each robot's cspace order.
"""
from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from cuarms.api import robots as robot_models
from cuarms.api.kinematics import rotation_matrix

Pose7 = tuple[float, float, float, float, float, float, float]

# An object rests on what lies within this gap below its bottom face (task planners'
# scenes may rest objects ~10 mm above their surfaces).
CONTACT_GAP = 0.015  # m


@dataclass(frozen=True)
class Robot:
    id: str
    model: str  # "franka", or a cuRobo config or URDF path (cuarms.api.robots)
    base: Pose7
    start: tuple[float, ...]


@dataclass(frozen=True)
class Box:
    id: str
    size: tuple[float, float, float]  # x, y, z extents (m)
    pose: Pose7
    feeder: bool = False  # objects only: a part supplied by a feeder (below)
    color: Optional[tuple[float, float, float]] = None  # sRGB in [0, 1]; None: the renderer's choice


@dataclass(frozen=True)
class Mesh:
    id: str
    path: str
    pose: Pose7
    feeder: bool = False  # objects only: a part supplied by a feeder (below)
    color: Optional[tuple[float, float, float]] = None  # sRGB in [0, 1]; None: the renderer's choice


# A feeder object (an assembly part, as in the MRMG benchmark) is absent until a robot
# grasps it: a feeder supplies it at `pose` at that moment. Any object stays wherever it is
# released.


Shape = Box | Mesh


@dataclass(frozen=True)
class Collision:
    """The scene's collision contract: the planner keeps robots `clearance` apart, the
    validator grades plans by `tolerance` and `resolution`, and Geometry.trace_clear
    checks traces at that resolution. The planner checks its own sphere model at its
    own tick, so validate a plan to know it meets the contract.

    The planner merges each motion's swept spheres into voxels of `swept_voxel`; a voxel
    much larger than the scene's thinnest parts makes neighbouring parts look occupied
    (false conflicts), so scenes with centimetre-thin parts lower it."""

    tolerance: float = 0.006  # m, sphere-model penetration tolerated
    resolution: float = 0.02  # rad, max joint change between checked configurations
    clearance: float = 0.005  # m, gap the planner keeps between robots and what they hold
    swept_voxel: float = 0.06  # m, voxel size of the planner's swept volumes


@dataclass(frozen=True)
class Scene:
    robots: tuple[Robot, ...]
    obstacles: tuple[Shape, ...] = ()
    objects: tuple[Shape, ...] = ()  # movable: graspable by actions
    collision: Collision = Collision()

    def __post_init__(self) -> None:
        ids = [r.id for r in self.robots] + [s.id for s in self.obstacles + self.objects]
        if len(set(ids)) != len(ids):
            raise ValueError(f"scene ids must be unique: {ids}")

    def robot_index(self, robot: str) -> int:
        return [r.id for r in self.robots].index(robot)

    def shape(self, name: str) -> Shape:
        return next(s for s in self.obstacles + self.objects if s.id == name)

    def same_cell(self, other: "Scene") -> bool:
        """Whether `other` is an instance of this scene's cell: the same robots on the same
        bases, obstacles, and collision contract (the robots' starts and the objects may differ)."""
        robots = [tuple(dataclasses.replace(r, start=()) for r in scene.robots) for scene in (self, other)]
        return robots[0] == robots[1] and self.obstacles == other.obstacles and self.collision == other.collision

    def to_dict(self) -> dict:
        def shape(s):
            fields = dataclasses.asdict(s)
            for name in ("feeder", "color"):
                if not fields[name]:
                    del fields[name]  # the default; keeps ordinary scenes' JSON unchanged
            return {"type": "box" if isinstance(s, Box) else "mesh", **fields}
        data = {"robots": [dataclasses.asdict(r) for r in self.robots],
                "obstacles": [shape(s) for s in self.obstacles],
                "objects": [shape(s) for s in self.objects]}
        if self.collision != Collision():
            data["collision"] = dataclasses.asdict(self.collision)  # ordinary scenes' JSON unchanged
        return data

    def exported(self, directory: str | Path) -> "Scene":
        """This scene with its robot models and mesh files copied into `directory` and every
        path relative to it: a self-contained problem directory (load it with `root=directory`)."""
        import shutil

        models: dict[str, str] = {}
        for robot in self.robots:
            if robot.model not in models:
                name = re.sub(r"-[0-9a-f]{12}$", "", Path(robot.model).stem)  # without save_config's hash
                models[robot.model] = robot_models.export_model(robot.model, Path(directory), name)

        def local(shape):
            if not isinstance(shape, Mesh) or not Path(shape.path).is_absolute():
                return shape
            dest = Path("meshes") / f"{shape.id}{Path(shape.path).suffix}"
            (Path(directory) / dest).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(shape.path, Path(directory) / dest)
            return dataclasses.replace(shape, path=str(dest))
        return dataclasses.replace(
            self, robots=tuple(dataclasses.replace(r, model=models[r.model]) for r in self.robots),
            obstacles=tuple(local(s) for s in self.obstacles), objects=tuple(local(s) for s in self.objects))

    @staticmethod
    def from_dict(data: dict, root: str | Path | None = None) -> "Scene":
        """`root`: the directory relative robot-model and mesh paths are relative to (that
        of the file `data` came from); without it they stay relative to the working directory."""
        def located(path: str) -> str:
            return path if root is None or path == robot_models.FRANKA else str(Path(root) / path)

        def shape(d):
            d = dict(d)
            kind = d.pop("type")
            fields = {k: tuple(v) if isinstance(v, list) else v for k, v in d.items()}
            return Box(**fields) if kind == "box" else Mesh(**dict(fields, path=located(fields["path"])))
        robots = tuple(Robot(r["id"], located(r["model"]), tuple(r["base"]), tuple(r["start"]))
                       for r in data["robots"])
        return Scene(robots, tuple(shape(s) for s in data["obstacles"]),
                     tuple(shape(s) for s in data["objects"]), Collision(**data.get("collision", {})))


# Worlds.


def _curobo_pose(pose: Pose7):
    from curobo.types import Pose

    return Pose(position=torch.tensor([pose[:3]], dtype=torch.float32),
                quaternion=torch.tensor([pose[3:]], dtype=torch.float32))


# A graspable box at most this thin gets a regular sphere grid: the default random surface
# fit leaves gaps along it and differs between processes.
GRID_FIT_THICKNESS = 0.02  # m


def _box_grid(size, padding: float) -> torch.Tensor:
    """Spheres [S, 4] of radius min(size)/2 one radius apart along the box (fit padding added)."""
    radius = min(size) / 2.0
    axes = []
    for extent in size:
        span = max(extent - 2.0 * radius, 0.0)
        axes.append(torch.linspace(-span / 2.0, span / 2.0, int(np.ceil(span / radius)) + 1))
    grid = torch.cartesian_prod(*axes).reshape(-1, 3)
    return torch.cat([grid, torch.full((len(grid), 1), radius + padding)], dim=1).to(torch.float32)


def _world_object(shape: Shape, movable: bool):
    import trimesh

    from cuarms.world.objects import CuboidObject, GraspConfig, MeshObject

    kwargs = {"grasp_config": GraspConfig()} if movable else {}  # movable == graspable
    if isinstance(shape, Box):
        width, depth, height = shape.size
        body = CuboidObject(shape.id, width=width, depth=depth, height=height,
                            pose=_curobo_pose(shape.pose), **kwargs)
        if movable and min(shape.size) <= GRID_FIT_THICKNESS:
            body.spheres_tensor = _box_grid(shape.size, body.sphere_config.surface_radius)  # the cached fit
        return body
    return MeshObject(shape.id, mesh=trimesh.load(shape.path, force="mesh"),
                      pose=_curobo_pose(shape.pose), **kwargs)


def set_start(world, robots) -> None:
    """Put `world`'s robots at their starts (their grippers open)."""
    for robot, arm in zip(robots, world.arms, strict=True):
        world.set_joint_positions(world.get_arm_joints(arm), list(robot.start))
        fingers = world.get_finger_joints(arm)
        if fingers:
            _closed, opened = world.get_finger_limits(fingers)
            if opened:
                world.set_joint_positions(fingers, opened)


def build_world(scene: Scene, visual: bool = False):
    """The composed multi-arm World with every obstacle and object (`visual`: also load
    the robots' visual meshes, for rendering)."""
    from cuarms.world.world import World

    config = robot_models.compose([r.model for r in scene.robots], [_curobo_pose(r.base) for r in scene.robots])
    objects = [_world_object(s, movable=False) for s in scene.obstacles]
    objects += [_world_object(s, movable=True) for s in scene.objects]
    world = World(config, objects, use_cuda_graph=False, load_visual_meshes=visual,
                  collision_cache={"obb": len(objects) + 2})
    set_start(world, scene.robots)
    return world


def build_solo_world(scene: Scene, index: int):
    """One robot alone with the static obstacles, for roadmap validity."""
    from cuarms.world.world import World

    robot = scene.robots[index]
    config = robot_models.compose([robot.model], [_curobo_pose(robot.base)])
    world = World(config, [_world_object(s, movable=False) for s in scene.obstacles],
                  use_cuda_graph=True, standalone_ik=True, self_collision_check=True,
                  num_trajopt_seeds=1, load_visual_meshes=False)
    _ = world.collision_checker  # materialize before another build replaces the URDF
    set_start(world, [robot])
    return world


# Object geometry and contacts.


def object_spheres(world, obj: str) -> torch.Tensor:
    """Object-frame collision spheres [S, 4] of a movable object (fit padding removed)."""
    body = world.get_object(obj)
    spheres = body.spheres_tensor.cpu().to(torch.float32).clone()
    padding = getattr(getattr(body, "sphere_config", None), "surface_radius", 0.0)
    if padding:
        spheres[:, 3] -= padding
    return spheres


def surface_distance(shape: Shape, pose, points: np.ndarray) -> np.ndarray:
    """Distance from world points [N, 3] to the surface of `shape` at `pose` (negative inside)."""
    local = (np.asarray(points) - np.asarray(pose[:3])) @ rotation_matrix(pose[3:])
    if isinstance(shape, Box):
        q = np.abs(local) - np.asarray(shape.size) / 2.0
        outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
        return outside + np.minimum(q.max(axis=1), 0.0)
    import trimesh

    return -trimesh.proximity.signed_distance(trimesh.load(shape.path, force="mesh"), local)


def support_probes(shape: Shape, pose) -> np.ndarray:
    """World points [N, 3] under a shape at `pose`: the center and the corners (inset 10%) of
    its bounding box's lowest face in the world, at depths 0 to CONTACT_GAP below it."""
    if isinstance(shape, Box):
        low, high = -np.asarray(shape.size) / 2.0, np.asarray(shape.size) / 2.0
    else:
        import trimesh

        low, high = trimesh.load(shape.path, force="mesh").bounds
    corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
    world = corners @ rotation_matrix(pose[3:]).T + np.asarray(pose[:3])
    bottom = world[world[:, 2] <= world[:, 2].min() + 1e-4]  # a face, an edge, or a corner
    center = bottom.mean(axis=0)
    points = np.vstack([center, center + 0.9 * (bottom - center)])
    return np.vstack([points - [0.0, 0.0, depth] for depth in np.linspace(0.0, CONTACT_GAP, 4)])


def supports(scene: Scene, obj: str, pose, resting: dict) -> tuple[str, ...]:
    """Obstacles and resting objects that hold `obj` up at `pose`: those containing a point
    up to CONTACT_GAP below its lowest face (gravity is -z). Side neighbors never count."""
    probes = support_probes(scene.shape(obj), pose)
    others = [(s, s.pose) for s in scene.obstacles]
    others += [(scene.shape(name), p) for name, p in resting.items() if name != obj]
    return tuple(s.id for s, p in others if float(surface_distance(s, np.asarray(p), probes).min()) <= 0.0)
