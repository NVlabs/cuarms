# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""One arm's validity against its fixed scene, computed through batched cuRobo FK.

`StaticValidity` checks joint limits, self-collision, and the fixed obstacles for roadmap
configurations and held objects.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, Optional

import torch

from curobo.types import JointState

from cuarms.config import AdapterConfig, Config
from cuarms.profiling import phase, phase_detail_enabled


@dataclass(frozen=True)
class FixedScene:
    """Exact cuRobo fixed-scene queries for moving collision spheres."""

    world: Any  # a cuarms.world.world.World
    names: tuple[str, ...]
    allowed_penetration: float = 0.001
    pairs: Optional[frozenset[frozenset[str]]] = None
    chunk: int = 65536

    def __post_init__(self) -> None:
        missing = set(self.names) - set(self.world.object_names)
        if missing:
            raise ValueError(f"fixed scene objects missing from world: {sorted(missing)}")
        if self.allowed_penetration < 0.0:
            raise ValueError("allowed_penetration must be nonnegative")
        if self.chunk < 1:
            raise ValueError("chunk must be positive")

    def obstacles_for(self, moving: str) -> tuple[str, ...]:
        if self.pairs is None:
            return self.names
        return tuple(
            name for name in self.names
            if frozenset((moving, name)) in self.pairs
        )

    def clear(
        self,
        spheres: torch.Tensor,
        *,
        moving: Optional[str] = None,
        obstacles: Optional[tuple[str, ...]] = None,
    ) -> torch.Tensor:
        """Return one Boolean per leading sphere row."""
        if (moving is None) == (obstacles is None):
            raise ValueError("pass exactly one of moving or obstacles")
        checked = self.obstacles_for(moving) if obstacles is None else obstacles
        rows = spheres.shape[0]
        if not checked:
            return torch.ones(rows, dtype=torch.bool, device=spheres.device)
        unknown = set(checked) - set(self.names)
        if unknown:
            raise ValueError(f"objects outside fixed scene: {sorted(unknown)}")
        out = torch.empty(rows, dtype=torch.bool, device=spheres.device)
        with self.world.active_context():
            self.world.enable_objects_active(list(checked))
            for start in range(0, rows, self.chunk):
                block = spheres[start : start + self.chunk]
                depth = self.world.get_sphere_distances(block)
                out[start : start + block.shape[0]] = (
                    depth.amax(dim=-1) <= self.allowed_penetration
                ).to(out.device)
        return out


@dataclass(frozen=True)
class StaticValidity:
    """Roadmap configuration and held-object checks for one fixed scene."""

    check_rows: Callable
    scene: FixedScene
    held_objects: Mapping[int, str]
    arm_clear: Optional[Callable[[torch.Tensor], torch.Tensor]] = None

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        with phase("collision/static-query"):
            return self.check_rows(q, False, self.arm_valid)

    def check_configs(self, q: torch.Tensor) -> "_CheckedConfigs":
        """Check configurations and return their kinematic geometry."""
        return self.check_rows(q, True, None)

    def check(self, q: torch.Tensor) -> "_CheckedConfigs":
        """Check configurations and the fixed scene in one FK pass."""
        with phase("collision/static-query"):
            return self.check_rows(q, True, self.arm_valid)

    def arm_valid(self, spheres: torch.Tensor) -> torch.Tensor:
        """Check composed-world arm spheres against this fixed scene."""
        if self.arm_clear is not None:
            return self.arm_clear(spheres).to(spheres.device)
        return self.scene.clear(spheres, obstacles=self.scene.names)

    def held(self, op: int, spheres: torch.Tensor) -> torch.Tensor:
        return self.scene.clear(spheres, obstacles=self.held_obstacles(op))

    def held_obstacles(self, op: int) -> tuple[str, ...]:
        """The fixed-scene objects the object held in `op` is checked against."""
        try:
            obj = self.held_objects[op]
        except KeyError as error:
            raise KeyError(f"held operation {op} has no object") from error
        return self.scene.obstacles_for(obj)


def arm_sphere_indices(world, arm: str) -> torch.Tensor:
    """Return flat sphere indices for one arm."""
    prefix = f"{arm}_" if len(world.arms) > 1 else ""
    pieces = [
        world.get_sphere_indices(link)
        for link in world.all_links
        if not prefix or link.startswith(prefix)
    ]
    return torch.cat([p for p in pieces if p.numel()]).to(torch.long)


def joint_vector(world) -> torch.Tensor:
    """Return the world's current full joint vector."""
    return world.reorder_joint_state(world.get_joint_state()).position.reshape(-1)


def make_arm_fk(world, arm: str, fk_chunk: Optional[int] = None):
    """Build a batched FK closure for one arm.

    The world's joint state must stay fixed while the closure is used.
    """
    fk_chunk = AdapterConfig().fk_chunk if fk_chunk is None else fk_chunk
    device = world.device
    arm_joints = world.get_arm_joints(arm)
    arm_idx = torch.tensor(
        world.active_joint_indices(arm_joints), dtype=torch.long, device=device
    )
    sphere_idx = arm_sphere_indices(world, arm).to(device)
    base = joint_vector(world).to(device)
    full_buffer = base.unsqueeze(0).repeat(fk_chunk, 1)
    tool_link = world.get_tool_link(arm)
    joint_names = world.active_joints

    def fk(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Preallocated outputs: accumulating chunk results and cat-ing at the
        # end doubles peak memory (the OOM site on dense roadmaps).
        total = q.shape[0]
        spheres = torch.empty(
            total, int(sphere_idx.shape[0]), 4, device=device, dtype=torch.float32
        )
        tools = torch.empty(total, 7, device=device, dtype=torch.float32)
        for start in range(0, total, fk_chunk):
            chunk = q[start : start + fk_chunk].to(
                device=device, dtype=torch.float32
            )
            full = full_buffer[: chunk.shape[0]]
            full[:, arm_idx] = chunk
            js = JointState.from_position(full, joint_names=joint_names)
            kin = world.compute_kinematics(js)
            end = start + chunk.shape[0]
            spheres[start:end] = kin.robot_spheres.squeeze(1)[:, sphere_idx]
            pose = kin.tool_poses.to_dict()[tool_link]
            tools[start:end] = torch.cat(
                [pose.position.reshape(-1, 3), pose.quaternion.reshape(-1, 4)],
                dim=-1,
            )
        return spheres, tools

    return fk


@dataclass(frozen=True)
class _CheckedConfigs:
    valid: torch.Tensor
    spheres: torch.Tensor
    tools: torch.Tensor


def _check_configs(
    world,
    arm_idx: torch.Tensor,
    sphere_idx: torch.Tensor,
    tool_link: str,
    full_buffer: torch.Tensor,
    chunk: int,
    q: torch.Tensor,
    keep_geometry: bool,
    arm_clear: Optional[Callable[[torch.Tensor], torch.Tensor]],
):
    """Check bounds, self collision, and optionally the exact scene."""
    total = q.shape[0]
    valid = torch.empty(total, dtype=torch.bool, device=world.device)
    spheres = tools = None
    if keep_geometry:
        spheres = torch.empty(
            total, sphere_idx.numel(), 4, dtype=torch.float32, device=world.device
        )
        tools = torch.empty(total, 7, dtype=torch.float32, device=world.device)
    checker = world.collision_checker
    for start in range(0, total, chunk):
        part = q[start : start + chunk].to(device=world.device, dtype=torch.float32)
        full = full_buffer[: part.shape[0]]
        full[:, arm_idx] = part
        joints = JointState.from_position(full, joint_names=world.active_joints)
        kin = world.compute_kinematics(joints)
        rows = slice(start, start + part.shape[0])
        robot_spheres = kin.robot_spheres
        arm_spheres = robot_spheres.squeeze(1)[:, sphere_idx]
        with phase("collision/static") if phase_detail_enabled() else nullcontext():
            cost = checker.get_bound(full.unsqueeze(1)).sum(-1)
            if checker.self_collision_cost is not None:
                cost += checker.get_self_collision(robot_spheres).sum(-1)
            valid[rows] = cost.reshape(-1) == 0
            if arm_clear is not None:
                valid[rows] &= arm_clear(arm_spheres).to(valid.device)
        if keep_geometry:
            spheres[rows] = arm_spheres
            pose = kin.tool_poses.to_dict()[tool_link]
            tools[rows] = torch.cat(
                [pose.position.reshape(-1, 3), pose.quaternion.reshape(-1, 4)],
                dim=-1,
            )
    return _CheckedConfigs(valid, spheres, tools) if keep_geometry else valid


def make_fixed_scene_validity(
    world,
    arm: str,
    allowed_penetration: float,
    fk_chunk: Optional[int] = None,
    *,
    scene: Optional[FixedScene] = None,
    held_objects: Optional[Mapping[int, str]] = None,
    arm_clear: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> StaticValidity:
    """Check bounds, self-collision, and the exact fixed scene in one FK."""
    chunk = AdapterConfig().fk_chunk if fk_chunk is None else fk_chunk
    device = world.device
    arm_idx = torch.tensor(
        world.active_joint_indices(world.get_arm_joints(arm)),
        dtype=torch.long,
        device=device,
    )
    if scene is None:
        scene = FixedScene(world, tuple(world.obstacle_names), allowed_penetration)
    check_rows = partial(
        _check_configs,
        world,
        arm_idx,
        arm_sphere_indices(world, arm).to(device),
        world.get_tool_link(arm),
        joint_vector(world)
        .to(device=device, dtype=torch.float32)
        .unsqueeze(0)
        .repeat(chunk, 1),
        chunk,
    )
    return StaticValidity(
        check_rows,
        scene,
        held_objects or {},
        arm_clear,
    )


def fixed_scene_validity(solo, config: Config) -> StaticValidity:
    """An isolated arm world's one fixed-scene validity, cached on the world so its
    roadmap and an application's skill checks share it."""
    key = (config.preflight.allowed_object_penetration, config.adapter.fk_chunk)
    cache = solo.__dict__.setdefault("_fixed_scene_validity", {})
    if key not in cache:
        cache[key] = make_fixed_scene_validity(solo, solo.arms[0], key[0], fk_chunk=key[1])
    return cache[key]
