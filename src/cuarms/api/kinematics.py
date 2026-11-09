# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Arm kinematics, fixed-scene checks, and pose math for the API, without the planner core.

    fk = arm_fk(world, arm)            # q [N, dof] -> (collision spheres [N, S, 4], tool poses [N, 7])
    clear = scene_check(world, arm)    # q [N, dof] -> [N] bool: joint limits, self-collision, obstacles

Other joints stay at the world's current state. Poses are (x, y, z, qw, qx, qy, qz).
The checks match the planner's own fixed-scene validity (the same cuRobo queries and the
same allowed penetration), so a configuration this accepts the planner accepts too.

The pose math below is the API's one copy. The core keeps its own in cuarms.spheres, so
these API modules also work in an install without the core.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

ALLOWED_PENETRATION = 0.001  # m, as the planner's preflight
CHUNK = 65536  # configurations per cuRobo kinematics call


def _arm_layout(world, arm: str):
    """(arm joint indices in the full joint vector, the arm's sphere indices, the full joint vector)."""
    device = world.device
    joints = torch.tensor(world.active_joint_indices(world.get_arm_joints(arm)), dtype=torch.long, device=device)
    prefix = f"{arm}_" if len(world.arms) > 1 else ""
    pieces = [world.get_sphere_indices(link) for link in world.all_links if not prefix or link.startswith(prefix)]
    spheres = torch.cat([p for p in pieces if p.numel()]).to(device=device, dtype=torch.long)
    full = world.reorder_joint_state(world.get_joint_state()).position.reshape(-1).to(device=device, dtype=torch.float32)
    return joints, spheres, full


def _kinematics(world, joints: torch.Tensor, full: torch.Tensor, q: torch.Tensor):
    from curobo.types import JointState

    rows = full.unsqueeze(0).repeat(q.shape[0], 1)
    rows[:, joints] = q.to(device=world.device, dtype=torch.float32)
    return rows, world.compute_kinematics(JointState.from_position(rows, joint_names=world.active_joints))


def arm_fk(world, arm: str) -> Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Batched FK for one arm: q [N, dof] -> (spheres [N, S, 4], tool poses [N, 7])."""
    joints, sphere_idx, full = _arm_layout(world, arm)
    tool = world.get_tool_link(arm)

    def fk(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        spheres, tools = [], []
        for start in range(0, q.shape[0], CHUNK):
            _, kin = _kinematics(world, joints, full, q[start:start + CHUNK])
            spheres.append(kin.robot_spheres.squeeze(1)[:, sphere_idx])
            pose = kin.tool_poses.to_dict()[tool]
            tools.append(torch.cat([pose.position.reshape(-1, 3), pose.quaternion.reshape(-1, 4)], dim=-1))
        return torch.cat(spheres), torch.cat(tools)

    return fk


def scene_check(world, arm: str, allowed_penetration: float = ALLOWED_PENETRATION) -> Callable[[torch.Tensor], torch.Tensor]:
    """q [N, dof] -> [N] bool: within joint limits, free of self-collision, and clear of every
    obstacle in `world` (penetration at most `allowed_penetration`)."""
    joints, sphere_idx, full = _arm_layout(world, arm)
    checker = world.collision_checker
    obstacles = list(world.obstacle_names)

    def check(q: torch.Tensor) -> torch.Tensor:
        valid = torch.empty(q.shape[0], dtype=torch.bool, device=world.device)
        for start in range(0, q.shape[0], CHUNK):
            rows, kin = _kinematics(world, joints, full, q[start:start + CHUNK])
            block = slice(start, start + rows.shape[0])
            cost = checker.get_bound(rows.unsqueeze(1)).sum(-1)
            if checker.self_collision_cost is not None:
                cost += checker.get_self_collision(kin.robot_spheres).sum(-1)
            ok = cost.reshape(-1) == 0
            if obstacles:
                with world.active_context():
                    world.enable_objects_active(obstacles)
                    depth = world.get_sphere_distances(kin.robot_spheres.squeeze(1)[:, sphere_idx])
                ok &= (depth.amax(dim=-1) <= allowed_penetration).to(ok.device)
            valid[block] = ok
        return valid

    return check


def quaternion_rotate(quat: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Rotate points [..., S, 3] by unit quaternions [..., 4] (wxyz)."""
    w = quat[..., 0:1].unsqueeze(-2)
    xyz = quat[..., 1:4].unsqueeze(-2)
    t = 2.0 * torch.cross(xyz.expand_as(points), points, dim=-1)
    return points + w * t + torch.cross(xyz.expand_as(t), t, dim=-1)


def transform_spheres(pose: torch.Tensor, spheres: torch.Tensor) -> torch.Tensor:
    """Apply poses [..., 7] to local-frame spheres [S, 4] -> [..., S, 4]."""
    centers = quaternion_rotate(pose[..., 3:7], spheres[..., :3].expand(*pose.shape[:-1], -1, -1))
    centers = centers + pose[..., :3].unsqueeze(-2)
    radii = spheres[..., 3:4].expand(*pose.shape[:-1], -1, -1)
    return torch.cat([centers, radii], dim=-1)


def sphere_clearance(a: torch.Tensor, b: torch.Tensor, *, chunk: int = 1 << 22) -> torch.Tensor:
    """Least surface distance between sphere sets a [N | 1, Sa, 4] and b [N | 1, Sb, 4], per row
    (broadcast) -> [N] (negative: penetration; inf without a pair). Spheres of radius <= 0 are
    padding. Exact differences: cdist's matrix-product form runs in TF32 once cuRobo is loaded.
    `chunk`: sphere pairs measured at once."""
    rows = max(len(a), len(b))
    step = max(1, chunk // max(1, a.shape[1] * b.shape[1]))
    out = []
    for start in range(0, rows, step):
        x = a if len(a) == 1 else a[start:start + step]
        y = b if len(b) == 1 else b[start:start + step]
        gap = (x[:, :, None, :3] - y[:, None, :, :3]).norm(dim=-1) - x[:, :, None, 3] - y[:, None, :, 3]
        gap = torch.where((x[:, :, None, 3] > 0) & (y[:, None, :, 3] > 0), gap, torch.inf)
        out.append(gap.flatten(1).amin(1) if gap.shape[1] * gap.shape[2]
                   else torch.full((len(gap),), torch.inf, device=gap.device))
    return torch.cat(out) if out else torch.zeros(0, device=a.device)


def compose_pose(parent: torch.Tensor, child: torch.Tensor) -> torch.Tensor:
    """parent [..., 7] o child [7] -> [..., 7] (child expressed in the parent frame)."""
    child = child.expand(*parent.shape[:-1], 7)
    pw, pv = parent[..., 3:4], parent[..., 4:7]
    cw, cv = child[..., 3:4], child[..., 4:7]
    w = pw * cw - (pv * cv).sum(-1, keepdim=True)
    v = pw * cv + cw * pv + torch.cross(pv, cv, dim=-1)
    position = parent[..., :3] + quaternion_rotate(parent[..., 3:7], child[..., :3].unsqueeze(-2)).squeeze(-2)
    return torch.cat([position, w, v], dim=-1)


def invert_pose(pose: torch.Tensor) -> torch.Tensor:
    """The inverse of one pose [7]."""
    q = pose[3:] * torch.tensor([1.0, -1.0, -1.0, -1.0], dtype=pose.dtype)
    return torch.cat([-quaternion_rotate(q, pose[:3][None])[0], q])


def pose_error(current, goal) -> np.ndarray:
    """[dx, dy, dz, rx, ry, rz]: the translation and rotation vector taking `current` to `goal`."""
    current, goal = np.asarray(current, dtype=np.float64), np.asarray(goal, dtype=np.float64)
    q = _quaternion_multiply(goal[3:], current[3:] * np.array([1, -1, -1, -1]))
    if q[0] < 0:
        q = -q
    angle = 2 * np.arctan2(np.linalg.norm(q[1:]), q[0])
    axis = q[1:] / max(np.linalg.norm(q[1:]), 1e-12)
    return np.concatenate([goal[:3] - current[:3], axis * angle])


def pose_distance(a, b) -> tuple[float, float]:
    """The distance (m) and rotation angle (rad) between two poses."""
    error = pose_error(a, b)
    return float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))


def interpolate_pose(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    """The pose `alpha` of the way from a to b: linear in position, slerp in rotation."""
    qa, qb = a[3:], b[3:]
    if np.dot(qa, qb) < 0:
        qb = -qb
    dot = np.clip(np.dot(qa, qb), -1.0, 1.0)
    if dot > 0.9995:
        q = qa + alpha * (qb - qa)
    else:
        theta = np.arccos(dot)
        q = (np.sin((1 - alpha) * theta) * qa + np.sin(alpha * theta) * qb) / np.sin(theta)
    return np.concatenate([a[:3] + alpha * (b[:3] - a[:3]), q / np.linalg.norm(q)])


def rotation_matrix(wxyz) -> np.ndarray:
    """The [3, 3] rotation of a unit quaternion (qw, qx, qy, qz)."""
    w, x, y, z = wxyz
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def pose_matrix(pose) -> np.ndarray:
    """(x, y, z, qw, qx, qy, qz) -> homogeneous [4, 4] (the quaternion normalized)."""
    p = np.asarray(pose, dtype=float)
    m = np.eye(4)
    m[:3, :3] = rotation_matrix(p[3:] / np.linalg.norm(p[3:]))
    m[:3, 3] = p[:3]
    return m


def _quaternion_multiply(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
