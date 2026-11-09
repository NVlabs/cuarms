# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Pose, matrix, and joint-state conversions between numpy, torch, and cuRobo types.

Poses are cuRobo `Pose`s; vectors are [x, y, z, qw, qx, qy, qz]; quaternions are [w, x, y, z].
"""
from __future__ import annotations

from typing import Any, List, Optional

import numpy as np
import numpy.typing as npt
import torch
from curobo._src.state.state_joint_trajectory_ops import index_joint_state_dof
from curobo.types import JointState, Pose
from trimesh.transformations import quaternion_from_euler

Vector = npt.NDArray[np.floating[Any]]
Matrix = npt.NDArray[np.floating[Any]]
Quaternion = Vector  # [w, x, y, z]


def to_cpu(tensor: torch.Tensor) -> np.ndarray:
    """Convert a tensor to a CPU numpy array (no-op for non-tensors)."""
    if not isinstance(tensor, torch.Tensor):
        return np.asarray(tensor)
    return tensor.detach().cpu().numpy()


def quat_from_euler(roll: float = 0.0, pitch: float = 0.0, yaw: float = 0.0) -> Quaternion:
    """Return a quaternion [w, x, y, z] from Euler roll-pitch-yaw angles."""
    return quaternion_from_euler(roll, pitch, yaw)


def pose_from_matrix(matrix: Matrix) -> Pose:
    """Convert a 4x4 homogeneous matrix to a Pose."""
    return Pose.from_matrix(matrix)


def matrix_from_pose(pose: Pose) -> Matrix:
    """Convert a Pose to a 4x4 numpy homogeneous matrix."""
    [matrix] = pose.get_numpy_matrix()
    return matrix


def pose_from_vector(vector: Vector, **kwargs: Any) -> Pose:
    """Build a Pose from a 7-element [x, y, z, qw, qx, qy, qz] vector."""
    return Pose.from_list(vector, q_xyzw=False, **kwargs)


def to_pose(pose: Any, **kwargs: Any) -> Pose:
    """Coerce a matrix, list, array, or existing Pose into a Pose object."""
    if pose is None:
        return pose
    if isinstance(pose, Pose):
        return pose
    pose = np.array(pose)
    if pose.shape == (7,):
        return pose_from_vector(pose, **kwargs)
    if pose.shape == (4, 4):
        return pose_from_matrix(pose, **kwargs)
    raise NotImplementedError(pose)


def to_matrix(pose: Any) -> Matrix:
    """Convert any pose-like value to a 4x4 numpy homogeneous matrix."""
    return matrix_from_pose(to_pose(pose))


def create_position(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Vector:
    """Return a 3D position vector from x, y, z components."""
    return np.array([x, y, z])


create_quaternion = quat_from_euler


def pose_from_pos_quat(
    position: Optional[Vector] = None, quaternion: Optional[Vector] = None, **kwargs: Any
) -> Pose:
    """Build a Pose from an optional position and quaternion, defaulting to identity."""
    if position is None:
        position = create_position()
    if quaternion is None:
        quaternion = create_quaternion()
    return to_pose(np.concatenate([position, quaternion]), **kwargs)


def create_pose(
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    roll: float = 0.0,
    pitch: float = 0.0,
    yaw: float = 0.0,
    **kwargs,
) -> Pose:
    """Create a Pose from position (x, y, z) and Euler angles (roll, pitch, yaw)."""
    position = create_position(x, y, z)
    quaternion = create_quaternion(roll, pitch, yaw)
    return pose_from_pos_quat(position, quaternion, **kwargs)


def unit_pose(**kwargs: Any) -> Pose:
    """Return an identity Pose (zero translation, no rotation)."""
    return create_pose(**kwargs)


def extract_joint_state(
    joint_state: Optional[JointState], joints: List[str]
) -> Optional[JointState]:
    """Return a JointState containing only the specified joints, or None if input is None.

    When ``joints`` already matches the input's joint names, the input is returned
    as-is (not a copy) — treat the result as read-only.
    """
    if joint_state is None:
        return joint_state
    if list(joints) == list(joint_state.joint_names):
        return joint_state
    indices = torch.as_tensor(
        list(map(joint_state.joint_names.index, joints)), device=joint_state.position.device
    )
    result = index_joint_state_dof(joint_state, indices)
    result.dt = joint_state.dt
    return result
