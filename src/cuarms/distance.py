# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Distance metrics between robot configurations.

Metrics: "joint", "joint-l1", "ee" (tool-frame translation + 0.1 x rotation), "ee-position",
"ee-rotation", "sphere" (volume-weighted motion of every robot sphere), and "ee-sphere" (hand
spheres only). A CostModel prices the non-joint metrics with the per-arm distance function
built here (`CostConfig.distance_metric`).
"""
from __future__ import annotations

from typing import Any, Optional

import torch
from curobo.types import JointState


def _interpolate_joint_positions(
    joint_state1: JointState, joint_state2: JointState, num_steps: int
) -> JointState:
    """Linearly interpolate position between two same-shape JointStates at
    ``num_steps + 1`` points and return a flattened ``[B*(num_steps+1)]``
    JointState. Index ``i=0`` is ``joint_state1`` and ``i=num_steps`` is
    ``joint_state2``; intermediate indices subdivide the straight-line path
    in joint space at equal alpha.
    """
    if list(joint_state1.joint_names) != list(joint_state2.joint_names):
        raise ValueError(
            f"_interpolate_joint_positions: joint-name order differs "
            f"{list(joint_state1.joint_names)} vs {list(joint_state2.joint_names)}"
        )
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1, got {num_steps}")
    p1 = joint_state1.position  # [B, D]
    p2 = joint_state2.position  # [B, D]
    alphas = torch.linspace(0.0, 1.0, num_steps + 1, device=p1.device).view(1, -1, 1)
    interp = p1.unsqueeze(1) + alphas * (p2 - p1).unsqueeze(1)  # [B, N+1, D]
    return JointState.from_position(
        interp.reshape(-1, p1.shape[-1]), joint_names=list(joint_state1.joint_names)
    )


def compute_joint_distances(
    joint_state1: JointState,
    joint_state2: JointState,
    num_steps: int = 1,
    **kwargs: Any,
) -> torch.Tensor:
    """Per-pair joint-space distance between two same-size joint states.

    Mirrors :func:`compute_ee_distances` but on the raw joint vectors rather
    than the tool-link positions. ``joint_state1`` and ``joint_state2`` must
    have matching batch size ``B``; returns a ``[B]`` tensor of L2 distances
    between their joint positions. ``**kwargs`` is forwarded to
    ``torch.norm`` so callers can swap in a different ``p``-norm if needed.

    ``num_steps`` is accepted for API parity with :func:`compute_ee_distances`
    and :func:`compute_sphere_distances` but is a no-op here: the interpolated
    path is a straight line in joint space, so the sum of ``num_steps``
    segment norms collapses to the endpoint norm for any ``num_steps >= 1``.
    """
    if joint_state1.position.shape != joint_state2.position.shape:
        raise ValueError(
            f"compute_joint_distances: joint states differ in shape "
            f"{tuple(joint_state1.position.shape)} vs {tuple(joint_state2.position.shape)}"
        )
    if list(joint_state1.joint_names) != list(joint_state2.joint_names):
        raise ValueError(
            f"compute_joint_distances: joint-name order differs "
            f"{list(joint_state1.joint_names)} vs {list(joint_state2.joint_names)}"
        )
    if joint_state1.position.shape[0] == 0:
        return torch.zeros(0, device=joint_state1.position.device)
    return torch.norm(joint_state2.position - joint_state1.position, dim=1, **kwargs)


def compute_ee_distances(
    world: Any,
    joint_state1: JointState,
    joint_state2: JointState,
    num_steps: int = 1,
    position_weight: float = 1.0,
    orientation_weight: float = 0.1,
    tool_link: Optional[str] = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Per-pair end-effector distance between two same-size joint states.

    Linearly interpolates ``num_steps + 1`` joint configurations along the
    straight-line path from ``joint_state1`` to ``joint_state2`` in joint
    space, runs batched FK on the flattened ``B*(num_steps+1)`` batch,
    then sums the per-segment translation and orientation deltas to form a
    discrete arc-length distance per pair. Returns
    ``position_weight * d_pos + orientation_weight * d_ori`` as a ``[B]``
    tensor. ``num_steps=1`` reproduces the original endpoint-only metric.
    ``tool_link`` names the measured tool frame; it is REQUIRED on worlds with
    more than one tool frame (a silent frame-0 default measured the wrong,
    often stationary, arm on multi-arm worlds). ``**kwargs`` is forwarded to
    ``torch.norm``.
    """
    if joint_state1.position.shape != joint_state2.position.shape:
        raise ValueError(
            f"compute_ee_distance: joint states differ in shape "
            f"{tuple(joint_state1.position.shape)} vs {tuple(joint_state2.position.shape)}"
        )
    B = joint_state1.position.shape[0]
    if B == 0:
        return torch.zeros(0, device=joint_state1.position.device)
    frames = list(world.tool_frames)
    if tool_link is None:
        if len(frames) != 1:
            raise ValueError(
                f"compute_ee_distances: world has {len(frames)} tool frames"
                f" {frames} — pass tool_link to select the measured arm"
            )
        frame = 0
    else:
        frame = frames.index(tool_link)
    interp = _interpolate_joint_positions(joint_state1, joint_state2, num_steps)
    full = world.reorder_joint_state(interp)
    tool_poses = world.compute_kinematics(full).tool_poses
    # tool_poses.{position,quaternion}: [B*(N+1), H, num_links, 3 or 4]; select
    # the requested tool frame at horizon step 0.
    positions = tool_poses.position[:, 0, frame, :].reshape(B, num_steps + 1, 3)
    quaternions = tool_poses.quaternion[:, 0, frame, :].reshape(B, num_steps + 1, 4)
    pos_seg = torch.norm(positions[:, 1:] - positions[:, :-1], dim=-1, **kwargs)  # [B, N]
    # |q_i . q_{i+1}| accounts for the double cover; angle = 2 * acos(|dot|).
    dot = (quaternions[:, 1:] * quaternions[:, :-1]).sum(dim=-1).abs().clamp(max=1.0)
    ori_seg = 2.0 * torch.acos(dot)  # [B, N]
    return position_weight * pos_seg.sum(dim=1) + orientation_weight * ori_seg.sum(dim=1)


def compute_sphere_distances(
    world: Any,
    joint_state1: JointState,
    joint_state2: JointState,
    num_steps: int = 1,
    weighted: bool = True,
    hands_only: bool = False,
    **kwargs: Any,
) -> torch.Tensor:
    """Per-pair robot-sphere translation distance between two same-size joint states.

    Linearly interpolates ``num_steps + 1`` joint configurations along the
    straight-line joint-space path between the two states, runs batched FK
    on the flattened ``B*(num_steps+1)`` batch, and sums per-segment
    per-sphere translation deltas to form a discrete arc-length distance per
    pair. When ``weighted=True`` (default), each segment-sphere contribution
    is scaled by its volume ``4/3·π·r³`` using the segment-endpoint average
    radius (clamped non-negative) so larger limbs dominate the metric.
    ``num_steps=1`` reproduces the original endpoint-only metric.

    When ``hands_only`` is set, only spheres rigidly attached to any arm's
    hand links (union of :meth:`World.get_hand_sphere_indices` across
    ``world.arms``) contribute — the returned distance then measures how
    far the grippers move between the two configurations, ignoring
    elbow/torso motion. Default keeps every robot sphere in the metric.

    ``**kwargs`` is forwarded to ``torch.norm``.
    """
    if joint_state1.position.shape != joint_state2.position.shape:
        raise ValueError(
            f"compute_sphere_distances: joint states differ in shape "
            f"{tuple(joint_state1.position.shape)} vs {tuple(joint_state2.position.shape)}"
        )
    B = joint_state1.position.shape[0]
    if B == 0:
        return torch.zeros(0, device=joint_state1.position.device)
    interp = _interpolate_joint_positions(joint_state1, joint_state2, num_steps)
    full = world.reorder_joint_state(interp)
    spheres = world.get_spheres(full)  # [B*(N+1), S, 4]
    if hands_only:
        hand_indices = sorted({
            i for arm in world.arms for i in world.get_hand_sphere_indices(arm)
        })
        hand_indices = torch.as_tensor(
            hand_indices, dtype=torch.long, device=spheres.device,
        )
        spheres = spheres[..., hand_indices, :]  # [B*(N+1), S_hand, 4]
    S = spheres.shape[1]
    spheres = spheres.reshape(B, num_steps + 1, S, 4)
    positions = spheres[..., :3]  # [B, N+1, S, 3]
    seg = torch.norm(positions[:, 1:] - positions[:, :-1], dim=-1, **kwargs)  # [B, N, S]
    if not weighted:
        return seg.sum(dim=(1, 2))  # [B]
    radii = torch.clamp(
        (spheres[..., 3][:, 1:] + spheres[..., 3][:, :-1]) / 2.0, min=0.0
    )  # [B, N, S]
    volumes = 4.0 / 3.0 * torch.pi * radii.pow(3)  # [B, N, S]
    return (volumes * seg).sum(dim=(1, 2))  # [B]


def compute_distances(
    world: Any,
    joint_state1: JointState,
    joint_state2: JointState,
    metric: Optional[str] = "sphere",
    num_steps: int = 1,
    p: int = 2,
    tool_link: Optional[str] = None,
) -> torch.Tensor:
    """Dispatch to the per-pair distance metric.

    ``None`` is treated as ``"joint"`` (the p-norm joint distance). Metrics:
      * ``"joint"`` — p-norm distance in joint space; ``"joint-l1"`` — its L1 norm.
      * ``"ee"`` — weighted tool-frame translation + rotation arc length.
      * ``"ee-position"`` — tool-frame translation arc length only.
      * ``"ee-rotation"`` — tool-frame geodesic rotation arc length (radians).
      * ``"sphere"`` — volume-weighted translation over all robot spheres.
      * ``"ee-sphere"`` — volume-weighted translation over the hand spheres only.

    ``tool_link`` selects the measured tool frame for the ``ee*`` pose metrics
    (required on multi-arm worlds); joint/sphere metrics ignore it.
    """
    if num_steps < 1:
        raise ValueError(f"compute_distances: num_steps must be >= 1, got {num_steps}")
    if metric is None or metric == "joint":
        return compute_joint_distances(joint_state1, joint_state2, num_steps=num_steps, p=p)
    if metric == "joint-l1":
        return compute_joint_distances(joint_state1, joint_state2, num_steps=num_steps, p=1)
    if metric == "ee":
        return compute_ee_distances(
            world, joint_state1, joint_state2, num_steps=num_steps, p=p,
            tool_link=tool_link,
        )
    if metric == "ee-position":
        return compute_ee_distances(
            world, joint_state1, joint_state2, num_steps=num_steps, p=p,
            position_weight=1.0, orientation_weight=0.0, tool_link=tool_link,
        )
    if metric == "ee-rotation":
        return compute_ee_distances(
            world, joint_state1, joint_state2, num_steps=num_steps, p=p,
            position_weight=0.0, orientation_weight=1.0, tool_link=tool_link,
        )
    if metric == "sphere":
        return compute_sphere_distances(world, joint_state1, joint_state2, num_steps=num_steps, p=p)
    if metric == "ee-sphere":
        return compute_sphere_distances(
            world, joint_state1, joint_state2, num_steps=num_steps, p=p, hands_only=True,
        )
    raise NotImplementedError(f"compute_distances: unsupported metric {metric!r}")


def _sphere_distance_scale(
    volume: float, reference_length: float = 0.1
) -> float:
    if reference_length <= 0.0:
        raise ValueError("distance reference length must be positive")
    if volume <= 0.0:
        raise ValueError("sphere distance requires positive sphere volume")
    return 1.0 / (volume * reference_length)


def _sphere_volume(
    spheres: torch.Tensor, indices: Optional[list[int]] = None
) -> float:
    if indices is not None:
        index = torch.as_tensor(
            indices, dtype=torch.long, device=spheres.device
        )
        spheres = spheres[index]
    radii = spheres[:, 3].clamp_min(0.0)
    return float((4.0 / 3.0 * torch.pi * radii.pow(3)).sum().item())


def _sphere_edge_distances(
    node_spheres: torch.Tensor,
    edge_from: torch.Tensor,
    edge_to: torch.Tensor,
    scale: float,
    chunk: int = 32768,
) -> torch.Tensor:
    """Price roadmap edges from cached node spheres."""
    edge_from = edge_from.to(node_spheres.device)
    edge_to = edge_to.to(node_spheres.device)
    out = []
    for first in range(0, edge_from.shape[0], chunk):
        source = node_spheres[edge_from[first : first + chunk]]
        target = node_spheres[edge_to[first : first + chunk]]
        displacement = torch.norm(target[..., :3] - source[..., :3], dim=-1)
        radii = ((source[..., 3] + target[..., 3]) / 2.0).clamp_min(0.0)
        volume = 4.0 / 3.0 * torch.pi * radii.pow(3)
        out.append(scale * (volume * displacement).sum(dim=1))
    return torch.cat(out) if out else node_spheres.new_empty(0)


class _ArmDistance:
    """Embed arm configurations into a full robot state and price them in batches."""

    def __init__(
        self,
        world,
        arm: str,
        home: torch.Tensor,
        metrics: tuple[str, ...],
        weights: tuple[float, ...],
        normalize_spheres: bool,
    ) -> None:
        self.world = world
        self.metrics = metrics
        self.weights = weights
        self.indices = world.active_joint_indices(world.get_arm_joints(arm))
        self.joint_names = world.active_joints
        self.home = home.to(world.device)
        self.tool_link = (
            world.get_tool_link(arm)
            if any(
                metric.startswith("ee") and metric != "ee-sphere"
                for metric in metrics
            )
            else None
        )
        self.scales = {metric: 1.0 for metric in metrics}
        arm_spheres = (
            world.get_arm_sphere_indices(arm)
            if hasattr(world, "get_arm_sphere_indices")
            else None
        )
        self.sphere_count = None if arm_spheres is None else len(arm_spheres)
        if normalize_spheres:
            spheres = None
            for metric in metrics:
                if metric not in {"sphere", "ee-sphere"}:
                    continue
                if spheres is None:
                    spheres = world.get_spheres()[0]
                indices = (
                    world.get_hand_sphere_indices(arm)
                    if metric == "ee-sphere"
                    else arm_spheres
                )
                self.scales[metric] = _sphere_distance_scale(
                    _sphere_volume(spheres, indices)
                )

    def _states(
        self, q_from: torch.Tensor, q_to: torch.Tensor
    ) -> tuple[JointState, JointState]:
        full_from = self.home.expand(q_from.shape[0], -1).clone()
        full_to = self.home.expand(q_to.shape[0], -1).clone()
        full_from[:, self.indices] = q_from.to(self.world.device)
        full_to[:, self.indices] = q_to.to(self.world.device)
        return (
            JointState.from_position(full_from, joint_names=self.joint_names),
            JointState.from_position(full_to, joint_names=self.joint_names),
        )

    def _distance(
        self, states: tuple[JointState, JointState], metric: str
    ) -> torch.Tensor:
        return self.scales[metric] * compute_distances(
            self.world, *states, metric=metric, tool_link=self.tool_link
        )

    def __call__(self, q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
        states = self._states(q_from, q_to)
        return sum(
            weight * self._distance(states, metric)
            for metric, weight in zip(self.metrics, self.weights)
        ).cpu()

    def roadmap_edge_distances(
        self,
        nodes: torch.Tensor,
        sphere_source,
        edge_from: torch.Tensor,
        edge_to: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        states = None
        result = None
        for metric, weight in zip(self.metrics, self.weights):
            cached = (
                metric == "sphere"
                and self.sphere_count == sphere_source.node_spheres.shape[1]
            )
            if cached:
                values = _sphere_edge_distances(
                    sphere_source.node_spheres,
                    edge_from,
                    edge_to,
                    self.scales[metric],
                )
            else:
                if states is None:
                    states = self._states(
                        nodes[edge_from.cpu()], nodes[edge_to.cpu()]
                    )
                values = self._distance(states, metric)
            values = weight * values
            result = values if result is None else result + values
        return result


def make_arm_distance_fn(
    world,
    arm: str,
    home: torch.Tensor,
    metric: str | tuple[str, ...],
    weights: Optional[tuple[float, ...]] = None,
    normalize_spheres: bool = False,
) -> _ArmDistance:
    """Build a batched ``CostModel`` distance callback for one arm."""
    metrics = (metric,) if isinstance(metric, str) else tuple(metric)
    weights = (1.0,) * len(metrics) if weights is None else tuple(weights)
    if len(weights) != len(metrics):
        raise ValueError("distance weights must align with distance metrics")
    return _ArmDistance(world, arm, home, metrics, weights, normalize_spheres)
