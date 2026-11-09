# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""World: a cuRobo MotionPlanner with its robot's arm structure, collision objects, and queries.

It answers what cuArms needs of a cell: arms and their joints, limits, tool links, and finger
joints; per-link collision-sphere indices and FK spheres; object activity in the scene
collision checker and sphere penetration depths; and a trimesh scene (from the robot's
Yourdf) for rendering. Applications subclass it for task-level extras.
"""
from __future__ import annotations

import time
from contextlib import AbstractContextManager
from functools import cached_property
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import trimesh
from curobo._src.collision.collision_robot_scene import RobotSceneCollision
from curobo._src.collision.collision_robot_scene_cfg import RobotSceneCollisionCfg
from curobo._src.geom.collision.buffer_collision import CollisionBuffer
from curobo._src.solver.solver_ik import IKSolver
from curobo._src.solver.solver_ik_cfg import IKSolverCfg
from curobo._src.util.config_io import join_path, load_yaml
from curobo.content import get_assets_path, get_robot_configs_path
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Scene
from curobo.types import JointState

from cuarms.world.caching import instance_cache
from cuarms.world.objects import Object
from cuarms.world.poses import extract_joint_state
from cuarms.world.urdf import Yourdf


class ActiveContext(AbstractContextManager):
    """Context manager that saves and restores object and link active states."""

    def __init__(
        self,
        world: "World",
        objects: Optional[List[str]] = None,
    ) -> None:
        if objects is None:
            objects = world.object_names
        self.world = world
        self._saved_objects: Dict[str, bool] = {obj: world.is_object_active(obj) for obj in objects}

    def __enter__(self) -> ActiveContext:
        """Enter the context, returning self."""
        return self

    def __exit__(self, *args: Any) -> None:
        """Restore the saved active states for all tracked objects and links."""
        for name, active in self._saved_objects.items():
            self.world.set_object_active(name, active)


def ik_seed_solutions(ik_solver, goal, current_js, *, seed_config=None, num_seeds):
    """One batched cuRobo solve keeping EVERY seed: -> (flat JointState of the
    b*S solutions, success [b, S]), or (None, None) when the solve dies.
    Pins explicit zero velocity/acceleration on ``current_js``: cuRobo's cspace
    cost otherwise falls back on its 1-D velocity buffer and fails the batch
    shape check against [batch, dof] positions."""
    current_js.velocity = torch.zeros_like(current_js.position)
    current_js.acceleration = torch.zeros_like(current_js.position)
    result = ik_solver.solve_pose(
        goal, current_js, seed_config=seed_config, return_seeds=num_seeds)
    js = None if result is None else result.js_solution
    if js is None:
        return None, None
    positions = js.position if js.position.ndim == 3 else js.position.unsqueeze(1)
    b, seeds = positions.shape[:2]
    flat = JointState.from_position(positions.reshape(b * seeds, -1),
                                    joint_names=list(js.joint_names))
    success = result.success
    if success.ndim == 1:
        success = success.unsqueeze(-1)
    return flat, success


class World(MotionPlanner):
    """A cuRobo MotionPlanner over one composed robot config and its collision objects.

    Arms are named by tool frame (`ARM`, or `arm{i}` with several); an arm's joints and links
    carry the `arm{i}_` prefix of `cuarms.world.compose`.
    """

    ARM = "arm"
    """Canonical arm identifier for single-arm robots."""

    def __init__(
        self,
        robot_config: Union[str, Dict[str, Any]],
        objects: Optional[List[Object]] = None,
        *,
        use_cuda_graph: bool = True,
        self_collision_check: bool = True,
        num_trajopt_seeds: int = 2,
        ik_batch: int = 1,
        standalone_ik: bool = True,
        load_visual_meshes: bool = True,
        **kwargs: Any,
    ):
        self._objects = list(objects or [])
        self.active_objects: Dict[str, bool] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load robot YAML to extract joint/link metadata
        self._robot_yaml = self._load_robot_yaml(robot_config)
        self._robot_config_ref = robot_config  # string name or dict for MotionPlannerCfg
        self.finger_limits = self._kinematics_cfg.pop("finger_limits", {})

        # Build yourdf visualization scene from the robot URDF
        urdf_path = self._resolve_urdf_path()
        self.yourdf = Yourdf(urdf_path=urdf_path, load_meshes=load_visual_meshes)

        # Build collision scene from objects
        self._world_scene = Scene() if self._objects else None
        for obj in self._objects:
            assert obj.collider
            if obj.collider:
                self._world_scene.add_obstacle(obj)

        # Initialise MotionPlanner (GPU allocation happens here). When
        # ``standalone_ik`` is set we replace the MotionPlanner's inherited
        # ik_solver with our own below, so trajopt's max_batch_size stays
        # independent of the IK batch.
        motion_max_batch = 1 if standalone_ik else ik_batch
        config = MotionPlannerCfg.create(
            robot=robot_config,
            scene_model=self._world_scene,
            use_cuda_graph=use_cuda_graph,
            self_collision_check=self_collision_check,
            num_trajopt_seeds=num_trajopt_seeds,
            max_batch_size=motion_max_batch,
            **kwargs,
        )
        super().__init__(config)

        self.objects_scene(scene=self.scene)

        if standalone_ik:
            # Replace MotionPlanner's internal ik_solver with a standalone one
            # whose max_batch_size is ``ik_batch``.
            motion_ik = self.__dict__.pop("ik_solver", None)
            if motion_ik is not None:
                motion_ik.destroy()
            ik_cfg = IKSolverCfg.create(
                robot=robot_config,
                max_batch_size=ik_batch,
                use_cuda_graph=use_cuda_graph,
                self_collision_check=self_collision_check,
            )
            self.ik_solver = IKSolver(ik_cfg, self.scene_collision_checker)


    def _load_robot_yaml(self, robot_config: Union[str, Dict]) -> Dict:
        """Load the robot YAML from a file path or return the dict directly."""
        if isinstance(robot_config, str):
            path = join_path(str(get_robot_configs_path()), robot_config)
            return load_yaml(path)
        return robot_config

    def _resolve_urdf_path(self) -> str:
        """Resolve the absolute URDF path from the robot YAML kinematics config."""
        urdf_rel = self._robot_yaml["robot_cfg"]["kinematics"]["urdf_path"]
        return join_path(str(get_assets_path()), urdf_rel)

    @property
    def kinematics_params(self) -> Any:
        """Return the underlying KinematicsParams (per-link spheres + sphere index map)."""
        return self.kinematics.config.kinematics_config

    @property
    def velocity_limit(self) -> torch.Tensor:
        """Return per-joint velocity limits as absolute values."""
        _, upper = self.kinematics.get_joint_limits().velocity
        return torch.abs(upper)

    @property
    def joint_limits(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (lower, upper) position limits for all active joints."""
        lower, upper = self.kinematics.get_joint_limits().position
        return lower, upper

    @property
    def _kinematics_cfg(self) -> Dict:
        """Return the kinematics sub-dict from the robot YAML config."""
        return self._robot_yaml["robot_cfg"]["kinematics"]

    @property
    def tool_frames(self) -> List[str]:
        """Return the list of tool frame link names from the kinematics config."""
        return self._kinematics_cfg.get("tool_frames", [])

    @property
    def _locked_joints_map(self) -> Dict[str, float]:
        return self._kinematics_cfg.get("lock_joints", {})

    @property
    def arms(self) -> List[str]:
        """Return arm identifiers derived from tool_frames."""
        if len(self.tool_frames) == 1:
            return [self.ARM]
        return [f"{self.ARM}{i}" for i in range(len(self.tool_frames))]

    def get_tool_link(self, arm: str) -> str:
        """Return the tool frame link name for the given arm identifier."""
        assert self.tool_frames, self.tool_frames
        if arm == self.ARM:
            return self.tool_frames[0]
        idx = int(arm.removeprefix(self.ARM))
        return self.tool_frames[idx]

    def active_joint_indices(self, joints: List[str]) -> List[int]:
        """Return the indices of the given joints within the active cspace joint list."""
        return [self.active_joints.index(j) for j in joints]

    def get_joint_limits(self, joints: List[str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (lower, upper) position limits for the specified joints."""
        lower, upper = self.joint_limits
        idx = self.active_joint_indices(joints)
        return lower[idx], upper[idx]

    def get_velocity_limits(self, joints: List[str]) -> torch.Tensor:
        """Return velocity limits for the specified joints."""
        return self.velocity_limit[self.active_joint_indices(joints)]

    def get_arm_joints(self, arm: str) -> List[str]:
        """Active (non-locked) joints for the given arm."""
        arm_joints = self.active_joints
        if len(self.tool_frames) <= 1 or arm == self.ARM:
            return arm_joints
        prefix = f"{arm}_"
        return [j for j in arm_joints if j.startswith(prefix)]

    def _sphere_indices(self, include: Callable[[str], bool]) -> List[int]:
        """Return the flat indices (in the robot_spheres tensor) of spheres on links where ``include(link)``."""
        indices = [
            part for link in self.all_links
            if include(link) and (part := self.get_sphere_indices(link)).numel()
        ]
        return torch.cat(indices).tolist() if indices else []

    def get_arm_sphere_indices(self, arm: str) -> List[int]:
        """Return the flat sphere indices (in robot_spheres tensor) belonging to arm."""
        prefix = f"{arm}_" if len(self.arms) > 1 and arm != self.ARM else ""
        return self._sphere_indices(lambda link: not prefix or link.startswith(prefix))

    def get_hand_sphere_indices(self, arm: str) -> List[int]:
        """Return the flat sphere indices (in robot_spheres tensor) rigidly attached to arm's tool frame."""
        hand_links = set(self.get_hand_links(arm))
        return self._sphere_indices(hand_links.__contains__)

    @property
    def all_joints(self) -> List[str]:
        return self.kinematics.all_articulated_joint_names

    @property
    def all_links(self) -> List[str]:
        """All robot link names known to the kinematics config."""
        return list(self.kinematics_params.all_link_names)

    @property
    def locked_joints(self) -> List[str]:
        """Joints currently locked (e.g. gripper joints held fixed during planning)."""
        return list(self._locked_joints_map.keys())

    @property
    def active_joints(self) -> List[str]:
        """Active (non-locked) joints across all arms."""
        # locked = set(self.locked_joints)
        # return [j for j in self.all_joints if j not in locked]
        # return list(self._kinematics_cfg["cspace"]["joint_names"])
        return self.kinematics_params.joint_names

    @property
    def finger_joints(self) -> List[str]:
        """Return gripper joints across all arms, ordered by all_joints."""
        gripper = {j for arm in self.arms for j in self.get_finger_joints(arm)}
        return [j for j in self.all_joints if j in gripper]

    @instance_cache
    def get_arm_links(self, arm: str) -> List[str]:
        arm_links = set()
        for joint in self.get_arm_joints(arm):
            child_link = self.yourdf.get_joint_child(joint)
            arm_links.update(self.yourdf.get_link_descendants(child_link))
        return list(filter(arm_links.__contains__, self.all_links))

    @instance_cache
    def get_finger_joints(self, arm: str) -> List[str]:
        """Return gripper joints for arm by finding descendants past the last arm joint."""
        arm_joints = self.get_arm_joints(arm)
        arm_links = self.get_arm_links(arm)
        parent_joints = set(map(self.yourdf.get_link_parent, arm_links))
        finger_joints = parent_joints - set(arm_joints)
        return list(filter(finger_joints.__contains__, self.all_joints))

    def get_rigid_links(self, link: str, inactive: bool = False) -> List[str]:
        """Return links rigidly connected to ``link`` (locked joints count when ``inactive``)."""
        edges = list(self.yourdf.rigid_edges)
        if inactive:
            edges.extend(map(self.yourdf.get_joint_edge, self.locked_joints))
        return self.yourdf.get_link_cluster(link, edges=edges)

    def get_hand_links(self, arm: str) -> List[str]:
        """Return links rigidly attached to ``arm``'s tool frame (hand body + fingers)."""
        tool_link = self.get_tool_link(arm)
        return self.get_rigid_links(tool_link, inactive=True)

    @instance_cache
    def get_finger_limit(self, joint: str) -> Tuple[float, float]:
        """Return (closed, opened) bounds for a single gripper joint.

        Falls back to the URDF joint bounds when the joint isn't listed in
        ``finger_limits`` (set by the robot config, e.g. ``load_droid_config``).
        """
        if joint in self.finger_limits:
            return self.finger_limits[joint]
        return self.yourdf.get_joint_bound(joint)

    def get_finger_limits(self, joints: Optional[List[str]] = None) -> Tuple[List[float], List[float]]:
        """Return (closed_conf, opened_conf) for gripper joints."""
        if joints is None:
            joints = self.finger_joints
        closed = []
        opened = []
        for joint in joints:
            lower, upper = self.get_finger_limit(joint)
            closed.append(float(lower))
            opened.append(float(upper))
        return closed, opened

    @property
    def objects(self) -> List[Object]:
        """Return all objects registered in the world."""
        return self._objects

    @property
    def object_names(self) -> List[str]:
        """Return the names of all objects in the world."""
        return [obj.name for obj in self._objects]

    @property
    def movable_objects(self) -> List[Object]:
        """Return all objects that are flagged as movable."""
        return [obj for obj in self._objects if obj.movable]

    @property
    def movable_names(self) -> List[str]:
        """Return names of all movable objects in the world."""
        return [obj.name for obj in self.movable_objects]

    @property
    def fixed_objects(self) -> List[Object]:
        """Return all objects that are not movable."""
        return [obj for obj in self._objects if not obj.movable]

    @property
    def fixed_names(self) -> List[str]:
        """Return names of all fixed (non-movable) objects in the world."""
        return [obj.name for obj in self.fixed_objects]

    @property
    def obstacle_names(self) -> List[str]:
        """Return names of fixed objects that participate in collision checking."""
        return [obj.name for obj in self.fixed_objects if obj.collider]

    def get_object(self, name: str) -> Object:
        """Return the Object with the given name, raising KeyError if not found."""
        for obj in self._objects:
            if obj.name == name:
                return obj
        raise KeyError(name)

    def objects_scene(
        self, names: Optional[List[str]] = None, scene: Optional[trimesh.Scene] = None,
    ) -> trimesh.Scene:
        """Return a trimesh.Scene containing the named objects' meshes."""
        if names is None:
            names = self.object_names
        if scene is None:
            scene = trimesh.Scene()
        for name in names:
            scene = self.get_object(name).scene(scene=scene)
        return scene

    def is_object_active(self, name: str) -> bool:
        """Return whether the named object is currently active in collision checking."""
        return self.active_objects.get(name, True)

    def get_active_objects(self) -> List[str]:
        """Return names of all currently active objects."""
        return [n for n in self.object_names if self.is_object_active(n)]

    def set_object_active(self, name: str, active: bool) -> None:
        """Enable or disable the named object in the collision checker."""
        if self.is_object_active(name) == active:
            return
        self.active_objects[name] = active
        if self.scene_collision_checker is None:
            return
        # self.scene_collision_checker.enable_obstacle(name, enable=active)
        # Workaround cuRobo bug: data_scene.enable_obstacle only catches
        # RuntimeError, but cuboids.get_idx raises ValueError when the
        # obstacle isn't a cuboid, so meshes never get tried. Walk the
        # containers ourselves and try each.
        data = self.scene_collision_checker.data
        for container in (data.cuboids, data.meshes, data.voxels):
            if container is None:
                continue
            try:
                container.set_enabled(name, active)
                return
            except (ValueError, RuntimeError):
                continue
        raise KeyError(f"Object {name!r} not in scene_collision_checker")

    def set_objects_active(
            self, active: bool, names: Optional[List[str]] = None
    ) -> None:
        """Set the active state for a list of objects (or all objects if names is None)."""
        for name in (names if names is not None else self.object_names):
            self.set_object_active(name, active)

    def enable_objects_active(self, active_names: List[str]) -> None:
        """Enable exactly the named objects and disable all others."""
        inactive = [n for n in self.object_names if n not in active_names]
        self.set_objects_active(active=False, names=inactive)
        self.set_objects_active(active=True, names=active_names)

    def active_context(
            self,
            objects: Optional[List[str]] = None,
            # links: Optional[List[str]] = None,
    ) -> ActiveContext:
        """Return an ActiveContext that saves and restores active states on exit."""
        return ActiveContext(self, objects=objects) #, links=links)

    def to_device(self, array: Union[torch.Tensor, np.ndarray, list]) -> torch.Tensor:
        """Convert an array-like to a float32 tensor on the world's device."""
        if isinstance(array, torch.Tensor):
            return array.to(self.device)
        return torch.tensor(np.asarray(array), dtype=torch.float32, device=self.device)

    def get_joint_positions(self, joints: Optional[List[str]] = None) -> List[float]:
        """Return current joint positions for the specified joints from the yourdf scene."""
        if joints is None:
            joints = self.active_joints
        return self.yourdf.get_joint_positions(joints)

    def get_joint_state(self, joints: Optional[List[str]] = None) -> JointState:
        """Return the current JointState for the given joints (defaults to active_joints)."""
        if joints is None:
            joints = self.active_joints
        positions = np.asarray(self.get_joint_positions(joints), dtype=np.float32)
        pos_tensor = torch.tensor(positions, dtype=torch.float32, device=self.device).unsqueeze(0)
        return JointState.from_position(pos_tensor, joint_names=joints)

    def complete_joint_state(self, joint_state: JointState) -> JointState:
        """Fill in missing joints from the world's current state to produce a full active JointState."""
        inactive_joints = [j for j in self.active_joints if j not in joint_state.joint_names]
        if not inactive_joints:
            return joint_state.clone()
        augmented_state = extract_joint_state(self.get_joint_state(), inactive_joints)
        from curobo._src.state.state_joint_ops import augment_joint_state
        return augment_joint_state(joint_state, self.active_joints, augmented_state)

    def reorder_joint_state(self, joint_state: JointState) -> JointState:
        """Complete ``joint_state`` to all active joints and reorder it to match
        ``self.active_joints`` — the canonical input for ``compute_kinematics``
        and the rest of the cuRobo FK/solve pipeline."""
        return self.complete_joint_state(joint_state).reorder(self.active_joints)

    @property
    def ik_seeds(self) -> int:
        """Return the number of IK seeds per problem."""
        return self.ik_solver.config.num_seeds

    @cached_property
    def collision_checker(self) -> RobotSceneCollision:
        """Standalone robot-scene collision checker for ``validate`` / distance queries.

        Reuses the motion planner's scene collision checker so the scene model is
        shared (no duplicate GPU buffers).
        """
        cfg = RobotSceneCollisionCfg.load_from_config(
            robot_config=self._robot_config_ref,
            scene_collision_checker=self.scene_collision_checker,
        )
        # valid = self.collision_checker.validate(q)
        # d_world, d_self = self.collision_checker.get_scene_self_collision_distance_from_joints(q)
        return RobotSceneCollision(cfg)

    def _set_locked_joint_positions(
        self,
        joints: List[str],
        positions: np.ndarray,
    ) -> None:
        """Update locked joint positions in the curobov2 kinematics config in-place."""
        lock_js = self.kinematics_params.lock_jointstate
        if lock_js is None:
            return
        lock_names = list(lock_js.joint_names)
        update = dict(zip(joints, positions))
        new_pos = lock_js.position.clone()
        for i, name in enumerate(lock_names):
            if name in update:
                new_pos[i] = float(update[name])
        if not torch.allclose(lock_js.position, new_pos):
            lock_js.position.copy_(new_pos)

    def set_joint_positions(
        self,
        joints: Optional[List[str]] = None,
        positions: Optional[np.ndarray] = None,
    ) -> None:
        """Apply joint positions to the yourdf scene and update any locked joints in cuRobo."""
        if positions is None:
            return
        if joints is None:
            joints = self.get_arm_joints(self.arms[0])
        positions = np.asarray(positions, dtype=float)
        self.yourdf.set_joint_positions(joints, positions)
        locked = self.locked_joints
        locked_joints = [j for j in joints if j in locked]
        if locked_joints:
            locked_positions = np.array([positions[joints.index(j)] for j in locked_joints])
            self._set_locked_joint_positions(locked_joints, locked_positions)

    @property
    def scene(self) -> trimesh.Scene:
        """Return the yourdf trimesh visualization scene."""
        return self.yourdf.scene

    @instance_cache
    def get_sphere_indices(self, link: str) -> torch.Tensor:
        """Return the flat sphere indices in the kinematics tensor for ``link`` (read-only:
        the sphere layout is fixed per World, so the answer is shared);
        returns an empty tensor for links without spheres."""
        try:
            return self.kinematics_params.get_sphere_index_from_link_name(link)
        except KeyError:
            return torch.empty((0,), dtype=torch.long, device=self.device)

    def get_spheres(
        self,
        joint_state: Optional[JointState] = None,
    ) -> torch.Tensor:
        """Return the robot's collision spheres ``[batch, num_spheres, 4]``.

        Runs FK on ``joint_state`` (or the current joint state) to compute them.
        """
        if joint_state is None:
            joint_state = self.get_joint_state()
        return self.compute_kinematics(joint_state).robot_spheres.squeeze(1)

    def get_sphere_distances(
        self,
        spheres: torch.Tensor,
        collision_distance: float = 0.0,
        *,
        activation_distance: Optional[float] = None,
    ) -> torch.Tensor:
        """Per-sphere scene penetration depth for ``spheres``.

        Accepts spheres as ``[batch, horizon, S, 4]``, ``[batch, S, 4]``, or
        ``[S, 4]`` — the lower-rank forms are unsqueezed to match the cuRobo
        API and the added dims are squeezed back on return so the output
        shape matches the input minus the trailing ``4``.

        Returns ``max(0, r + collision_distance - signed_dist_from_obstacle_surface_to_sphere_center)``:
        strictly positive when the (optionally inflated) sphere penetrates
        an obstacle, and 0 in the far-field where the cuRobo kernel skips.

        ``collision_distance`` inflates every sphere radius before the query,
        growing the effective collision margin. The reported depth is shifted
        by ``collision_distance`` — i.e. it measures penetration of the
        inflated sphere, not the original one. ``activation_distance`` is an
        older spelling of it, kept for existing callers.
        """
        if activation_distance is not None:
            if collision_distance:
                raise ValueError(
                    "pass collision_distance or activation_distance, not both"
                )
            collision_distance = activation_distance
        scene_coll = self.scene_collision_checker
        device = scene_coll.device_cfg.device
        squeeze_batch = spheres.ndim == 2
        if squeeze_batch:
            spheres = spheres.unsqueeze(0)
        squeeze_horizon = spheres.ndim == 3
        if squeeze_horizon:
            spheres = spheres.unsqueeze(1)
        if collision_distance:
            spheres = spheres.clone()
            spheres[..., 3] = spheres[..., 3] + float(collision_distance)
        buffer = CollisionBuffer.from_shape(spheres.shape, scene_coll.device_cfg)
        weight = torch.ones(1, device=device, dtype=torch.float32)
        eta = torch.zeros(1, device=device, dtype=torch.float32)
        distances = scene_coll.get_sphere_distance_raw(spheres, buffer, weight, eta)
        if squeeze_horizon:
            distances = distances.squeeze(1)
        if squeeze_batch:
            distances = distances.squeeze(0)
        return distances

    def sample_joint_states(
        self,
        num_samples: int,
        joints: Optional[List[str]] = None,
        collisions: bool = False,
        verbose: bool = True,
    ) -> JointState:
        """Return a batched JointState with ``num_samples`` configurations
        sampled uniformly within ``self.joint_limits``.

        ``joints`` selects which joints to randomize; ``None`` (default) samples
        all ``active_joints``. Joints not in ``joints`` are held at their current
        value in the world. The returned JointState always spans ``active_joints``.

        When ``collisions`` is True, samples are validated via
        :attr:`collision_checker` and only collision-free configurations are
        returned, so the returned JointState may contain fewer than
        ``num_samples`` rows. When False (default), no collision check runs.
        """
        t = time.perf_counter()
        lower, upper = self.joint_limits
        device, dtype = lower.device, lower.dtype
        if joints is None:
            idx = torch.arange(lower.shape[0], device=device)
        else:
            idx = torch.as_tensor(self.active_joint_indices(joints), device=device)
        # Hold unspecified joints at the world's current value, randomize the rest.
        current = self.get_joint_state().position.reshape(-1).to(device)
        samples = current.unsqueeze(0).repeat(num_samples, 1)
        samples[:, idx] = lower[idx] + (upper[idx] - lower[idx]) * torch.rand(
            num_samples, idx.shape[0], device=device, dtype=dtype,
        )
        n_kept = num_samples
        if collisions:
            valid = self.collision_checker.validate(samples.unsqueeze(1)).squeeze(-1)
            samples = samples[valid]
            n_kept = int(valid.sum().item())
        if verbose:
            print(
                f"{self.sample_joint_states.__name__}) Samples: {n_kept}/{num_samples} |"
                f" Collisions: {collisions} |"
                f" Elapsed: {time.perf_counter() - t:.3f} sec"
            )
        return JointState.from_position(samples, joint_names=self.active_joints)

    def __hash__(self) -> int:
        return hash((self.__class__, id(self)))

    def __eq__(self, other: Any) -> bool:
        return self is other
