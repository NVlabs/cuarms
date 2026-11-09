# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""World objects: cuRobo cuboid and mesh obstacles carrying a fitted collision-sphere model.

An object is movable when it has a GraspConfig. Its object-frame spheres (`spheres_tensor`,
fitted on first use by `greedy_sample_mesh` or cuRobo's fitter) are what the planner moves
with a held object; the obstacle itself is what the World's collision checker sees.
"""
from __future__ import annotations

import math
import time
import traceback
from collections import defaultdict
from dataclasses import dataclass
from functools import cached_property
from heapq import heappop, heappush
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
import torch
import trimesh
from curobo._src.geom.sphere_fit.fit_spheres import fit_spheres_to_mesh
from curobo._src.geom.sphere_fit.types import SphereFitType
from curobo.scene import Cuboid, Mesh
from curobo.types import Pose

from cuarms.world.colors import Color, color_to_float, to_float_color
from cuarms.world.poses import to_cpu, to_matrix, to_pose, unit_pose


@dataclass
class GraspConfig:
    approach: Optional[str] = None
    roll_interval: Optional[Union[str, Tuple[float, float]]] = "upper"
    top_offset: float = math.inf
    max_grasps: float = math.inf
    reverse: bool = False
    generator: Optional[Iterator[Pose]] = None


@dataclass
class SphereConfig:
    fit_type: str = "greedy"
    num_spheres: int = 50
    surface_radius: int = 1e-2
    convexify: bool = False


# BVH search radius and fallback distance returned by cuRobo's
# ``compute_local_sdf`` for points farther than this from the mesh. Must be
# larger than any sphere radius queried against the per-object SceneCollision,
# otherwise distant queries produce a residual ``(radius - MAX_DISTANCE)``
# false positive.
MAX_DISTANCE: float = 0.5


def greedy_sample_mesh(
    mesh: trimesh.Trimesh,
    n_spheres: int = 50,
    sphere_radius: float = 1e-2,
    max_radius: float = math.inf,
    n_candidates: int = 200,
    n_surface: int = 1000,
    tangent: bool = True,
    convexify: bool = False,
    verbose: bool = False,
) -> Tuple[np.array, List[float], List[float]]:
    start_time = time.perf_counter()
    # set_random_seed()
    n_candidates = max(n_spheres, n_candidates)
    n_surface = max(n_candidates, n_surface)
    points = trimesh.sample.sample_surface(mesh, n_surface)[0]
    cloud = trimesh.PointCloud(points)

    surface_area = mesh.area
    if tangent:
        # trimesh.proximity.nearby_faces
        # print(mesh.is_winding_consistent, mesh.is_watertight)
        if convexify or not mesh.is_watertight:
            mesh = mesh.convex_hull
        candidates = points[:n_candidates]
        # candidates = trimesh.sample.volume_mesh(mesh, n_candidates)
        try:
            centers, radii = trimesh.proximity.max_tangent_sphere(mesh, candidates)
        except IndexError:
            traceback.print_exc()
            return [], [], []
        radii += sphere_radius
        radii = np.minimum(radii, max_radius)
    else:
        centers = points[:n_candidates]
        radii = sphere_radius * np.ones(len(centers))

    max_radius = np.linalg.norm(mesh.extents) / 2
    indices = radii <= max_radius
    centers = centers[indices]
    radii = radii[indices]

    outgoing = defaultdict(set)
    incoming = defaultdict(set)
    for idx1, (center, radius) in enumerate(zip(centers, radii)):
        if radius == np.inf:
            continue
        for idx2 in cloud.kdtree.query_ball_point(center, r=radius, eps=1e-6):
            outgoing[idx1].add(idx2)
            incoming[idx2].add(idx1)

    if verbose:
        print(f"Neighbors) Samples: {n_surface} m | Elapsed: {time.perf_counter() - start_time:.3f}")

    selected = []
    coverages = []
    queue = []
    for idx in outgoing:
        heappush(queue, (-len(outgoing[idx]), idx))
    while queue and (len(selected) < n_spheres):
        num, idx = heappop(queue)
        if len(outgoing[idx]) != -num:
            heappush(queue, (-len(outgoing[idx]), idx))
            continue
        if num == 0:
            break
        for idx2 in list(outgoing[idx]):
            for idx3 in incoming[idx2]:  # list
                outgoing[idx3].discard(idx2)
                # incoming[idx2].discard(idx3)
            # del outgoing[idx2]
        # del outgoing[idx]
        selected.append(idx)
        fraction = -num / n_surface
        coverage = fraction * surface_area
        coverages.append(coverage)

    centers = centers[selected]
    radii = radii[selected]
    if verbose:
        print(
            f"Spheres) Samples: {n_surface} m | Spheres: {len(centers)} | Max Radius:"
            f" {max(radii):.3f} | Elapsed: {time.perf_counter() - start_time:.3f}"
        )
    return centers, radii, coverages


class Object:
    def __init__(
        self,
        grasp_config: Optional[GraspConfig] = None,
        placement_config: Any = None,  # application-defined, like surface_config
        surface_config: Any = None,
        sphere_config: Optional[SphereConfig] = None,
        collider: bool = True,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.attributes = dict(attributes or {})
        self.grasp_config = grasp_config
        self.placement_config = placement_config
        self.surface_config = surface_config
        self.sphere_config = sphere_config or SphereConfig()
        self.collider = collider
        self.world = None

    @property
    def graspable(self) -> bool:
        """Return True if this object has a grasp configuration."""
        return self.grasp_config is not None

    @property
    def movable(self) -> bool:
        """Return True if this object can be moved (i.e., it is graspable)."""
        return self.graspable

    @cached_property
    def mesh(self) -> trimesh.Trimesh:
        """Return the cached trimesh geometry for this object."""
        return self.get_trimesh_mesh()

    @cached_property
    def spheres_tensor(self) -> torch.Tensor:
        """Cached (n, 4) local-frame sphere tensor [x, y, z, r]."""
        mesh = self.mesh
        if self.sphere_config.convexify:
            mesh = mesh.convex_hull
        if self.sphere_config.fit_type == "greedy":
            centers, radii, _ = greedy_sample_mesh(mesh, n_spheres=self.sphere_config.num_spheres,
                                                   sphere_radius=self.sphere_config.surface_radius, max_radius=MAX_DISTANCE)
        else:
            result = fit_spheres_to_mesh(
                mesh, self.sphere_config.num_spheres, self.sphere_config.surface_radius,
                fit_type=SphereFitType(self.sphere_config.fit_type),
            )
            centers = result.centers
            radii = result.radii
        centers = to_cpu(centers)
        radii = to_cpu(radii)
        data = np.column_stack([centers, radii.reshape(-1, 1)])
        return torch.tensor(data, dtype=torch.float32)

    @property
    def matrix(self) -> np.ndarray:
        """Return the 4x4 world transform matrix for this object's current pose."""
        return to_matrix(self.pose)

    def get_pose(self) -> Pose:
        """Return the current world pose of this object as a Pose."""
        return to_pose(self.pose)

    def scene(
        self, scene: Optional[trimesh.Scene] = None, local: bool = False, **kwargs: Any,
    ) -> trimesh.Scene:
        """Add this object's mesh to scene (creating one if needed) and return it.

        ``local=True`` adds the mesh at identity transform (object-local frame)
        instead of the object's current world pose.
        """
        if scene is None:
            scene = trimesh.Scene()
        transform = np.eye(4) if local else self.matrix
        scene.add_geometry(self.mesh, node_name=self.name, geom_name=self.name, transform=transform, **kwargs)
        # scene.add_geometry(create_frame(), parent_node_name=self.name)
        return scene

    def __eq__(self, other: Any) -> bool:
        return type(self) == type(other) and id(self) == id(other)

    def __hash__(self) -> int:
        return hash((type(self), id(self)))

    def __str__(self) -> str:
        return self.name

    __repr__ = __str__


class CuboidObject(Object, Cuboid):
    def __init__(
        self,
        name: str,
        width: Optional[float] = None,
        depth: Optional[float] = None,
        height: Optional[float] = None,
        color: Optional[Color] = None,
        pose: Optional[Pose] = None,
        **kwargs: Any,
    ) -> None:
        assert (width is not None) or (depth is not None) or (height is not None)
        depth = depth or width
        width = width or depth
        height = height or width
        depth = depth or height
        width = width or height
        dims = [float(width), float(depth), float(height)]
        color_float = color_to_float(color)
        if pose is None:
            pose = unit_pose()
        pose_list = to_pose(pose).tolist()
        Cuboid.__init__(self, name=name, dims=dims, color=color_float, pose=pose_list)
        Object.__init__(self, **kwargs)
        self.cuboid = self


class MeshObject(Object, Mesh):
    def __init__(
        self,
        name: str,
        mesh: trimesh.Trimesh,
        pose: Optional[Pose] = None,
        **kwargs: Any,
    ) -> None:
        pose_list = to_pose(unit_pose() if pose is None else pose).tolist()
        vc = mesh.visual.vertex_colors if hasattr(mesh.visual, "vertex_colors") else None
        fc = mesh.visual.face_colors if hasattr(mesh.visual, "face_colors") else None
        avg_color = (
            np.average(to_float_color(vc), axis=0).tolist() if vc is not None else None
        )
        Mesh.__init__(
            self,
            name=name,
            vertices=mesh.vertices.tolist(),
            faces=mesh.faces.tolist(),
            vertex_colors=to_float_color(vc) if vc is not None else None,
            vertex_normals=mesh.vertex_normals.tolist() if mesh.vertex_normals is not None else None,
            face_colors=to_float_color(fc) if fc is not None else None,
            color=avg_color,
            pose=pose_list,
        )
        Object.__init__(self, **kwargs)
