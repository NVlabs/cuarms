# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Per-arm roadmaps and FK sphere pools in isolated arm worlds.

Each arm's base roadmap is built and certified once. Later skeletons attach their
endpoints to it, and only the new nodes and edges are validated and FK-sampled;
earlier snapshots keep their node ids and stay valid."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, Hashable, List, Optional, Sequence

import numpy as np
import torch

from cuarms.config import AdapterConfig, Config, RoadmapConfig, joint_metrics
from cuarms.cost import CostModel
from cuarms.distance import make_arm_distance_fn
from cuarms.preflight import PreflightError
from cuarms.problem import EdgeGeometryBlock, SphereSource
from cuarms.profiling import phase
from cuarms.roadmap import (
    Roadmap,
    attach_nodes,
    augment_roadmap,
    build_roadmap,
    build_roadmap_base,
    connect_node,
    link_nodes,
    mirrored_edges,
    repair_forced_nodes,
)
from cuarms.static_validity import (
    StaticValidity,
    fixed_scene_validity,
    joint_vector,
    make_arm_fk,
    make_fixed_scene_validity,
)


def snap_forced(
    configs: list[torch.Tensor], tolerance: float = 1e-5
) -> tuple[torch.Tensor, list[int]]:
    """Dedup configurations; returns (forced [F, dof], index per input)."""
    forced: list[torch.Tensor] = []
    indices: list[int] = []
    for config in configs:
        for node, existing in enumerate(forced):
            if float((existing - config).abs().max()) <= tolerance:
                indices.append(node)
                break
        else:
            forced.append(config)
            indices.append(len(forced) - 1)
    return torch.stack(forced), indices


def ensure_single_arm_worlds(
    num_arms: int,
    cache: Optional[Dict],
    build: Callable[[int], object],
    key: Optional[Callable[[int], Hashable]] = None,
) -> list:
    """Build and cache isolated worlds by agent index.

    ``build`` must materialize the world's collision checker before returning.
    """
    cache = cache if cache is not None else {}
    worlds = []
    for index in range(num_arms):
        k = index if key is None else key(index)
        if k not in cache:
            with phase("build/world"):
                cache[k] = build(index)
        worlds.append(cache[k])
    return worlds


def _sample_agent_roadmap(
    world, joints: Sequence[str], config: Config, rc: RoadmapConfig
) -> torch.Tensor:
    with phase("roadmap/sample"):
        return world.sample_joint_states(
            rc.num_nodes * config.adapter.sample_factor,
            joints=joints,
            collisions=False,
            verbose=False,
        ).position[:, world.active_joint_indices(joints)].cpu()


def _kinematic_context(world, arm: str) -> tuple:
    params = world.kinematics_params
    tensors = tuple(
        getattr(params, name).detach().cpu().numpy().tobytes()
        for name in (
            "fixed_transforms", "link_map", "joint_map", "joint_map_type",
            "joint_offset_map", "tool_frame_map", "link_spheres", "link_sphere_idx_map",
        )
    )
    others = joint_vector(world).cpu().clone()  # joints no arm moves shape the geometry
    others[world.active_joint_indices([j for a in world.arms for j in world.get_arm_joints(a)])] = 0
    return (
        id(world), arm, str(world.device), tuple(world.active_joints),
        world.get_tool_link(arm), tensors, others.numpy().tobytes(),
    )


def _roadmap_context(world, arm: str, static: StaticValidity) -> tuple:
    scene = static.scene
    with phase("roadmap/cache-context"):
        execution = _kinematic_context(world, arm)
        validation = (
            execution if world is scene.world and arm == scene.world.arms[0]
            else _kinematic_context(scene.world, scene.world.arms[0])
        )
        return (
            execution, validation,
            id(static.arm_clear), id(scene.world.scene_collision_checker),
            id(scene.world), scene.names, scene.allowed_penetration, scene.pairs,
            tuple((id(obj), tuple(obj.pose)) for obj in (scene.world.get_object(name) for name in scene.names)),
        )


def build_agent_roadmap_base(
    world,
    joints: Sequence[str],
    configs_valid: StaticValidity,
    config: Config,
    roadmap_config: Optional[RoadmapConfig] = None,
    *,
    geometry_world=None,
    geometry_arm: Optional[str] = None,
) -> AgentGeometry:
    """Build the reusable, forced-node-independent roadmap for one arm."""
    rc = roadmap_config if roadmap_config is not None else config.roadmap
    geometry_world = world if geometry_world is None else geometry_world
    geometry_arm = world.arms[0] if geometry_arm is None else geometry_arm
    same_world = geometry_world is world and geometry_arm == world.arms[0]
    fk = make_arm_fk(geometry_world, geometry_arm, config.adapter.fk_chunk)
    node_geometry = []
    forward, reverse = [], []

    def checked(q):
        if same_world:
            result = configs_valid.check(q)
            return result.valid, result.spheres, result.tools
        valid = configs_valid(q)
        with phase("roadmap/base-execution-fk"):
            spheres, tools = fk(q)
        return valid, spheres, tools

    def nodes_valid(q):
        valid, spheres, tools = checked(q)
        node_geometry.extend((spheres[valid][:rc.num_nodes], tools[valid][:rc.num_nodes]))
        return valid

    def edges_valid(inclusive):
        count, ticks, dof = inclusive.shape
        chunk = max(1, config.adapter.fk_chunk // ticks)
        verdict = torch.empty(count, dtype=torch.bool)
        for first in range(0, count, chunk):
            part = inclusive[first:first + chunk]
            valid, spheres, tools = checked(part.reshape(-1, dof))
            keep = valid.reshape(-1, ticks).all(dim=1)
            verdict[first:first + part.shape[0]] = keep.cpu()
            spheres = spheres.reshape(part.shape[0], ticks, -1, 4)[keep]
            tools = tools.reshape(part.shape[0], ticks, 7)[keep]
            forward.append(EdgeGeometryBlock(spheres[:, 1:], tools[:, 1:]))
            reverse.append(EdgeGeometryBlock(spheres[:, :-1], tools[:, :-1], reverse=True))
        return verdict

    with phase("build/roadmap-base"):
        samples = _sample_agent_roadmap(world, joints, config, rc)
        roadmap = build_roadmap_base(samples, nodes_valid, rc, edges_valid=edges_valid)
        spheres, tools = node_geometry
        if not forward:
            forward.append(EdgeGeometryBlock(
                spheres.new_empty(0, rc.ticks_per_edge, spheres.shape[1], 4),
                tools.new_empty(0, rc.ticks_per_edge, 7),
            ))
        source = SphereSource(spheres, None, tools, None, edge_blocks=tuple(forward + reverse))
        return AgentGeometry(
            roadmap, source, make_agent_cost(geometry_world, world, geometry_arm, config),
            [], configs_valid, _roadmap_context(geometry_world, geometry_arm, configs_valid),
        )


def build_agent_roadmap(
    world,
    joints: Sequence[str],
    forced: torch.Tensor,
    configs_valid: Callable[[torch.Tensor], torch.Tensor],
    config: Config,
    roadmap_config: Optional[RoadmapConfig] = None,
    roadmap_base: Optional[Roadmap] = None,
    generator: Optional[torch.Generator] = None,
) -> Roadmap:
    """Add request-specific forced nodes to an optional reusable base."""
    rc = roadmap_config if roadmap_config is not None else config.roadmap
    with phase("build/roadmap"):
        if roadmap_base is None:
            samples = _sample_agent_roadmap(world, joints, config, rc)
            roadmap = build_roadmap(forced, samples, configs_valid, rc)
        else:
            with phase("roadmap/augment"):
                roadmap = augment_roadmap(
                    roadmap_base, forced, configs_valid, rc
                )
        low, high = world.get_joint_limits(joints)
        return repair_forced_nodes(
            roadmap,
            forced.shape[0],
            configs_valid,
            rc,
            low.reshape(-1).cpu(),
            high.reshape(-1).cpu(),
            seed=config.search.seed,
            generator=generator,
        )


def build_sphere_pools(
    world, arm: str, roadmap: Roadmap, fk_chunk: Optional[int] = None,
    *, node_geometry: Optional[tuple] = None, fk: Optional[Callable] = None,
) -> SphereSource:
    """FK nodes and undirected edge interiors into one arm's SphereSource (`fk`: the arm's
    make_arm_fk closure, if the caller holds one)."""
    fk_chunk = AdapterConfig().fk_chunk if fk_chunk is None else fk_chunk
    fk = make_arm_fk(world, arm, fk_chunk) if fk is None else fk
    with phase("build/fk-pools" if node_geometry is None else "fk-pools/new-edges"):
        with phase("fk-pools/nodes"):
            node_spheres, node_tool = fk(roadmap.nodes) if node_geometry is None else node_geometry
        with phase("fk-pools/edges"):
            edge_ids = roadmap.undirected_edge_ids
            num_edges, ticks = roadmap.num_edges, roadmap.ticks_per_edge
            edge_spheres = node_spheres.new_empty(
                num_edges, ticks, node_spheres.shape[1], 4
            )
            edge_tool = node_tool.new_empty(num_edges, ticks, 7)
            interior_ticks = max(0, ticks - 1)
            edges_per_batch = max(1, fk_chunk // max(1, interior_ticks))
            for start in range(0, edge_ids.numel(), edges_per_batch):
                forward = edge_ids[start : start + edges_per_batch]
                reverse = roadmap.reverse_edge[forward]
                forward_samples = roadmap.edge_samples(forward)
                reverse_samples = roadmap.edge_samples(reverse)
                assert torch.equal(
                    forward_samples[:, :-1], reverse_samples[:, :-1].flip(1),
                ), "reverse roadmap edges disagree on interpolation ticks"
                assert torch.equal(
                    forward_samples[:, -1], roadmap.nodes[roadmap.edge_to[forward]],
                ), "roadmap edge does not terminate at edge_to"
                assert torch.equal(
                    reverse_samples[:, -1], roadmap.nodes[roadmap.edge_from[forward]],
                ), "reverse roadmap edge does not terminate at edge_from"
                if interior_ticks:
                    spheres, tools = fk(
                        forward_samples[:, :-1].reshape(-1, roadmap.dof)
                    )
                    count = forward.numel()
                    spheres = spheres.reshape(
                        count, interior_ticks, node_spheres.shape[1], 4
                    )
                    tools = tools.reshape(count, interior_ticks, 7)
                sources = roadmap.edge_from[forward].to(edge_spheres.device)
                targets = roadmap.edge_to[forward].to(edge_spheres.device)
                forward = forward.to(edge_spheres.device)
                reverse = reverse.to(edge_spheres.device)
                if interior_ticks:
                    edge_spheres[forward, :-1] = spheres
                    edge_spheres[reverse, :-1] = spheres.flip(1)
                    edge_tool[forward, :-1] = tools
                    edge_tool[reverse, :-1] = tools.flip(1)
                edge_spheres[forward, -1] = node_spheres[targets]
                edge_spheres[reverse, -1] = node_spheres[sources]
                edge_tool[forward, -1] = node_tool[targets]
                edge_tool[reverse, -1] = node_tool[sources]
    return SphereSource(node_spheres, edge_spheres, node_tool, edge_tool)


def augment_sphere_pools(
    world, arm: str, roadmap: Roadmap, base: AgentGeometry,
    forced_count: int, static: StaticValidity, fk_chunk: int, *, fk: Optional[Callable] = None,
) -> SphereSource:
    """Reference certified base blocks and compute only request-specific geometry."""
    if base.context != _roadmap_context(world, arm, static):
        raise ValueError("roadmap cache context changed; rebuild the base before reuse")
    nodes = base.roadmap.nodes.shape[0]
    stop = forced_count + nodes
    assert torch.equal(roadmap.nodes[forced_count:stop], base.roadmap.nodes)
    fk = make_arm_fk(world, arm, fk_chunk) if fk is None else fk
    with phase("build/fk-pools"):
        new_spheres, new_tools = fk(torch.cat((roadmap.nodes[:forced_count], roadmap.nodes[stop:])))
        node_spheres = torch.cat((new_spheres[:forced_count], base.spheres.node_spheres, new_spheres[forced_count:]))
        node_tools = torch.cat((new_tools[:forced_count], base.spheres.node_tool, new_tools[forced_count:]))
        pairs = base.roadmap.num_edges // 2
        reverse_start = int(roadmap.reverse_edge[0]) if pairs else 0
        base_edges = torch.zeros(roadmap.num_edges, dtype=torch.bool)
        base_edges[:pairs] = True
        base_edges[reverse_start:reverse_start + pairs] = True
        extra_ids = (~base_edges).nonzero().flatten()
        with phase("fk-pools/new-graph"):
            extra_graph = Roadmap(
                roadmap.nodes, roadmap.edge_from[extra_ids],
                roadmap.edge_to[extra_ids], roadmap.edge_samples(extra_ids),
            )
        extra = build_sphere_pools(
            world, arm, extra_graph, fk_chunk,
            node_geometry=(node_spheres, node_tools), fk=fk,
        )
        blocks = []
        for section, block in base.spheres.edge_chunks():
            first = section.start if section.start < pairs else reverse_start + section.start - pairs
            if block.spheres.shape[0]:
                blocks.append((first, block))
        offsets = np.r_[0, np.flatnonzero(np.diff(extra_ids.numpy()) != 1) + 1, extra_ids.numel()]
        for first, last in zip(offsets[:-1], offsets[1:]):
            if last > first:
                blocks.append((int(extra_ids[first]), EdgeGeometryBlock(
                    extra.edge_spheres[first:last], extra.edge_tool[first:last],
                )))
        blocks.sort(key=lambda block: block[0])
        cursor = 0
        for first, block in blocks:
            assert first == cursor, "base and request geometry must partition directed edges"
            cursor += block.spheres.shape[0]
        assert cursor == roadmap.num_edges
        edge_blocks = tuple(block for _, block in blocks) or extra.edge_blocks
        return SphereSource(node_spheres, None, node_tools, None, edge_blocks=edge_blocks)


@dataclass(frozen=True)
class AgentGeometry:
    """Roadmap, FK pools, and motion cost shared by skeleton-specific stages."""

    roadmap: Roadmap
    spheres: SphereSource
    cost: CostModel
    forced_index: List[int]
    static: StaticValidity
    context: tuple = ()


def make_agent_cost(world, solo, arm: str, config: Config) -> CostModel:
    distance_fn = None
    if config.cost.distance_metric not in joint_metrics:
        distance_fn = make_arm_distance_fn(
            solo, solo.arms[0], joint_vector(solo), config.cost.distance_metric,
            weights=config.cost.distance_weights or None, normalize_spheres=True,
        )
    return CostModel(
        config.cost, world.get_velocity_limits(world.get_arm_joints(arm)).reshape(-1),
        distance_fn=distance_fn,
    )


def build_agent_geometry(
    world,
    solo,
    arm: str,
    config: Config,
    forced_confs: List[torch.Tensor],
    *,
    roadmap_base: Optional[AgentGeometry] = None,
    fk_chunk: Optional[int] = None,
    static: Optional[StaticValidity] = None,
    forced_configs_validated: bool = False,
    generator: Optional[torch.Generator] = None,
    fk: Optional[Callable] = None,
) -> AgentGeometry:
    """Build one arm's expensive geometry for one or more skeletons."""
    fk_chunk = config.adapter.fk_chunk if fk_chunk is None else fk_chunk
    solo_arm = solo.arms[0]
    if static is None:
        static = make_fixed_scene_validity(
            solo,
            solo_arm,
            config.preflight.allowed_object_penetration,
            fk_chunk=fk_chunk,
        )
    with phase("build/anchors"):
        forced, forced_index = snap_forced(forced_confs)
        if not forced_configs_validated:
            anchors_free = static(forced)
            if not bool(anchors_free.all()):
                bad = torch.nonzero(~anchors_free.cpu()).reshape(-1).tolist()
                raise PreflightError(
                    f"arm {arm}: forced configs {bad} collide with the static world"
                )
    roadmap = build_agent_roadmap(
        solo,
        solo.get_arm_joints(solo_arm),
        forced,
        static,
        config,
        roadmap_base=None if roadmap_base is None else roadmap_base.roadmap,
        generator=generator,
    )
    spheres = (
        augment_sphere_pools(world, arm, roadmap, roadmap_base, forced.shape[0], static, fk_chunk, fk=fk)
        if roadmap_base is not None
        else build_sphere_pools(world, arm, roadmap, fk_chunk, fk=fk)
    )
    return AgentGeometry(
        roadmap=roadmap,
        spheres=spheres,
        cost=make_agent_cost(world, solo, arm, config),
        forced_index=forced_index,
        static=static,
    )


class RoadmapBuilder:
    """Grows one arm's roadmap by forced endpoints, returning a new geometry snapshot.
    `fk` is the arm's FK in `world` (make_arm_fk), for the builder's lifetime."""

    def __init__(self, world, solo, arm: str, config: Config, *,
                 static: Optional[StaticValidity] = None, base: Optional[AgentGeometry] = None):
        self.world, self.solo, self.arm, self.config = world, solo, arm, config
        self.static = static if static is not None else fixed_scene_validity(solo, config)
        self.fk = make_arm_fk(world, arm, config.adapter.fk_chunk)
        self.base = base
        self.geometry: Optional[AgentGeometry] = None
        self.base_offset = 0
        self.generator = torch.Generator().manual_seed(config.search.seed)
        self.linked: set[tuple[int, int]] = set()  # node pairs link() was asked for

    def sample_base(self) -> AgentGeometry:
        """The sampled roadmap the forced endpoints attach to (sampled on first use)."""
        if self.base is None:
            self.base = build_agent_roadmap_base(
                self.solo, self.solo.get_arm_joints(self.solo.arms[0]),
                self.static, self.config, geometry_world=self.world, geometry_arm=self.arm,
            )
        return self.base

    def extend(self, forced_confs: List[torch.Tensor], *, validated: bool = False) -> AgentGeometry:
        config = self.config
        self.sample_base()
        if self.geometry is None:
            self.geometry = build_agent_geometry(
                self.world, self.solo, self.arm, config, forced_confs,
                roadmap_base=self.base, static=self.static,
                forced_configs_validated=validated, generator=self.generator, fk=self.fk,
            )
            self.base_offset = max(self.geometry.forced_index) + 1
            return self.geometry
        if self.base.context != _roadmap_context(self.world, self.arm, self.static):
            raise ValueError("roadmap cache context changed; rebuild the base before reuse")
        old = self.geometry
        unique, inputs = snap_forced(forced_confs)
        if not validated and not bool(self.static(unique).all()):
            raise PreflightError(f"arm {self.arm}: forced configs collide with the static world")
        with phase("roadmap/extend/anchors"):
            distance, indices = torch.cdist(unique, old.roadmap.nodes, p=float("inf")).min(dim=1)
            added = unique[distance > 1e-5]
            indices[distance > 1e-5] = old.roadmap.num_nodes + torch.arange(len(added))
            forced_index = indices[inputs].tolist()
        if not len(added):
            return replace(old, forced_index=forced_index)
        with phase("build/roadmap"):
            nodes = torch.cat((old.roadmap.nodes, added))
            sources, targets, samples = attach_nodes(
                added, self.base.roadmap.nodes, self.static, config.roadmap,
            )
            edge_from, edge_to, ticks = mirrored_edges(
                sources + old.roadmap.num_nodes, targets + self.base_offset, samples,
            )
            roadmap = Roadmap(
                nodes, torch.cat((old.roadmap.edge_from, edge_from)),
                torch.cat((old.roadmap.edge_to, edge_to)), old.roadmap.sample_blocks.concatenate(ticks),
            )
            low, high = self.solo.get_joint_limits(self.solo.get_arm_joints(self.solo.arms[0]))
            roadmap = repair_forced_nodes(
                roadmap, 0, self.static, config.roadmap, low.reshape(-1).cpu(), high.reshape(-1).cpu(),
                forced_nodes=range(old.roadmap.num_nodes, len(nodes)), generator=self.generator,
            )
        self.geometry = self._grown(old, roadmap, forced_index)
        return self.geometry

    def connect(self, source: int, targets: Sequence[int], configs_valid: Callable,
                edges_valid: Optional[Callable] = None) -> bool:
        """Grow the roadmap by a path from node `source` to one of nodes `targets` that passes
        `configs_valid` and `edges_valid` (connect_node), e.g. a mode's checks where its objects
        wall a stage in. False if none is found."""
        low, high = self.solo.get_joint_limits(self.solo.get_arm_joints(self.solo.arms[0]))
        with phase("build/roadmap"):
            roadmap = connect_node(self.geometry.roadmap, source, targets, configs_valid, self.config.roadmap,
                                   low.reshape(-1).cpu(), high.reshape(-1).cpu(), self.generator, edges_valid)
        if roadmap is None:
            return False
        self.geometry = self._grown(self.geometry, roadmap, self.geometry.forced_index)
        return True

    def link(self, pairs: Sequence[tuple[int, int]]) -> None:
        """Grow the roadmap by a straight chain between each node pair clear of the fixed scene
        (link_nodes), e.g. the transits between a skeleton's consecutive actions. A pair asked
        for before is not linked again."""
        pairs = [pair for pair in pairs if tuple(sorted(pair)) not in self.linked]
        self.linked.update(tuple(sorted(pair)) for pair in pairs)
        with phase("build/roadmap"):
            roadmap = link_nodes(self.geometry.roadmap, pairs, self.static, self.config.roadmap)
        if roadmap is not self.geometry.roadmap:
            self.geometry = self._grown(self.geometry, roadmap, self.geometry.forced_index)

    def _grown(self, old: AgentGeometry, roadmap: Roadmap, forced_index: List[int]) -> AgentGeometry:
        """`old` on `roadmap` (old's roadmap with nodes and edges appended), with FK pools for them."""
        with phase("build/fk-pools"):
            spheres, tools = self.fk(roadmap.nodes[old.roadmap.num_nodes:])
            nodes = torch.cat((old.spheres.node_spheres, spheres))
            node_tools = torch.cat((old.spheres.node_tool, tools))
            tail = slice(old.roadmap.num_edges, roadmap.num_edges)
            extra = build_sphere_pools(
                self.world, self.arm, Roadmap(
                    roadmap.nodes, roadmap.edge_from[tail], roadmap.edge_to[tail], roadmap.edge_samples(tail),
                ), self.config.adapter.fk_chunk, node_geometry=(nodes, node_tools), fk=self.fk,
            )
            source = SphereSource(nodes, None, node_tools, None,
                                  edge_blocks=old.spheres.edge_blocks + extra.edge_blocks)
        return replace(old, roadmap=roadmap, spheres=source, forced_index=forced_index)
