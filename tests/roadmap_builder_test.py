# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Roadmap building: growing skeleton geometry preserves old node/edge identities and storage;
single-arm validation worlds, their cache keys, and the FK sphere pools."""
from types import SimpleNamespace

import pytest
import torch

from cuarms import roadmap_builder, static_validity
from cuarms.config import Config, RoadmapConfig
from cuarms.problem import EdgeGeometryBlock, SphereSource
from cuarms.roadmap import (
    Roadmap,
    augment_roadmap,
    build_roadmap_base,
    edge_tick_samples_inclusive,
    mirrored_edges,
)
from cuarms.roadmap_builder import build_sphere_pools, ensure_single_arm_worlds
from cuarms.spheres import all_sphere_rows


@pytest.mark.parametrize("reverse_block", [False, True])
def test_append_only_geometry_and_deduplicated_requests(monkeypatch, reverse_block):
    config = Config(roadmap=RoadmapConfig(num_nodes=16, knn=4, max_edge_distance=0.8, tick_step=0.2))
    static = lambda q: torch.ones(len(q), dtype=torch.bool)
    base = build_roadmap_base(torch.linspace(0, 2, 16)[:, None], static, config.roadmap)
    def no_dense_samples(_):
        raise AssertionError("cached geometry must not materialize every edge sample")
    monkeypatch.setattr(Roadmap, "edge_ticks", property(no_dense_samples))
    graph = augment_roadmap(base, torch.tensor([[0.01]]), static, config.roadmap)
    calls = []

    def fk(q):
        calls.append(len(q))
        spheres = torch.cat((q.expand(-1, 3), torch.full_like(q, 0.1)), dim=1)[:, None]
        tools = torch.cat((q.expand(-1, 3), torch.tensor([[1., 0., 0., 0.]]).expand(len(q), -1)), dim=1)
        return spheres, tools

    monkeypatch.setattr(roadmap_builder, "make_arm_fk", lambda *args: fk)
    monkeypatch.setattr(roadmap_builder, "_roadmap_context", lambda *args: ("context",))
    world = SimpleNamespace(
        arms=["arm"], get_arm_joints=lambda arm: ["q"],
        get_joint_limits=lambda joints: (torch.tensor([-3.]), torch.tensor([3.])),
    )
    source = roadmap_builder.build_sphere_pools(world, "arm", graph)
    if reverse_block:
        edge, tools = source.edge_spheres, source.edge_tool
        source = SphereSource(source.node_spheres, None, source.node_tool, None, edge_blocks=(
            EdgeGeometryBlock(edge[:2], tools[:2]),
            EdgeGeometryBlock(edge[2:].flip(1), tools[2:].flip(1), reverse=True),
        ))
    original = roadmap_builder.AgentGeometry(graph, source, object(), [0], static)
    builder = roadmap_builder.RoadmapBuilder(
        world, world, "arm", config, static=static,
        base=SimpleNamespace(roadmap=base, context=("context",)),
    )
    builder.geometry, builder.base_offset = original, 1
    requested = [torch.tensor([0.01]), torch.tensor([0.22]), torch.tensor([0.22]), torch.tensor([1.23])]
    updated = builder.extend(requested, validated=True)
    assert updated.forced_index == [0, graph.num_nodes, graph.num_nodes, graph.num_nodes + 1]
    assert updated.roadmap is not graph
    assert torch.equal(updated.roadmap.nodes[:graph.num_nodes], graph.nodes)
    assert torch.equal(updated.roadmap.edge_from[:graph.num_edges], graph.edge_from)
    assert torch.equal(updated.roadmap.edge_to[:graph.num_edges], graph.edge_to)
    assert torch.equal(updated.roadmap.edge_samples(slice(graph.num_edges)), graph.edge_samples(slice(None)))
    assert all(a is b for (a, _), (b, _) in zip(graph.sample_blocks.blocks, updated.roadmap.sample_blocks.blocks))
    assert all(left is right for left, right in zip(source.edge_blocks, updated.spheres.edge_blocks))
    expected = roadmap_builder.build_sphere_pools(world, "arm", updated.roadmap)
    assert torch.equal(torch.cat(all_sphere_rows(updated.spheres, None)), torch.cat(all_sphere_rows(expected, None)))
    calls.clear()
    repeated = builder.extend(requested, validated=True)
    assert repeated.roadmap is updated.roadmap and calls == []
    assert builder.generator.initial_seed() == config.search.seed
    assert original.roadmap is graph and original.spheres is source


@pytest.mark.parametrize("max_edge_distance", [1.0, 0.001])
def test_base_geometry_is_retained_and_shared_without_base_fk(monkeypatch, max_edge_distance):
    from cuarms.config import Config, RoadmapConfig
    from cuarms.roadmap import augment_roadmap
    from cuarms.spheres import all_sphere_rows


    config = Config(roadmap=RoadmapConfig(num_nodes=12, knn=3, max_edge_distance=max_edge_distance, tick_step=0.25))
    samples = torch.linspace(0.0, 2.0, 24)[:, None]
    calls = []


    def fk(q):
        calls.append(q.clone())
        xyz = q.expand(-1, 3)
        spheres = torch.cat((xyz, torch.full_like(q, 0.1)), dim=1)[:, None]
        tools = torch.cat((xyz, torch.tensor([[1., 0., 0., 0.]]).expand(len(q), -1)), dim=1)
        return spheres, tools


    def check(q):
        spheres, tools = fk(q)
        return static_validity._CheckedConfigs(q[:, 0] != samples[1, 0], spheres, tools)


    world = SimpleNamespace(arms=["arm"], get_arm_joints=lambda arm: ["q"],
                            get_velocity_limits=lambda joints: torch.ones(1))
    static = SimpleNamespace(check=check)
    monkeypatch.setattr(roadmap_builder, "make_arm_fk", lambda *args: fk)
    monkeypatch.setattr(roadmap_builder, "_sample_agent_roadmap", lambda *args: samples)
    monkeypatch.setattr(roadmap_builder, "_roadmap_context", lambda *args: ("same-context",))
    base = roadmap_builder.build_agent_roadmap_base(world, ["q"], static, config)
    assert sum(torch.equal(q, samples) for q in calls) == 1
    expected_spheres, expected_tools = fk(base.roadmap.nodes)
    assert torch.equal(base.spheres.node_spheres, expected_spheres)
    assert torch.equal(base.spheres.node_tool, expected_tools)
    for forced in (torch.tensor([[0.01], [0.91]]), torch.tensor([[0.02], [0.92], [1.1]])):
        roadmap = augment_roadmap(base.roadmap, forced, lambda q: check(q).valid, config.roadmap)
        calls.clear()
        source = roadmap_builder.augment_sphere_pools(world, "arm", roadmap, base, len(forced), static, 10)
        computed = sum(len(q) for q in calls)
        base_edge_count = base.roadmap.num_edges
        assert computed == len(forced) + (roadmap.num_edges - base_edge_count) // 2 * (roadmap.ticks_per_edge - 1)
        expected = build_sphere_pools(world, "arm", roadmap, 10)
        assert torch.equal(torch.cat(all_sphere_rows(source, None)), torch.cat(all_sphere_rows(expected, None)))
        retained = {block.spheres.untyped_storage().data_ptr() for block in source.edge_blocks}
        assert all(block.spheres.untyped_storage().data_ptr() in retained
                   for block in base.spheres.edge_blocks if block.spheres.numel())
    monkeypatch.setattr(roadmap_builder, "_roadmap_context", lambda *args: ("changed-context",))
    with pytest.raises(ValueError, match="context changed"):
        roadmap_builder.augment_sphere_pools(world, "arm", roadmap, base, len(forced), static, 10)



def test_cache_context_tracks_execution_and_validation_geometry(monkeypatch):
    def world():
        params = SimpleNamespace(**{name: torch.zeros(1) for name in (
            "fixed_transforms", "link_map", "joint_map", "joint_map_type",
            "joint_offset_map", "tool_frame_map", "link_spheres", "link_sphere_idx_map",
        )})
        return SimpleNamespace(
            arms=["arm"], device="cpu", active_joints=["q", "finger"],
            object_names=(), obstacle_names=(),
            kinematics_params=params, q=torch.zeros(2), scene_collision_checker=object(),
            get_arm_joints=lambda arm: ["q"], active_joint_indices=lambda names: [0],
            get_tool_link=lambda arm: "tool",
        )
    execution, validation = world(), world()
    static = SimpleNamespace(arm_clear=None, scene=SimpleNamespace(
        world=validation, names=(), allowed_penetration=0.001, pairs=None,
    ))
    monkeypatch.setattr(static_validity, "joint_vector", lambda w: w.q)
    monkeypatch.setattr(roadmap_builder, "joint_vector", lambda w: w.q)
    monkeypatch.setattr(static_validity, "arm_sphere_indices", lambda *args: torch.zeros(1, dtype=torch.long))
    first = static_validity.make_fixed_scene_validity(validation, "arm", 0.001)
    second = static_validity.make_fixed_scene_validity(validation, "arm", 0.001)
    assert roadmap_builder._roadmap_context(execution, "arm", first) == roadmap_builder._roadmap_context(execution, "arm", second)
    initial = roadmap_builder._roadmap_context(execution, "arm", static)
    execution.q[0] = 1  # active arm joints are inputs to FK, not cache context
    assert roadmap_builder._roadmap_context(execution, "arm", static) == initial
    for model in (execution, validation):
        before = roadmap_builder._roadmap_context(execution, "arm", static)
        model.kinematics_params.link_spheres.add_(1)
        assert roadmap_builder._roadmap_context(execution, "arm", static) != before
        before = roadmap_builder._roadmap_context(execution, "arm", static)
        model.q[1] += 1
        assert roadmap_builder._roadmap_context(execution, "arm", static) != before
    before = roadmap_builder._roadmap_context(execution, "arm", static)
    static.arm_clear = lambda spheres: None
    assert roadmap_builder._roadmap_context(execution, "arm", static) != before
    box = SimpleNamespace(pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    validation.get_object = lambda name: box
    static.scene.names = ("box",)
    before = roadmap_builder._roadmap_context(execution, "arm", static)
    assert roadmap_builder._roadmap_context(execution, "arm", static) == before
    box.pose = [0.0, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]
    assert roadmap_builder._roadmap_context(execution, "arm", static) != before



@pytest.mark.parametrize("same_world,same_arm,expected_calls", [(True, True, 1), (True, False, 2), (False, True, 2)])
def test_cache_context_deduplicates_only_identical_world_and_arm(monkeypatch, same_world, same_arm, expected_calls):
    execution = SimpleNamespace(arms=["arm"], scene_collision_checker=object())
    validation = execution if same_world else SimpleNamespace(arms=["arm"], scene_collision_checker=object())
    arm = "arm" if same_arm else "other"
    static = SimpleNamespace(arm_clear=None, scene=SimpleNamespace(
        world=validation, names=(), allowed_penetration=0.01, pairs=(),
    ))
    calls = []


    def context(world, arm):
        calls.append((world, arm))
        return (id(world), arm)


    monkeypatch.setattr(roadmap_builder, "_kinematic_context", context)
    actual = roadmap_builder._roadmap_context(execution, arm, static)
    assert actual[:2] == ((id(execution), arm), (id(validation), "arm"))
    assert len(calls) == expected_calls



def test_ensure_single_arm_worlds_caches_and_keys():
    built = []
    cache = {}
    worlds = ensure_single_arm_worlds(
        2, cache, lambda i: built.append(i) or f"w{i}", key=lambda i: ("case", i)
    )
    assert worlds == ["w0", "w1"] and built == [0, 1]
    again = ensure_single_arm_worlds(2, cache, lambda i: built.append(i) or f"w{i}",
                                     key=lambda i: ("case", i))
    assert again == worlds and built == [0, 1]  # cache hit, no rebuild
    assert set(cache) == {("case", 0), ("case", 1)}



@pytest.mark.parametrize("ticks", [1, 3])
def test_sphere_pools_match_dense_directed_fk(monkeypatch, ticks):
    nodes = torch.tensor([
        [0.0, 0.0],
        [1.0, 0.0],
        [1.0, 1.0],
        [0.0, 1.0],
    ])
    pair_from = torch.tensor([0, 1, 2, 3])
    pair_to = torch.tensor([1, 2, 3, 0])
    inclusive = edge_tick_samples_inclusive(
        nodes[pair_from], nodes[pair_to], ticks=ticks
    )
    edge_from, edge_to, edge_ticks = mirrored_edges(
        pair_from, pair_to, inclusive
    )
    roadmap = Roadmap(nodes, edge_from, edge_to, edge_ticks)


    def no_dense_samples(_):
        raise AssertionError("FK must gather chunks, not materialize all edge samples")


    monkeypatch.setattr(Roadmap, "edge_ticks", property(no_dense_samples))


    def fk(q):
        xyz = torch.cat([q, torch.ones((q.shape[0], 1))], dim=1)
        spheres = torch.stack([
            torch.cat([xyz, torch.full((q.shape[0], 1), 0.1)], dim=1),
            torch.cat([xyz + 0.5, torch.full((q.shape[0], 1), 0.2)], dim=1),
        ], dim=1)
        tools = torch.cat([
            xyz,
            torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(q.shape[0], 1),
        ], dim=1)
        return spheres, tools


    monkeypatch.setattr(roadmap_builder, "make_arm_fk", lambda world, arm, chunk: fk)
    source = build_sphere_pools(object(), "arm", roadmap, fk_chunk=5)
    expected_node_spheres, expected_node_tools = fk(nodes)
    dense_ticks = torch.cat((inclusive[:, 1:], inclusive[:, :-1].flip(1)))
    expected_spheres, expected_tools = fk(dense_ticks.reshape(-1, 2))
    assert torch.equal(source.node_spheres, expected_node_spheres)
    assert torch.equal(source.node_tool, expected_node_tools)
    assert torch.equal(
        source.edge_spheres,
        expected_spheres.reshape(roadmap.num_edges, ticks, 2, 4),
    )
    assert torch.equal(
        source.edge_tool,
        expected_tools.reshape(roadmap.num_edges, ticks, 7),
    )



@pytest.mark.parametrize("edge,tick,message", [
    (2, -1, "terminate at edge_to"),
    (5, -1, "terminate at edge_from"),
    (5, 0, "interpolation ticks"),
])
def test_chunked_fk_rejects_corrupt_samples_in_later_chunks(monkeypatch, edge, tick, message):
    nodes = torch.arange(4, dtype=torch.float32)[:, None]
    pair_from, pair_to = torch.arange(3), torch.arange(1, 4)
    inclusive = edge_tick_samples_inclusive(nodes[pair_from], nodes[pair_to], ticks=3)
    dense = torch.cat((inclusive[:, 1:], inclusive[:, :-1].flip(1)))
    dense[edge, tick] += 10
    graph = Roadmap(nodes, torch.cat((pair_from, pair_to)), torch.cat((pair_to, pair_from)), dense)
    monkeypatch.setattr(roadmap_builder, "make_arm_fk", lambda *_: lambda q: (
        torch.zeros(len(q), 1, 4), torch.zeros(len(q), 7),
    ))
    with pytest.raises(AssertionError, match=message):
        build_sphere_pools(object(), "arm", graph, fk_chunk=2)
