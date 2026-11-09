# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Shared edge blocks must gather and collide exactly like dense geometry."""
import pytest
import torch

from cuarms.problem import EdgeGeometryBlock, SphereSource
from cuarms.spheres import all_sphere_rows, build_held_pools, pool_edge_rows, pool_layout, pool_rows
from cuarms.validity import build_validity
from toy import held_grasp, line_with_siding, reference_flat_pool, sphere_source

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("width", [0, 1, 3])
def test_shared_blocks_match_dense_geometry(device, width):
    roadmap, _ = line_with_siding()
    original = sphere_source(roadmap)
    node = original.node_spheres[:, :1].repeat(1, width, 1).to(device)
    edge = original.edge_spheres[:, :, :1].repeat(1, 1, width, 1).to(device)
    node_tool, edge_tool = original.node_tool.to(device), original.edge_tool.to(device)
    dense = SphereSource(node, edge, node_tool, edge_tool)
    blocks = tuple(EdgeGeometryBlock(edge[a:b], edge_tool[a:b])
                   for a, b in ((0, 2), (2, 2), (2, roadmap.num_edges)))
    shared = SphereSource(node, None, node_tool, None, edge_blocks=blocks)
    for source in (dense, shared):
        build_held_pools(source, 7, *held_grasp())
    for held in (None, 7):
        expected = reference_flat_pool(dense, held)
        rows = torch.arange(pool_layout(shared).rows_total - 1, -1, -1)
        assert torch.equal(pool_rows(shared, held, rows), expected[rows])
        assert torch.equal(torch.cat(all_sphere_rows(shared, held)), expected)
        for e in range(roadmap.num_edges):
            assert torch.equal(pool_edge_rows(shared, held, e), pool_edge_rows(dense, held, e))
    assert shared.edge_blocks[0].spheres.untyped_storage().data_ptr() == edge.untyped_storage().data_ptr()
    view = shared.skeleton_view()
    assert view.edge_blocks is shared.edge_blocks
    assert not view.held_node and not view.held_edge
    if width:
        members = [torch.tensor([[0.0, 0.0, 0.0, 0.1]], device=device)]
        expected = build_validity(dense, members, [[0], [], [0]], {2: 7}, 0.0)
        actual = build_validity(shared, members, [[0], [], [0]], {2: 7}, 0.0)
        assert torch.equal(actual.node, expected.node)
        assert torch.equal(actual.edge, expected.edge)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("width", [0, 1, 3])
@pytest.mark.parametrize("pairs", [0, 1, 5])
def test_bidirectional_views_match_dense_geometry(device, width, pairs):
    ticks = 4
    generator = torch.Generator().manual_seed(14)
    inclusive = torch.rand(pairs, ticks + 1, width, 4, generator=generator).to(device)
    tool = torch.rand(pairs, ticks + 1, 7, generator=generator).to(device)
    tool[..., 3:] = torch.tensor([1., 0., 0., 0.], device=device)
    nodes = torch.rand(3, width, 4, generator=generator).to(device)
    node_tool = torch.zeros(3, 7, device=device)
    node_tool[:, 3] = 1
    extra = torch.rand(2, ticks, width, 4, generator=generator).to(device)
    extra_tool = node_tool[:2, None].repeat(1, ticks, 1)
    blocks = (
        EdgeGeometryBlock(inclusive[:, 1:], tool[:, 1:]),
        EdgeGeometryBlock(extra[:0], extra_tool[:0]),
        EdgeGeometryBlock(extra, extra_tool),
        EdgeGeometryBlock(inclusive[:, :-1], tool[:, :-1], reverse=True),
    )
    edges = torch.cat((inclusive[:, 1:], extra, inclusive[:, :-1].flip(1)))
    tools = torch.cat((tool[:, 1:], extra_tool, tool[:, :-1].flip(1)))
    dense = SphereSource(nodes, edges, node_tool, tools)
    shared = SphereSource(nodes, None, node_tool, None, edge_blocks=blocks)
    for source in (dense, shared):
        build_held_pools(source, 7, *held_grasp())
    for held in (None, 7):
        expected = reference_flat_pool(dense, held)
        rows = torch.arange(len(expected) - 1, -1, -1).repeat(2).reshape(2, -1)
        assert torch.equal(pool_rows(shared, held, rows), expected[rows])
        assert torch.equal(pool_rows(shared, held, 0), expected[0])
        assert pool_rows(shared, held, torch.empty(0, dtype=torch.long)).shape == (0, *expected.shape[1:])
        assert torch.equal(torch.cat(all_sphere_rows(shared, held)), expected)
        for edge in range(shared.num_edges):
            assert torch.equal(pool_edge_rows(shared, held, edge), pool_edge_rows(dense, held, edge))
    assert shared.edge_blocks is shared.skeleton_view().edge_blocks
    assert shared.storage_bytes == sum(t.untyped_storage().nbytes() for t in (
        nodes, node_tool, inclusive, tool, extra, extra_tool,
    ))
    if pairs > 1:
        assert shared.storage_bytes < dense.storage_bytes
    if width:
        members = [torch.tensor([[0.5, 0.5, 0.5, 0.05]], device=device)]
        expected = build_validity(dense, members, [[0], [], [0]], {2: 7}, 0.0)
        actual = build_validity(shared, members, [[0], [], [0]], {2: 7}, 0.0)
        assert torch.equal(actual.node, expected.node)
        assert torch.equal(actual.edge, expected.edge)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reverse", [False, True])
def test_single_strided_block_gather_does_not_materialize(monkeypatch, device, reverse):
    storage = torch.arange(2 * 5 * 3 * 4, dtype=torch.float32, device=device).reshape(2, 5, 3, 4)
    spheres = storage[:, 1:]
    tools = torch.zeros(2, 4, 7, device=device)
    source = SphereSource(torch.zeros(1, 3, 4, device=device), None,
                          torch.zeros(1, 7, device=device), None,
                          edge_blocks=(EdgeGeometryBlock(spheres, tools, reverse),))
    expected = (spheres.flip(1) if reverse else spheres).flatten(0, 1)

    def no_copy(*args, **kwargs):
        raise AssertionError("row gather must not materialize an edge block")

    monkeypatch.setattr(torch.Tensor, "flip", no_copy)
    assert torch.equal(pool_rows(source, None, torch.arange(8)), expected)


@pytest.mark.parametrize("device", DEVICES)
def test_dense_strided_sphere_coordinates_remain_supported(device):
    storage = torch.arange(2 * 4 * 6 * 8, dtype=torch.float32, device=device).reshape(2, 4, 6, 8)
    spheres = storage[:, :, ::2, ::2]
    source = SphereSource(torch.zeros(1, 3, 4, device=device), spheres,
                          torch.zeros(1, 7, device=device), torch.zeros(2, 4, 7, device=device))
    assert torch.equal(pool_rows(source, None, torch.arange(8)), spheres.flatten(0, 1))
