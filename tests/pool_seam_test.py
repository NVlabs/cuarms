# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Bit-identity gate for the pool read seam (trial-overlays S1): pool_rows /
all_sphere_rows / pool_layout must return exactly the tensors the inline
flat-pool reference arithmetic returned, so seam conversions cannot change behavior."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from cuarms.candidates import (
    Candidate,
    Edge,
    SpherePlan,
    Wait,
    gather_plan_spheres,
    plan_assembly,
)
from cuarms.spheres import (
    build_held_pools,
    all_sphere_rows,
    node_pool_index,
    pool_edge_rows,
    pool_layout,
    pool_node_row,
    pool_rows,
)
from toy import held_grasp, line_with_siding, reference_flat_pool, sphere_source

HELD_OP = 7
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _source_with_held(device="cpu"):
    roadmap, _ = line_with_siding()
    source = sphere_source(roadmap)
    for name in ("node_spheres", "edge_spheres", "node_tool", "edge_tool"):
        setattr(source, name, getattr(source, name).to(device))
    pose, spheres = held_grasp()
    build_held_pools(source, HELD_OP, pose, spheres)
    return roadmap, source


def test_pool_layout_matches_inline_row_math():
    roadmap, source = _source_with_held()
    layout = pool_layout(source)
    n, num_edges = roadmap.ticks_per_edge, roadmap.num_edges
    assert layout.rows_total == num_edges * n + roadmap.num_nodes
    assert layout.rows_total == reference_flat_pool(source, None).shape[0]
    for node in range(roadmap.num_nodes):
        assert layout.node_row(node) == num_edges * n + node
        assert layout.node_row(node) == node_pool_index(roadmap, node)
    for edge in (0, num_edges - 1):
        assert torch.equal(
            layout.edge_rows(edge), edge * n + torch.arange(n, dtype=torch.long)
        )
        for tick in range(n):
            assert layout.edge_row(edge, tick) == edge * n + tick


@pytest.mark.parametrize("device", DEVICES)
def test_pool_rows_matches_reference_flat_pool(device):
    roadmap, source = _source_with_held(device)
    layout = pool_layout(source)
    for held in (None, HELD_OP):
        pool = reference_flat_pool(source, held)
        flat = torch.tensor([0, layout.edge_row(1, 2), layout.node_row(3),
                             layout.rows_total - 1])
        grid = flat.reshape(2, 2)  # gather_plan_spheres indexes with [K, H]
        assert torch.equal(pool_rows(source, held, flat), pool[flat])
        assert torch.equal(pool_rows(source, held, grid), pool[grid])
        row = layout.node_row(roadmap.num_nodes - 1)  # int index, [S, 4]
        assert torch.equal(pool_rows(source, held, row), pool[row])


@pytest.mark.parametrize("device", DEVICES)
def test_pool_rows_only_copies_requested_rows(device):
    _, source = _source_with_held(device)
    layout = pool_layout(source)
    rows = torch.tensor([0, layout.node_row(0)])
    expected = reference_flat_pool(source, HELD_OP)[rows.to(device)]

    got = pool_rows(source, HELD_OP, rows)
    assert torch.equal(got, expected)
    assert got.untyped_storage().nbytes() == got.numel() * got.element_size()


@pytest.mark.parametrize("device", DEVICES)
def test_pool_rows_preserves_mixed_order_shape_and_storage(device):
    _, source = _source_with_held(device)
    layout = pool_layout(source)
    boundary = layout.num_edges * layout.ticks_per_edge
    values = torch.tensor([
        [0, boundary - 1, boundary],
        [layout.rows_total - 1, boundary, 0],
    ])
    wide = torch.empty((2, 6), dtype=torch.long)
    wide[:, ::2] = values
    rows = wide[:, ::2]
    assert not rows.is_contiguous()

    index_devices = ["cpu"] + (["cuda"] if device == "cuda" else [])
    for held in (None, HELD_OP):
        pool = reference_flat_pool(source, held)
        for index_device in index_devices:
            if index_device == "cpu":
                index = rows
            else:
                device_wide = wide.to(index_device)
                index = device_wide[:, ::2]
                assert not index.is_contiguous()
            got = pool_rows(source, held, index)
            expected = pool[index.to(device)]
            assert torch.equal(got, expected)
            assert got.shape == (*rows.shape, pool.shape[1], 4)
            assert got.device == pool.device
            assert got.dtype == pool.dtype
            assert got.is_contiguous()

        edge_piece, node_piece = all_sphere_rows(source, held)
        edge_before, node_before = edge_piece.clone(), node_piece.clone()
        got = pool_rows(source, held, rows)
        got.zero_()
        assert torch.equal(edge_piece, edge_before)
        assert torch.equal(node_piece, node_before)


@pytest.mark.parametrize("device", DEVICES)
def test_pool_rows_scalar_and_empty_shapes(device):
    _, source = _source_with_held(device)
    layout = pool_layout(source)
    rows = torch.empty((2, 0), dtype=torch.long)
    for held in (None, HELD_OP):
        pool = reference_flat_pool(source, held)
        assert torch.equal(pool_rows(source, held, rows), pool[rows.to(device)])
        for row in (0, layout.node_row(0)):
            expected = pool[row]
            assert torch.equal(pool_rows(source, held, row), expected)
            assert torch.equal(pool_rows(source, held, torch.tensor(row)), expected)
            edge_piece, node_piece = all_sphere_rows(source, held)
            edge_before, node_before = edge_piece.clone(), node_piece.clone()
            pool_rows(source, held, row).zero_()
            assert torch.equal(edge_piece, edge_before)
            assert torch.equal(node_piece, node_before)


@pytest.mark.parametrize("device", DEVICES)
def test_pool_rows_rejects_invalid_scalar_and_cpu_tensor_rows(device):
    _, source = _source_with_held(device)
    rows_total = pool_layout(source).rows_total
    for held in (None, HELD_OP):
        for row in (-1, rows_total):
            with pytest.raises(IndexError, match="outside flat sphere pool"):
                pool_rows(source, held, row)
            if device == "cpu":
                for index in (
                    torch.tensor(row),
                    torch.tensor([row]),
                    torch.tensor([[0, row]]),
                ):
                    with pytest.raises(IndexError, match="outside flat sphere pool"):
                        pool_rows(source, held, index)


def _exercise_invalid_cuda_pool_row(
    bound: str, shape: str, index_device: str, zero_width: bool
) -> None:
    """Child-process entry point: a device assertion poisons its CUDA context."""
    _, source = _source_with_held("cuda")
    if zero_width:
        source.node_spheres = source.node_spheres[:, :0]
        source.edge_spheres = source.edge_spheres[:, :, :0]
    rows_total = pool_layout(source).rows_total
    row = -1 if bound == "negative" else rows_total
    values = {
        "scalar": torch.tensor(row),
        "flat": torch.tensor([0, row]),
        "shaped": torch.tensor([[0, row]]),
    }
    index = values[shape].to(index_device)
    pool_rows(source, None, index)
    torch.cuda.synchronize()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    "bound,shape,index_device,zero_width",
    [
        ("negative", "scalar", "cpu", False),
        ("upper", "flat", "cuda", False),
        ("negative", "shaped", "cuda", False),
        ("upper", "flat", "cuda", True),
    ],
)
def test_pool_rows_cuda_rejects_invalid_tensor_rows(
    bound, shape, index_device, zero_width
):
    root = Path(__file__).resolve().parents[1]  # the cuarms project
    code = (
        "from pool_seam_test import "
        "_exercise_invalid_cuda_pool_row as run; "
        f"run({bound!r}, {shape!r}, {index_device!r}, {zero_width!r})"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(root / "src"), str(root / "tests"), env.get("PYTHONPATH", "")]
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    output = completed.stdout + completed.stderr
    assert completed.returncode != 0, output
    assert "pool row outside flat sphere pool" in output
    assert "device-side assert triggered" in output


@pytest.mark.parametrize("device", DEVICES)
def test_pool_rows_zero_sphere_width(device):
    _, source = _source_with_held(device)
    source.node_spheres = source.node_spheres[:, :0]
    source.edge_spheres = source.edge_spheres[:, :, :0]
    layout = pool_layout(source)
    rows = torch.tensor([0, layout.node_row(0)])
    for held in (None, HELD_OP):
        got = pool_rows(source, held, rows)
        assert torch.equal(got, reference_flat_pool(source, held)[rows.to(device)])
    if device == "cpu":
        with pytest.raises(IndexError, match="outside flat sphere pool"):
            pool_rows(source, None, torch.tensor([layout.rows_total]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_pool_rows_cuda_copy_tile_boundaries():
    for width in (63, 64, 65):
        _, source = _source_with_held("cuda")
        source.node_spheres = source.node_spheres[:, :1].repeat(1, width, 1)
        source.edge_spheres = source.edge_spheres[:, :, :1].repeat(1, 1, width, 1)
        layout = pool_layout(source)
        boundary = layout.num_edges * layout.ticks_per_edge
        rows = torch.tensor([
            [0, boundary - 1, boundary],
            [layout.rows_total - 1, boundary, 0],
        ])
        for held in (None, HELD_OP):
            pool = reference_flat_pool(source, held)
            assert torch.equal(pool_rows(source, held, rows), pool[rows.cuda()])


def test_all_sphere_rows_recompose_to_reference_flat_pool():
    _, source = _source_with_held()
    for held in (None, HELD_OP):
        assert torch.equal(
            torch.cat(all_sphere_rows(source, held)), reference_flat_pool(source, held)
        )


@pytest.mark.parametrize("device", DEVICES)
def test_pool_semantic_reads_match_reference(device):
    _, source = _source_with_held(device)
    layout = pool_layout(source)
    for held in (None, HELD_OP):
        pool = reference_flat_pool(source, held)
        for edge in (0, layout.num_edges - 1):
            rows = pool_edge_rows(source, held, edge)
            first = layout.edge_row(edge)
            assert torch.equal(rows, pool[first : first + layout.ticks_per_edge])
            if held is not None:
                assert rows.untyped_storage().nbytes() == rows.numel() * rows.element_size()
        for node in (0, layout.num_nodes - 1):
            row = pool_node_row(source, held, node)
            assert torch.equal(row, pool[layout.node_row(node)])
            if held is not None:
                assert row.untyped_storage().nbytes() == row.numel() * row.element_size()

    with pytest.raises(AssertionError):
        pool_edge_rows(source, None, -1)
    with pytest.raises(AssertionError):
        pool_node_row(source, None, layout.num_nodes)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_sphere_plan_promotes_rows_only_when_dense_gather_uses_them():
    roadmap, source = _source_with_held("cuda")
    layout = pool_layout(source)
    rows = torch.tensor([
        [0, layout.node_row(0)],
        [layout.edge_row(1, 1), layout.node_row(2)],
    ])
    plan = SpherePlan(
        candidate_sources=[("tick", 0), ("tick", 1)],
        tick_rows=rows,
        swept=None,
    )
    candidates = [
        Candidate((Edge(0, 1),), 1, 0.0),
        Candidate((Wait(0),), 0, 0.0),
    ]

    plan_assembly(roadmap, candidates, plan)
    assert plan.tick_rows.device.type == "cpu"
    spec = SimpleNamespace(spheres=source)
    expected = reference_flat_pool(source, HELD_OP)[rows.cuda()]
    first = gather_plan_spheres(spec, plan, HELD_OP).per_tick
    assert torch.equal(first, expected)
    assert plan.tick_rows.device.type == "cuda"
    pointer = plan.tick_rows.data_ptr()
    second = gather_plan_spheres(spec, plan, HELD_OP).per_tick
    assert torch.equal(second, expected)
    assert plan.tick_rows.data_ptr() == pointer
