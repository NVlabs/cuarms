# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""build_validity: the vectorized mode compose must be BIT-IDENTICAL to the
per-mode loop it replaced.

`reference` is a verbatim copy of the pre-optimization build_validity (mask
helpers included). The rewrite changes only HOW masks are combined (one
0/1-count matmul instead of a Python loop over modes) and WHEN they cross
to the host (once at the end): sums of 0/1 are exact in fp32 (and under
TF32: 0/1 inputs are exact in 10 mantissa bits, accumulation is fp32) far
beyond any realistic member count, so `hits == 0` is order-independent and
the outputs must match exactly, not approximately.
"""
import pytest
import torch

from cuarms.overlap import overlap_any, overlap_swept
from cuarms.problem import SphereSource, Validity
from cuarms.roadmap import Roadmap
from cuarms.spheres import pad_sphere_sets
from cuarms.validity import ModeChecks, build_held_scene_validity, build_validity, roadmap_validity

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _clear_masks_ref(spheres, members, margin):
    return ~overlap_any(spheres.unsqueeze(1), members.unsqueeze(1), margin)


def reference(source, members, mode_members, held_by_mode, margin):
    """build_validity written plainly (a per-mode CPU compose loop). Held parts are checked along
    their sweeps with overlap_swept, which overlap_test checks against dense sampling."""
    num_nodes = source.node_spheres.shape[0]
    edges, ticks = source.edge_spheres.shape[:2]
    num_modes = len(mode_members)
    node = torch.ones((num_nodes, num_modes), dtype=torch.bool)
    edge = torch.ones((edges, num_modes), dtype=torch.bool)
    if not members:
        return Validity(node=node, edge=edge)
    device = source.device
    padded = pad_sphere_sets([member.to(device) for member in members])
    flat_edge = source.edge_spheres.reshape(edges * ticks, -1, 4)
    arm_node = _clear_masks_ref(source.node_spheres, padded, margin).cpu()
    arm_edge = _clear_masks_ref(flat_edge, padded, margin).view(edges, ticks, -1).all(dim=1).cpu()
    op_members = {}
    for mode, op in held_by_mode.items():
        if op is not None:
            op_members.setdefault(op, set()).update(mode_members[mode])
    held_node, held_edge, held_cols = {}, {}, {}
    for op in sorted(op_members):
        ids = sorted(op_members[op])
        held_cols[op] = {member_id: col for col, member_id in enumerate(ids)}
        subset = padded[torch.tensor(ids, dtype=torch.long, device=device)]
        held_node[op] = _clear_masks_ref(source.held_node[op], subset, margin).cpu()
        held_edge[op] = ~overlap_swept(source.held_edge[op], subset, margin).cpu()
    for mode in range(num_modes):
        ids = mode_members[mode]
        if not ids:
            continue
        cols = torch.tensor(ids, dtype=torch.long)
        node[:, mode] = arm_node[:, cols].all(dim=1)
        edge[:, mode] = arm_edge[:, cols].all(dim=1)
        op = held_by_mode.get(mode)
        if op is not None:
            sub = torch.tensor([held_cols[op][i] for i in ids], dtype=torch.long)
            node[:, mode] &= held_node[op][:, sub].all(dim=1)
            edge[:, mode] &= held_edge[op][:, sub].all(dim=1)
    return Validity(node=node, edge=edge)


def make_source(device, v=9, e=7, ticks=4, s=5, held_ops=(3, 8), seed=0):
    gen = torch.Generator().manual_seed(seed)

    def spheres(*shape):
        t = torch.rand(*shape, 4, generator=gen)
        t[..., 3] = t[..., 3] * 0.15 + 0.02
        return t.to(device)

    source = SphereSource(
        node_spheres=spheres(v, s),
        edge_spheres=spheres(e, ticks, s),
        node_tool=torch.zeros(v, 7, device=device),
        edge_tool=torch.zeros(e, ticks, 7, device=device),
    )
    for op in held_ops:
        source.held_node[op] = spheres(v, 2)
        source.held_edge[op] = spheres(e, ticks, 2)
    return source


def make_members(m=6, seed=1):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for k in range(m):
        t = torch.rand(2 + k % 3, 4, generator=gen)
        t[:, 3] = t[:, 3] * 0.2 + 0.02
        out.append(t)
    return out


# empty mode, single member, shared members, held ops owning several modes,
# an op whose modes reference overlapping member subsets
MODE_MEMBERS = [[], [0], [0, 2, 4], [1, 3], [2, 5], [0, 5], [1, 2, 3, 4, 5]]
HELD_BY_MODE = {1: 3, 2: 3, 4: 8, 6: None}


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("penetration", [0.0, 0.02])
@pytest.mark.parametrize("tf32", [False, True])  # cuRobo enables TF32 globally
def test_bit_identical_to_mode_loop_reference(device, penetration, tf32):
    if tf32 and device == "cpu":
        pytest.skip("TF32 is a CUDA matmul mode")
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = tf32
    try:
        source = make_source(device)
        members = make_members()
        got = build_validity(source, members, MODE_MEMBERS, HELD_BY_MODE, penetration)
        want = reference(source, members, MODE_MEMBERS, HELD_BY_MODE, -penetration)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32
    assert torch.equal(got.node, want.node) and torch.equal(got.edge, want.edge)
    assert got.node.device.type == "cpu" and got.node.dtype == torch.bool


@pytest.mark.parametrize("device", DEVICES)
def test_no_members_short_circuit(device):
    source = make_source(device)
    got = build_validity(source, [], [[], []], {}, 0.0)
    assert got.node.all() and got.edge.all()
    assert got.node.shape == (9, 2) and got.edge.shape == (7, 2)


@pytest.mark.parametrize("device", DEVICES)
def test_all_modes_empty_are_fully_valid(device):
    source = make_source(device)
    got = build_validity(source, make_members(), [[], [], []], {0: 3}, 0.0)
    assert got.node.all() and got.edge.all()


def test_held_scene_masks_apply_without_movable_members():
    source = SphereSource(
        node_spheres=torch.zeros(2, 1, 4),
        edge_spheres=torch.zeros(1, 2, 1, 4),
        node_tool=torch.zeros(2, 7),
        edge_tool=torch.zeros(1, 2, 7),
    )
    source.held_node[7] = torch.tensor([
        [[0.0, 0.0, 0.0, 0.1]],
        [[1.0, 0.0, 0.0, 0.1]],
    ])
    source.held_edge[7] = torch.tensor([[[
        [0.0, 0.0, 0.0, 0.1],
    ], [
        [1.0, 0.0, 0.0, 0.1],
    ]]])
    class FarFromX:
        def held(self, _op, rows):
            return rows[..., 0].amax(dim=1) < 0.5

        def held_obstacles(self, _op):
            return ("table",)

    held = build_held_scene_validity(source, {1: 7}, FarFromX())
    validity = build_validity(
        source, [], [[], []], {1: 7}, 0.001, held_scene=held
    )

    assert validity.node[:, 0].tolist() == [True, True]
    assert validity.node[:, 1].tolist() == [True, False]
    assert validity.edge[:, 1].tolist() == [False]


def test_roadmap_validity_has_one_mode():
    roadmap = Roadmap(
        torch.zeros((2, 1)),
        torch.tensor([0, 1]),
        torch.tensor([1, 0]),
        torch.zeros((2, 1, 1)),
    )

    validity = roadmap_validity(roadmap)

    assert validity.node.tolist() == [[True], [True]]
    assert validity.edge.tolist() == [[True], [True]]


@pytest.mark.parametrize("device", DEVICES)
def test_held_sweep_between_ticks_hits_a_thin_rod(device):
    """A 5 mm sphere steps 10 cm per tick across a 5 mm rod: no tick touches the rod, the sweep
    does; 3 cm beside the rod it stays clear."""
    rod = torch.tensor([[[0.0, 0.0, z, 0.005] for z in (-0.02, 0.0, 0.02)]], device=device)  # [1 set, 3, 4]

    def edge(y: float) -> torch.Tensor:  # one edge, three ticks, one sphere moving along x at height y
        return torch.tensor([[[[x, y, 0.0, 0.005]] for x in (-0.15, -0.05, 0.05)]], device=device)

    through, beside = edge(0.0), edge(0.03)
    assert not overlap_any(through.flatten(0, 1).unsqueeze(1), rod.unsqueeze(1), 0.0).any()  # the ticks miss
    assert overlap_swept(through, rod, 0.0).tolist() == [[True]]
    assert overlap_swept(beside, rod, 0.0).tolist() == [[False]]


class _OpenScene:
    """A fixed scene with nothing in it (StaticValidity's interface)."""

    def __call__(self, q):
        return torch.ones(len(q), dtype=torch.bool)

    def held(self, op, spheres):
        return torch.ones(len(spheres), dtype=torch.bool)


def test_mode_checks_judge_a_held_object_along_its_sweep():
    """A held 5 mm sphere at the tool steps 10 cm per tick past a 5 mm rod resting in the mode:
    every tick is clear, the edge through the rod is not, the one 3 cm beside it is."""
    def fk(q):  # no robot spheres; the tool at (x, y, 0)
        tools = torch.cat([q, torch.zeros(len(q), 1), torch.tensor([[1.0, 0.0, 0.0, 0.0]]).expand(len(q), 4)], 1)
        return torch.tensor([[[0.0, 0.0, 0.0, -1.0]]]).expand(len(q), 1, 4), tools

    rod = torch.tensor([[0.0, 0.0, z, 0.005] for z in (-0.02, 0.0, 0.02)])
    held = (0, torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), torch.tensor([[0.0, 0.0, 0.0, 0.005]]))
    checks = ModeChecks(_OpenScene(), fk, [rod], held, allowed_object_penetration=0.0)
    through, beside = (torch.tensor([[[x, y] for x in (-0.15, -0.05, 0.05)]]) for y in (0.0, 0.03))
    assert bool(checks.configs(through[0]).all())
    assert checks.edges(through).tolist() == [False]
    assert checks.edges(beside).tolist() == [True]


def test_ops_holding_the_same_geometry_share_pools_and_checks():
    """Two picks of identical bricks in one grasp (to float noise) compose one pool and are
    checked against the fixed scene once; a different grasp gets its own."""
    from cuarms.spheres import build_held_pools

    source = SphereSource(
        node_spheres=torch.zeros(2, 1, 4),
        edge_spheres=torch.zeros(1, 2, 1, 4),
        node_tool=torch.tensor([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * 2),
        edge_tool=torch.tensor([[[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]] * 2]),
    )
    brick = torch.tensor([[0.0, 0.0, 0.0, 0.005]])
    build_held_pools(source, 1, torch.tensor([0.01, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), brick)
    build_held_pools(source, 2, torch.tensor([0.01 + 1e-7, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0]), brick)
    build_held_pools(source, 3, torch.tensor([0.02, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), brick)
    assert source.held_node[2] is source.held_node[1] and source.held_edge[2] is source.held_edge[1]
    assert source.held_node[3] is not source.held_node[1]

    class CountingValidity:
        calls = 0

        def held(self, _op, rows):
            CountingValidity.calls += 1
            return torch.ones(rows.shape[0], dtype=torch.bool)

        def held_obstacles(self, _op):
            return ("table",)

    held = build_held_scene_validity(source, {0: 1, 1: 2, 2: 3}, CountingValidity())
    assert CountingValidity.calls == 4  # node and edge checks for ops 1 and 3
    assert held.node[2] is held.node[1]
