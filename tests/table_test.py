# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Collision-table semantics on synthetic spheres, and the gated slot
verdicts (row/cluster gate + pair kernels) against their dense reference."""
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import cuarms.table as table_module
from cuarms.config import TableConfig
from cuarms.overlap import gate_pairs, overlap_any
from cuarms.problem import EdgeGeometryBlock, SphereSource
from cuarms.spheres import PAD_RADIUS, pad_rows, pad_sphere_sets, reduce_swept
from cuarms.table import (
    AgentRoundSpheres,
    CollisionTable,
    _PrebuiltSlotStore,
    PrebuiltTables,
    _slot_gate_rows,
    _slot_verdicts_dense,
    _slot_verdicts_gated,
    build_table,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def sphere(x, y=0.0, r=0.1):
    return torch.tensor([x, y, 0.0, r])


def tick_candidate(*ticks):
    """Each tick is one sphere -> [T, 1, 4]."""
    return torch.stack([s.unsqueeze(0) for s in ticks])


def agent(per_tick=None, swept=None):
    kinds = []
    if per_tick is not None:
        kinds += [("tick", row) for row in range(per_tick.shape[0])]
    if swept is not None:
        kinds += [("swept", row) for row in range(swept.shape[0])]
    return AgentRoundSpheres(
        candidate_sources=kinds,
        per_tick=per_tick,
        swept=swept,
    )


CFG = TableConfig()


def test_tick_alignment_matters():
    # Both agents pass through x=0.3, but at different ticks: no collision.
    a = agent(per_tick=tick_candidate(sphere(0.3), sphere(0.6), sphere(0.9)).unsqueeze(0))
    b = agent(per_tick=tick_candidate(sphere(0.9), sphere(0.6), sphere(0.3)).unsqueeze(0))
    table = build_table([a, b], CFG)
    assert table.collides(0, 1, 0, 0)  # they meet at tick 1 (x=0.6)

    b2 = agent(per_tick=tick_candidate(sphere(0.6), sphere(0.3), sphere(0.0)).unsqueeze(0))
    table2 = build_table([a, b2], CFG)
    # a: .3 .6 .9 ; b2: .6 .3 .0 -> per-tick gaps .3, .3, .9 all > 2r + margin
    assert not table2.collides(0, 1, 0, 0)
    assert not table2.collides(1, 0, 0, 0)  # symmetric


def test_swept_ignores_time():
    # Swept set at x=0.6 blocks a travel candidate that only touches x=0.6
    # at its final tick — no time alignment for swept volumes.
    travel = agent(per_tick=tick_candidate(sphere(0.0), sphere(0.3), sphere(0.6)).unsqueeze(0))
    swept = agent(swept=sphere(0.6).unsqueeze(0).unsqueeze(0))
    table = build_table([travel, swept], CFG)
    assert table.collides(0, 1, 0, 0)
    assert table.collides(1, 0, 0, 0)

    far = agent(swept=sphere(2.0).unsqueeze(0).unsqueeze(0))
    assert not build_table([travel, far], CFG).collides(0, 1, 0, 0)


def test_padding_never_collides():
    real = sphere(0.0)
    padded = pad_sphere_sets([real.unsqueeze(0), torch.stack([sphere(5.0), sphere(5.1)])])
    assert padded.shape == (2, 2, 4)
    assert padded[0, 1, 3] == PAD_RADIUS
    a = agent(swept=padded[0:1])
    b = agent(swept=pad_sphere_sets([sphere(0.0).unsqueeze(0)]))
    assert build_table([a, b], CFG).collides(0, 1, 0, 0)  # real spheres still hit
    c = agent(swept=pad_sphere_sets([sphere(3.0).unsqueeze(0)]))
    assert not build_table([a, c], CFG).collides(0, 1, 0, 0)  # padding stays inert


def test_mixed_kinds_index_correctly():
    # Agent a: candidate 0 = travel far away, candidate 1 = swept at origin.
    per_tick = tick_candidate(sphere(5.0), sphere(5.0), sphere(5.0)).unsqueeze(0)
    swept = sphere(0.0).unsqueeze(0).unsqueeze(0)
    a = agent(per_tick=per_tick, swept=swept)
    b = agent(per_tick=tick_candidate(sphere(0.0), sphere(0.0), sphere(0.0)).unsqueeze(0))
    table = build_table([a, b], CFG)
    assert not table.collides(0, 1, 0, 0)  # travel candidate is far away
    assert table.collides(0, 1, 1, 0)  # swept candidate sits on b's path
    assert table.any_against(0, 1, 1) and not table.any_against(0, 1, 0)


def test_mirror_is_the_candidatewise_transpose():
    # Asymmetric pair — 0's cand 0 hits 1's cand 1 ONLY: both query
    # directions must agree (blocked[j, i] is the candidate-axis transpose
    # of blocked[i, j]), with no phantom pair in either direction. PIBT
    # queries collides(agent, other, ...) with agent > other, exactly the
    # mirrored half.
    a = agent(per_tick=torch.stack([tick_candidate(sphere(0.0)), tick_candidate(sphere(5.0))]))
    b = agent(per_tick=torch.stack([tick_candidate(sphere(9.0)), tick_candidate(sphere(0.0))]))
    table = build_table([a, b], CFG)
    assert table.collides(0, 1, 0, 1) and table.collides(1, 0, 1, 0)
    assert not table.collides(0, 1, 1, 0) and not table.collides(1, 0, 0, 1)


@pytest.mark.parametrize("device", DEVICES)
def test_interleaved_noncanonical_sources_route_exactly(device):
    # Each kind quadrant has one distinct hit. Source rows are interleaved,
    # reordered, duplicated, and include an unused row and a valid negative row.
    a = AgentRoundSpheres(
        candidate_sources=[
            ("swept", 1),
            ("tick", 2),
            ("swept", 0),
            ("tick", 0),
            ("tick", 2),
        ],
        per_tick=torch.stack(
            [
                tick_candidate(sphere(0.0)),
                tick_candidate(sphere(10.0)),
                tick_candidate(sphere(20.0)),
            ]
        ).to(device),
        swept=torch.stack(
            [
                sphere(30.0).unsqueeze(0),
                sphere(40.0).unsqueeze(0),
            ]
        ).to(device),
    )
    b = AgentRoundSpheres(
        candidate_sources=[
            ("tick", 1),
            ("swept", 2),
            ("tick", 0),
            ("swept", -3),
        ],
        per_tick=torch.stack(
            [
                tick_candidate(sphere(20.0)),
                tick_candidate(sphere(30.0)),
            ]
        ).to(device),
        swept=torch.stack(
            [
                sphere(40.0).unsqueeze(0),
                sphere(99.0).unsqueeze(0),
                sphere(0.0).unsqueeze(0),
            ]
        ).to(device),
    )
    table = build_table([a, b], CFG)
    pair = torch.tensor(
        [
            [False, False, False, True],
            [False, False, True, False],
            [True, False, False, False],
            [False, True, False, False],
            [False, False, True, False],
        ]
    )
    expected = torch.zeros((2, 2, 5, 5), dtype=torch.bool)
    expected[0, 1, :5, :4] = pair
    expected[1, 0, :4, :5] = pair.T

    assert torch.equal(table.blocked, expected)
    assert table.counts == [5, 4] and table.pair_pieces == 4
    assert table.blocked.device.type == "cpu" and table.blocked.is_contiguous()
    assert table._np.dtype == np.bool_ and table._np.flags.c_contiguous
    assert np.shares_memory(table._np, table.blocked.numpy())
    assert table.any_against(0, 1, 2) and table.any_against(1, 0, 0)


def test_collision_table_owns_stable_verdict_buffer_and_pickle_alias():
    table = CollisionTable([2, 1])
    table.pair_pieces = 7
    blocked = table.blocked
    owner_pointer = blocked.data_ptr()
    blocked[0, 1, 1, 0] = True
    assert table._np[0, 1, 1, 0]
    table._np[1, 0, 0, 1] = True
    assert table.blocked[1, 0, 0, 1]

    with pytest.raises(AttributeError):
        table.blocked = torch.zeros_like(blocked)
    blocked.set_(torch.zeros(1, dtype=torch.bool))
    assert blocked.shape == (1,)
    assert table.blocked.data_ptr() == owner_pointer
    assert table.blocked.shape == (2, 2, 2, 2)
    assert table._np[0, 1, 1, 0] and table._np[1, 0, 0, 1]

    restored = pickle.loads(pickle.dumps(table))
    assert np.shares_memory(restored._np, restored.blocked.numpy())
    assert restored.counts == [2, 1] and restored.pair_pieces == 7
    assert restored._np[0, 1, 1, 0] and restored._np[1, 0, 0, 1]
    restored._np[0, 1, 0, 0] = True
    assert restored.blocked[0, 1, 0, 0]

    legacy_state = table.__getstate__()
    legacy_state["blocked"] = legacy_state.pop("_blocked")
    legacy_state["_np"] = np.zeros((1,), dtype=bool)
    legacy = CollisionTable.__new__(CollisionTable)
    legacy.__setstate__(legacy_state)
    assert np.shares_memory(legacy._np, legacy.blocked.numpy())
    assert legacy.counts == [2, 1] and legacy.pair_pieces == 7
    assert legacy._np.shape == (2, 2, 2, 2)
    assert legacy._np[0, 1, 1, 0] and legacy._np[1, 0, 0, 1]


@pytest.mark.parametrize("device", DEVICES)
def test_empty_candidate_rows_keep_table_false(device):
    empty = AgentRoundSpheres(
        candidate_sources=[],
        per_tick=torch.empty((0, 1, 1, 4), device=device),
        swept=None,
    )
    live = agent(per_tick=tick_candidate(sphere(0.0)).unsqueeze(0).to(device))
    table = build_table([empty, live], CFG)
    assert table.blocked.shape == (2, 2, 1, 1)
    assert not bool(table.blocked.any()) and table.pair_pieces == 1

    no_rounds = build_table([], CFG)
    assert no_rounds.blocked.shape == (0, 0, 0, 0)
    assert no_rounds.pair_pieces == 0


def test_reduce_swept_is_sound():
    spheres = torch.rand(500, 4) * torch.tensor([1.0, 1.0, 1.0, 0.05])
    spheres[:, 3] += 0.01
    reduced = reduce_swept(spheres, voxel=0.15, max_spheres=64)
    assert reduced.shape[0] <= 64
    # Every input sphere must be contained in some output sphere.
    gap = (spheres[:, None, :3] - reduced[None, :, :3]).norm(dim=-1) + spheres[:, None, 3]
    assert bool((gap <= reduced[None, :, 3] + 1e-5).any(dim=1).all())


def _slot_pool(num_edges, ticks, num_nodes, seed, width=6):
    """Production-shaped pools (edges [E, T, S, 4], nodes [V, Sn, 4]):
    variable-width local blobs (PAD-filled) spread over a box so cross-pool
    verdicts mix hits with misses; edges drift per tick. Blob 0 carries a
    shared anchor sphere (a sure cross-pool hit) and the last node blob sits
    far away (sure misses), so the mix guards below never go vacuous."""
    gen = torch.Generator().manual_seed(seed)

    def blobs(count):
        sets = []
        for _ in range(count):
            s = int(torch.randint(2, width + 1, (1,), generator=gen))
            one = torch.rand(s, 4, generator=gen)
            one[:, :3] = torch.rand(1, 3, generator=gen) * 1.2 + (one[:, :3] - 0.5) * 0.3
            one[:, 3] = one[:, 3] * 0.05 + 0.01
            sets.append(one)
        sets[0][0] = torch.tensor([0.1, 0.1, 0.1, 0.05])  # the shared anchor
        return sets

    node_sets = blobs(num_nodes)
    node_sets[-1][:, :3] += 50.0  # far outlier
    nodes = pad_sphere_sets(node_sets)
    if num_edges == 0:
        return torch.zeros(0, ticks, width, 4), nodes
    edges = pad_sphere_sets(blobs(num_edges)).unsqueeze(1).repeat(1, ticks, 1, 1)
    edges[..., :3] += torch.rand(num_edges, ticks, 1, 3, generator=gen) * 0.2
    return edges, nodes


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("margin", [-0.005, 0.02])
def test_dense_edge_node_operand_reversal_is_exact(device, margin, monkeypatch):
    """The dense table reverses this asymmetric quadrant so its long edge
    rows occupy the vectorized kernel axis; transpose restores slot order."""
    gen = torch.Generator().manual_seed(50)
    edges_i = torch.rand(7, 3, 5, 4, generator=gen)
    nodes_i = torch.rand(4, 6, 4, generator=gen)
    edges_j = torch.rand(8, 3, 7, 4, generator=gen)
    nodes_j = torch.rand(11, 3, 4, generator=gen)
    pools = [edges_i, nodes_i, edges_j, nodes_j]
    for pool in pools:
        pool[..., 3] = pool[..., 3] * 0.05 + 0.01
    edges_i[0, :, -1, 3] = PAD_RADIUS
    nodes_j[0, -1, 3] = PAD_RADIUS
    pools = [pool.to(device) for pool in pools]
    flat_i = pools[0].reshape(7, 1, 15, 4)
    timeless_j = pools[3].unsqueeze(1)
    expected = overlap_any(flat_i, timeless_j, margin)
    calls = []

    def traced_overlap(a, b, call_margin, **direction):
        calls.append((tuple(a.shape), tuple(b.shape)))
        return overlap_any(a, b, call_margin, **direction)

    monkeypatch.setattr(table_module, "overlap_any", traced_overlap)
    dense = _slot_verdicts_dense(*pools, margin)
    assert calls[1] == (tuple(timeless_j.shape), tuple(flat_i.shape))
    assert torch.equal(dense[:7, 8:], expected)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("margin", [-0.005, 0.02])
@pytest.mark.parametrize(
    "ei, vi, ej, vj, ticks",
    [(14, 9, 11, 6, 3),  # unequal E, V; shared T > 1
     (5, 4, 7, 3, 1),    # T == 1
     (0, 5, 9, 4, 3),    # zero-edge left (a parked robot's pool)
     (9, 4, 0, 5, 3),    # zero-edge right
     (0, 4, 0, 5, 3)],   # zero-edge both: node-node domain only
)
def test_gated_slot_verdicts_match_dense(ei, vi, ej, vj, ticks, device, margin):
    edges_i, nodes_i = _slot_pool(ei, ticks, vi, seed=51)
    edges_j, nodes_j = _slot_pool(ej, ticks, vj, seed=52)
    pools = [t.to(device) for t in (edges_i, nodes_i, edges_j, nodes_j)]
    dense = _slot_verdicts_dense(*pools, margin)
    assert bool(dense.any()) and not bool(dense.all()), "vacuous mix: rescale the pools"
    assert torch.equal(_slot_verdicts_gated(*pools, margin), dense)


@pytest.mark.parametrize("device", DEVICES)
def test_gated_keeps_tick_alignment(device):
    # Edge i tick 0 sits on edge j tick 1 ONLY: the whole-edge gate row
    # overlaps (it bounds the flattened union), but the exact tick-aligned
    # kernel must reject — while the same edge against a timeless NODE at
    # x=9 is an any-tick hit.
    edges_i = torch.tensor([[[[0.0, 0.0, 0.0, 0.1]], [[9.0, 0.0, 0.0, 0.1]]]])
    edges_j = torch.tensor([[[[5.0, 0.0, 0.0, 0.1]], [[0.0, 0.0, 0.0, 0.1]]]])
    nodes_i = torch.tensor([[[20.0, 0.0, 0.0, 0.1]]])
    nodes_j = torch.tensor([[[9.0, 0.0, 0.0, 0.1]]])
    pools = [t.to(device) for t in (edges_i, nodes_i, edges_j, nodes_j)]
    dense = _slot_verdicts_dense(*pools, 0.0)
    gated = _slot_verdicts_gated(*pools, 0.0)
    assert torch.equal(gated, dense)
    assert not bool(gated[0, 0])  # crossed-tick coincidence is not a hit
    assert bool(gated[0, 1])  # edge i vs node j at x=9: any-tick hit


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("margin", [-0.005, 0.02])
def test_slot_gate_never_drops_a_dense_hit(device, margin):
    """The combined-row gate is a conservative SUPERSET of the dense
    verdicts (whole-edge bounds contain every tick), and the far outlier
    rows prove it actually filters."""
    edges_i, nodes_i = _slot_pool(12, 3, 7, seed=61)
    edges_j, nodes_j = _slot_pool(9, 3, 5, seed=62)
    pools = [t.to(device) for t in (edges_i, nodes_i, edges_j, nodes_j)]
    gate_i = _slot_gate_rows((pools[0],), pools[1])
    gate_j = _slot_gate_rows((pools[2],), pools[3])
    keys = gate_pairs(gate_i[0], gate_j[0], gate_i[1], gate_j[1], margin)
    dense = _slot_verdicts_dense(*pools, margin)
    true_keys = dense.reshape(-1).nonzero().squeeze(-1)
    assert torch.isin(true_keys, keys).all(), "gate dropped a dense hit"
    assert 0 < keys.numel() < dense.numel()


@pytest.mark.parametrize("device", DEVICES)
def test_gated_pad_rows_stay_inert(device):
    """An all-PAD node row (plus the PAD fillers inside variable-width rows)
    yields all-False verdicts on both paths — its gate bound collapses to an
    inert PAD sphere."""
    edges_i, nodes_i = _slot_pool(6, 2, 4, seed=71)
    nodes_i = torch.cat([nodes_i, pad_rows(1, nodes_i.shape[1], nodes_i.device)])
    edges_j, nodes_j = _slot_pool(5, 2, 3, seed=72)
    pools = [t.to(device) for t in (edges_i, nodes_i, edges_j, nodes_j)]
    dense = _slot_verdicts_dense(*pools, 0.02)
    assert not bool(dense[-1].any())  # the all-PAD row hits nothing
    assert torch.equal(_slot_verdicts_gated(*pools, 0.02), dense)


@pytest.mark.parametrize("device", DEVICES)
def test_gated_empty_sphere_width_matches_dense(device):
    pools = [
        torch.zeros(2, 3, 0, 4, device=device),
        torch.zeros(1, 0, 4, device=device),
        torch.zeros(4, 3, 0, 4, device=device),
        torch.zeros(2, 0, 4, device=device),
    ]
    dense = _slot_verdicts_dense(*pools, 0.02)
    assert not bool(dense.any())
    assert torch.equal(_slot_verdicts_gated(*pools, 0.02), dense)


def _specs(*pools):
    """Minimal agent specs for PrebuiltTables (it reads only .spheres)."""
    return [
        SimpleNamespace(
            spheres=SphereSource(
                node_spheres=nodes,
                edge_spheres=edges,
                node_tool=torch.zeros(nodes.shape[0], 7),
                edge_tool=torch.zeros(*edges.shape[:2], 7),
            )
        )
        for edges, nodes in pools
    ]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cutoff", [0, 10**9])
@pytest.mark.parametrize("reverse", [False, True])
def test_prebuilt_segmented_pools_preserve_verdicts_and_gates(monkeypatch, device, cutoff, reverse):
    monkeypatch.setattr(table_module, "_GATE_DENSE_CUTOFF", cutoff)
    pools = [tuple(t.to(device) for t in _slot_pool(8, 2, 5, seed=seed)) for seed in (78, 79)]
    dense, segmented = [], []
    for edges, nodes in pools:
        tools = torch.zeros(*edges.shape[:2], 7, device=device)
        node_tools = torch.zeros(len(nodes), 7, device=device)
        source = SphereSource(nodes, edges, node_tools, tools)
        shared = SphereSource(nodes, None, node_tools, None, edge_blocks=(
            EdgeGeometryBlock(edges[:2], tools[:2]), EdgeGeometryBlock(edges[2:2], tools[2:2]),
            EdgeGeometryBlock(edges[2:].flip(1) if reverse else edges[2:], tools[2:], reverse),
        ))
        dense.append(SimpleNamespace(spheres=source))
        segmented.append(SimpleNamespace(spheres=shared))
        for item in (source, shared):
            item.held_node[3] = nodes[:, :1]
            item.held_edge[3] = edges[:, :, :1]
    expected = PrebuiltTables(dense, CFG)
    actual = PrebuiltTables(segmented, CFG)
    for held in (None, 3):
        assert np.array_equal(actual._slot_table(0, 1, held, None), expected._slot_table(0, 1, held, None))
        swept = SimpleNamespace(plan_id=1, swept=pools[0][1][:2])
        assert np.array_equal(actual._swept_vs_slots(swept, 1, held), expected._swept_vs_slots(swept, 1, held))
    # Clusters partition physical storage; reversing ticks can change gate
    # survivors but never the exact collision verdicts.
    for name in ("gate_domain", "gate_hits", "dense_fallbacks"):
        assert getattr(actual, name) == getattr(expected, name)
    assert actual.gate_hits <= actual.gate_survivors <= actual.gate_domain
    assert actual._pool(0, None)[0][0].spheres.data_ptr() == pools[0][0].data_ptr()


def test_prebuilt_slot_store_shares_only_static_read_only_values(monkeypatch):
    monkeypatch.setattr(table_module, "_GATE_DENSE_CUTOFF", 0)
    edges_a, nodes_a = _slot_pool(8, 2, 5, seed=78)
    edges_b, nodes_b = _slot_pool(6, 2, 4, seed=79)
    specs = _specs((edges_a, nodes_a), (edges_b, nodes_b))
    prepared = _PrebuiltSlotStore.prepare(specs, CFG)
    first = PrebuiltTables(specs, CFG, prepared)
    verdicts = first._slot_table(0, 1, None, None)
    second = PrebuiltTables(specs, CFG, prepared)

    assert second._slot_table(0, 1, None, None) is verdicts
    assert not verdicts.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        verdicts[0, 0] = ~verdicts[0, 0]
    assert first._swept_rows is not second._swept_rows
    assert first._pairs is not second._pairs
    assert second.gate_domain == second.gate_survivors == second.gate_hits == 0

    wrappers = [SimpleNamespace(spheres=spec.spheres) for spec in specs]
    assert PrebuiltTables(wrappers, CFG, prepared)._slots is prepared
    replacement = _specs((edges_a, nodes_a), (edges_b, nodes_b))
    with pytest.raises(ValueError, match="does not own"):
        PrebuiltTables(replacement, CFG, prepared)
    with pytest.raises(ValueError, match="does not own"):
        PrebuiltTables(specs, TableConfig(margin=CFG.margin + 0.01), prepared)


def test_prebuilt_slot_table_matches_dense_and_counts(monkeypatch):
    """The production slot-table miss: gated verdicts == the dense
    reference; telemetry accumulates per miss only (a cache hit leaves it
    untouched); a held key is a distinct miss over the held pools."""
    monkeypatch.setattr(table_module, "_GATE_DENSE_CUTOFF", 0)
    edges_a, nodes_a = _slot_pool(8, 2, 5, seed=81)
    edges_b, nodes_b = _slot_pool(6, 2, 4, seed=82)
    tables = PrebuiltTables(_specs((edges_a, nodes_a), (edges_b, nodes_b)), CFG)
    got = tables._slot_table(0, 1, None, None)
    want = _slot_verdicts_dense(
        *_dense_pool(tables, 0, None), *_dense_pool(tables, 1, None), CFG.margin
    )
    assert (got == want.numpy()).all()
    domain = (8 + 5) * (6 + 4)
    assert tables.gate_domain == domain
    assert 0 < tables.gate_survivors < domain  # anchors survive, outliers filter
    assert tables.dense_fallbacks == 0
    assert tables.gate_hits == int(got.sum()) and tables.gate_hits > 0

    counters = (tables.gate_domain, tables.gate_survivors,
                tables.gate_hits, tables.dense_fallbacks)
    assert tables._slot_table(0, 1, None, None) is got  # cache hit
    assert counters == (tables.gate_domain, tables.gate_survivors,
                        tables.gate_hits, tables.dense_fallbacks)

    source = tables._slots.sources[0]
    source.held_node[3] = torch.tensor([0.5, 0.5, 0.5, 0.08]).repeat(5, 1, 1)
    source.held_edge[3] = torch.tensor([0.5, 0.5, 0.5, 0.08]).repeat(8, 2, 1, 1)
    held = tables._slot_table(0, 1, 3, None)
    held_want = _slot_verdicts_dense(
        *_dense_pool(tables, 0, 3), *_dense_pool(tables, 1, None), CFG.margin
    )
    assert (held == held_want.numpy()).all()
    assert tables.gate_domain == 2 * domain  # a second miss, same row counts


def test_prebuilt_dense_fallback_when_gate_filters_nothing(monkeypatch):
    """One mutually-overlapping blob: every gate pair survives, so the
    counted survivor policy recomputes dense."""
    monkeypatch.setattr(table_module, "_GATE_DENSE_CUTOFF", 0)
    gen = torch.Generator().manual_seed(91)
    edges = torch.rand(3, 2, 4, 4, generator=gen) * 0.05
    nodes = torch.rand(2, 3, 4, generator=gen) * 0.05
    edges[..., 3] += 0.3
    nodes[..., 3] += 0.3
    tables = PrebuiltTables(_specs((edges, nodes), (edges.clone(), nodes.clone())), CFG)
    got = tables._slot_table(0, 1, None, None)
    assert got.all()
    assert tables.dense_fallbacks == 1
    assert tables.gate_survivors == tables.gate_domain == got.size
    assert tables.gate_hits == got.size


def test_prebuilt_small_domain_skips_gate():
    edges_a, nodes_a = _slot_pool(3, 2, 2, seed=101)
    edges_b, nodes_b = _slot_pool(2, 2, 2, seed=102)
    tables = PrebuiltTables(_specs((edges_a, nodes_a), (edges_b, nodes_b)), CFG)
    got = tables._slot_table(0, 1, None, None)
    want = _slot_verdicts_dense(*_dense_pool(tables, 0, None), *_dense_pool(tables, 1, None), CFG.margin)
    assert (got == want.numpy()).all()
    assert tables.gate_domain == tables.gate_survivors == tables.gate_hits == 0


def _dense_pool(tables, agent, held):
    blocks, nodes = tables._pool(agent, held)
    return torch.cat([b.spheres.flip(1) if b.reverse else b.spheres for b in blocks]), nodes


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("cutoff", [0, 10**9])
def test_prebuilt_padded_bidirectional_blocks_keep_backing_storage(monkeypatch, device, cutoff):
    monkeypatch.setattr(table_module, "_GATE_DENSE_CUTOFF", cutoff)
    generator = torch.Generator().manual_seed(105)
    specs = []
    for _ in range(2):
        inclusive = torch.rand(3, 5, 3, 4, generator=generator).to(device)
        inclusive[..., 3] *= 0.05
        tools = torch.zeros(3, 5, 7, device=device)
        source = SphereSource(inclusive[:, 0], None, tools[:, 0], None, edge_blocks=(
            EdgeGeometryBlock(inclusive[:, 1:], tools[:, 1:]),
            EdgeGeometryBlock(inclusive[:, :-1], tools[:, :-1], reverse=True),
        ))
        specs.append(SimpleNamespace(spheres=source))
    tables = PrebuiltTables(specs, CFG)
    for agent, spec in enumerate(specs):
        blocks, nodes = tables._pool(agent, None)
        assert blocks is spec.spheres.edge_blocks
        assert nodes is spec.spheres.node_spheres
        for block in blocks:
            assert block.spheres.flatten(1, 2).untyped_storage().data_ptr() == block.spheres.untyped_storage().data_ptr()
    dense = _slot_verdicts_dense(*_dense_pool(tables, 0, None), *_dense_pool(tables, 1, None), CFG.margin)
    assert np.array_equal(tables._slot_table(0, 1, None, None), dense.cpu().numpy())
