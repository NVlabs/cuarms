# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Roadmap constructor contracts."""
import math

import numpy as np
import pytest
import torch

import cuarms.roadmap as roadmap_module
from cuarms.config import RoadmapConfig
from cuarms.roadmap import (
    EdgeSamples,
    Roadmap,
    augment_roadmap,
    build_roadmap,
    build_roadmap_base,
    connect_node,
    edge_tick_samples_inclusive,
    link_nodes,
    mirrored_edges,
    _segments_valid,
    _segments_valid_many,
    repair_forced_nodes,
)


def _python_dijkstra(roadmap, sources, edge_costs):
    import heapq
    import math

    costs = edge_costs.tolist()
    targets = roadmap.edge_to.tolist()
    dist = [math.inf] * roadmap.num_nodes
    heap = [(0.0, source) for source in sources]
    for source in sources:
        dist[source] = 0.0
    heapq.heapify(heap)
    while heap:
        cost, node = heapq.heappop(heap)
        if cost > dist[node]:
            continue
        for edge in roadmap.out_edges[node]:
            candidate = cost + costs[edge]
            target = targets[edge]
            if candidate < dist[target]:
                dist[target] = candidate
                heapq.heappush(heap, (candidate, target))
    return torch.tensor(dist, dtype=torch.float32)


@pytest.mark.parametrize("forced_count", [1, 5, 12])
def test_roadmap_base_edges_survive_forced_node_augmentation(forced_count):
    generator = torch.Generator().manual_seed(17)
    forced = torch.rand((forced_count, 3), generator=generator)
    samples = torch.rand((80, 3), generator=generator)
    config = RoadmapConfig(
        num_nodes=48,
        knn=9,
        max_edge_distance=0.75,
        tick_step=0.15,
    )

    def valid(q):
        return ~(
            (q[:, 0] > 0.42)
            & (q[:, 0] < 0.58)
            & (q[:, 1] > 0.42)
            & (q[:, 1] < 0.58)
        )

    base = build_roadmap_base(samples, valid, config)
    augmented = augment_roadmap(base, forced, valid, config)

    assert torch.equal(augmented.nodes, torch.cat((forced, base.nodes)))
    base_edges = (
        (augmented.edge_from >= forced_count)
        & (augmented.edge_to >= forced_count)
    )
    base_codes = (
        (augmented.edge_from[base_edges] - forced_count) * base.nodes.shape[0]
        + augmented.edge_to[base_edges] - forced_count
    )
    expected = base.edge_from * base.num_nodes + base.edge_to
    assert torch.equal(torch.sort(base_codes).values, torch.sort(expected).values)
    forward, reverse = augmented.sample_blocks.blocks[0], augmented.sample_blocks.blocks[2]
    assert forward[0].untyped_storage().data_ptr() == base.sample_blocks.blocks[0][0].untyped_storage().data_ptr()
    assert reverse[0].untyped_storage().data_ptr() == base.sample_blocks.blocks[0][0].untyped_storage().data_ptr()
    expected_ticks = edge_tick_samples_inclusive(
        augmented.nodes[augmented.edge_from[:augmented.num_edges // 2]],
        augmented.nodes[augmented.edge_to[:augmented.num_edges // 2]],
        config.ticks_per_edge,
    )
    expected_ticks = torch.cat((expected_ticks[:, 1:], expected_ticks[:, :-1].flip(1)))
    assert torch.equal(augmented.edge_ticks, expected_ticks)

    forced_edges = augmented.edge_from < forced_count
    assert bool((augmented.edge_to[forced_edges] >= forced_count).all())
    for node in range(forced_count):
        assert int((augmented.edge_from == node).sum()) <= config.knn


@pytest.mark.parametrize("forced_count,far", [(1, 0), (5, 1), (12, 2), (0, 2)])
def test_augmented_index_matches_a_full_reindex(forced_count, far):
    generator = torch.Generator().manual_seed(forced_count)
    config = RoadmapConfig(num_nodes=48, knn=9, max_edge_distance=0.5, tick_step=0.15)
    valid = lambda q: ~((q[:, 0] > 0.42) & (q[:, 0] < 0.58))  # noqa: E731
    base = build_roadmap_base(torch.rand((80, 3), generator=generator), valid, config)
    forced = torch.cat((torch.rand((forced_count, 3), generator=generator),
                        torch.full((far, 3), 9.0)))  # far nodes attach to nothing
    augmented = augment_roadmap(base, forced, valid, config)
    expected = augmented._index()
    assert torch.equal(augmented.reverse_edge, expected.reverse_edge)
    assert np.array_equal(augmented._csr_edge_ids, expected.csr_edge_ids)
    assert np.array_equal(augmented._csr_indptr, expected.csr_indptr)
    assert augmented._csr_indptr.dtype == expected.csr_indptr.dtype == np.int64
    reindexed = Roadmap(augmented.nodes, augmented.edge_from, augmented.edge_to, augmented.sample_blocks)
    assert augmented.components() == reindexed.components()


def test_augmented_components_merge_through_forced_nodes():
    config = RoadmapConfig(num_nodes=20, knn=4, max_edge_distance=0.5, tick_step=0.1)
    valid = lambda q: torch.ones(len(q), dtype=torch.bool)  # noqa: E731
    base = build_roadmap_base(torch.cat((torch.linspace(0, 1, 10), torch.linspace(1.6, 2.6, 10)))[:, None],
                              valid, config)
    assert len(set(base.components())) == 2
    augmented = augment_roadmap(base, torch.tensor([[5.0], [2.0], [1.3]]), valid, config)
    reindexed = Roadmap(augmented.nodes, augmented.edge_from, augmented.edge_to, augmented.sample_blocks)
    assert augmented.components() == reindexed.components() == [0, 1, 1] + [1] * 20


def test_one_way_edge_rejected():
    # dijkstra cost-to-go and components() assume symmetry; a directed
    # edge would silently corrupt h / agent_done instead of failing here.
    nodes = torch.tensor([[0.0, 0.0], [0.3, 0.0]])
    edge_ticks = torch.tensor([[[0.15, 0.0], [0.3, 0.0]]])
    with pytest.raises(AssertionError, match="symmetric"):
        Roadmap(nodes, torch.tensor([0]), torch.tensor([1]), edge_ticks)


def test_attachment_timing_separates_sample_registration_from_new_edge_checks():
    from cuarms.profiling import phase, phase_report, phase_snapshot

    config = RoadmapConfig(num_nodes=8, knn=3, max_edge_distance=1.0, tick_step=0.1)
    valid = lambda q: torch.ones(len(q), dtype=torch.bool)
    base = build_roadmap_base(torch.linspace(0, 1, 8)[:, None], valid, config)
    phase_report()
    try:
        with phase("roadmap/augment"):
            graph = augment_roadmap(base, torch.tensor([[0.1]]), valid, config)
        snapshot = phase_snapshot()
        phases = snapshot["phases"]
        children = [edge for edge in snapshot["edges"] if edge["parent"] == "roadmap/augment"]
        assert {edge["name"] for edge in children} >= {
            "roadmap/augment/assemble", "roadmap/augment/concatenate",
            "roadmap/attach/knn", "roadmap/attach/validity",
        }
        assert sum(edge["seconds"] for edge in children) <= phases["roadmap/augment"]["seconds"]
        assert phases["roadmap/attach/validity"]["calls"] == 1
        assert graph.num_edges > base.num_edges
    finally:
        phase_report()


@pytest.mark.parametrize("ticks", [1, 3, 80])
def test_sample_blocks_match_dense_indexing_and_share_storage(ticks):
    generator = torch.Generator().manual_seed(123)
    inclusive = tuple(torch.rand(n, ticks + 1, 7, generator=generator) for n in (0, 7, 0, 3))
    pairs = sum(len(q) for q in inclusive)
    _, _, samples = mirrored_edges(torch.arange(pairs), torch.arange(pairs) + pairs, inclusive)
    dense_inclusive = torch.cat(inclusive)
    dense = torch.cat((dense_inclusive[:, 1:], dense_inclusive[:, :-1].flip(1)))
    for i, (view, reverse) in enumerate(samples.blocks):
        original = inclusive[i % len(inclusive)]
        assert view.untyped_storage().data_ptr() == original.untyped_storage().data_ptr()
        assert reverse == (i >= len(inclusive))
    indices = torch.tensor([19, 0, 7, -20, -1, 6, 10, 9, 7])
    for index in [slice(None), slice(3, 19, 2), slice(5, 5), slice(5, 3), indices, indices[:0]]:
        assert torch.equal(samples.gather(index), dense[index])
    for index in range(-len(dense), len(dense)):
        assert torch.equal(samples.gather(index), dense[index])
    extra = EdgeSamples(((torch.rand(4, ticks, 7, generator=generator), False),))
    extended = samples.concatenate(extra)
    assert all(a is b for (a, _), (b, _) in zip(samples.blocks, extended.blocks))
    assert torch.equal(extended.gather(slice(None)), torch.cat((dense, extra.blocks[0][0])))
    assert torch.equal(samples.gather(slice(None)), dense)


def test_sample_blocks_empty_and_invalid_indices():
    empty = EdgeSamples(((torch.empty(0, 3, 2), True),))
    assert empty.gather(slice(None)).shape == (0, 3, 2)
    with pytest.raises(IndexError):
        empty.gather(0)
    samples = EdgeSamples(((torch.zeros(2, 3, 2), False),))
    for index in [2, -3, torch.tensor([0, 2]), torch.tensor([-3])]:
        with pytest.raises(IndexError):
            samples.gather(index)
    with pytest.raises(TypeError):
        samples.gather(torch.tensor([0.0]))
    with pytest.raises(ValueError):
        samples.gather(torch.tensor([[0]]))
    with pytest.raises(AssertionError):
        samples.concatenate(EdgeSamples(((torch.zeros(1, 4, 2), False),)))


def test_python_outgoing_rows_are_lazy_and_match_directed_edge_order():
    nodes = torch.arange(4, dtype=torch.float32)[:, None]
    sources = torch.tensor([2, 0, 1, 0, 3, 1])
    targets = torch.tensor([0, 2, 0, 1, 1, 3])
    graph = Roadmap(nodes, sources, targets, nodes[targets, None])
    assert "out_edges" not in vars(graph)
    assert graph.components() == [0, 0, 0, 0]
    graph.dijkstra([0], torch.ones(6))
    assert "out_edges" not in vars(graph)
    expected = [[e for e, source in enumerate(sources.tolist()) if source == n] for n in range(4)]
    assert graph.out_edges == expected
    assert graph.out_edges is graph.out_edges
    assert graph.reachable([0], torch.ones(6, dtype=torch.bool)) == [True] * 4


def test_compiled_dijkstra_matches_python_with_nonfinite_edges():
    nodes = torch.arange(6, dtype=torch.float32).unsqueeze(1)
    pair_from = torch.tensor([0, 1, 1, 2, 3, 4, 0])
    pair_to = torch.tensor([1, 2, 3, 4, 4, 5, 5])
    edge_from = torch.cat([pair_from, pair_to])
    edge_to = torch.cat([pair_to, pair_from])
    edge_ticks = nodes[edge_to].unsqueeze(1)
    roadmap = Roadmap(nodes, edge_from, edge_to, edge_ticks)
    generator = torch.Generator().manual_seed(9)
    for trial in range(24):
        weights = torch.rand(roadmap.num_edges, generator=generator)
        if trial % 3 == 0:
            weights[::4] = 0.0
        if trial % 4 == 0:
            weights[1::5] = math.inf
        sources = [0, 3] if trial % 2 else [5]
        assert torch.equal(
            roadmap.dijkstra(sources, weights),
            _python_dijkstra(roadmap, sources, weights),
        )
    assert torch.equal(
        roadmap.dijkstra([], torch.ones(roadmap.num_edges)),
        torch.full((roadmap.num_nodes,), math.inf),
    )


def test_duplicate_directed_pair_rejected():
    nodes = torch.tensor([[0.0], [1.0]])
    edge_from = torch.tensor([0, 0, 1, 1])
    edge_to = torch.tensor([1, 1, 0, 0])
    with pytest.raises(AssertionError, match="duplicate"):
        Roadmap(nodes, edge_from, edge_to, nodes[edge_to].unsqueeze(1))


def test_compiled_components_preserve_minimum_node_labels():
    nodes = torch.arange(5, dtype=torch.float32).unsqueeze(1)
    edge_from = torch.tensor([0, 1, 3, 4])
    edge_to = torch.tensor([1, 0, 4, 3])
    roadmap = Roadmap(nodes, edge_from, edge_to, nodes[edge_to].unsqueeze(1))
    assert roadmap.components() == [0, 0, 2, 3, 3]
    assert roadmap.components() is roadmap.components()


def test_batched_segment_checks_retain_each_original_grid():
    segments = [
        (
            torch.tensor([[0.0, 0.0], [0.0, 0.2]]),
            torch.tensor([[0.6, 0.0], [0.0, 0.7]]),
        ),
        (
            torch.tensor([[0.1, 0.1]]),
            torch.tensor([[1.2, 0.1]]),
        ),
    ]

    def verdict(q):
        return (q[:, 0] < 0.9) & (q[:, 1] < 0.6)

    serial_inputs = []

    def serial_valid(q):
        serial_inputs.append(q.clone())
        return verdict(q)

    expected = [
        _segments_valid(q_from, q_to, serial_valid, ticks=5)
        for q_from, q_to in segments
    ]
    batched_inputs = []

    def batched_valid(q):
        batched_inputs.append(q.clone())
        return verdict(q).unsqueeze(0)  # reshape-compatible callback output

    actual = _segments_valid_many(segments, batched_valid, ticks=5)
    assert len(batched_inputs) == 1
    assert torch.equal(batched_inputs[0], torch.cat(serial_inputs))
    assert all(
        torch.equal(got, want) for got, want in zip(actual, expected, strict=True)
    )


def test_forced_repair_batches_starts_and_direct_segments():
    nodes = torch.tensor([[0.0, 0.0], [0.5, 0.0], [1.0, 1.0]])
    graph = Roadmap(
        nodes,
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.long),
        torch.empty((0, 2, 2)),
    )
    calls = []

    def valid(q):
        calls.append(q.clone())
        return ~((q[:, 0] == 1.0) & (q[:, 1] == 1.0))

    repaired = repair_forced_nodes(
        graph,
        forced_count=3,
        configs_valid=valid,
        config=RoadmapConfig(
            max_edge_distance=0.4,
            tick_step=0.25,
            repair_attempt_neighbors=1,
            repair_max_iterations=0,
        ),
        joint_low=torch.zeros(2),
        joint_high=torch.ones(2),
    )

    assert [tuple(q.shape) for q in calls] == [(2, 2), (3, 2)]
    assert torch.equal(
        repaired.nodes,
        torch.tensor([[0.0, 0.0], [0.5, 0.0], [1.0, 1.0], [0.25, 0.0]]),
    )
    assert repaired.edge_from.tolist() == [1, 3, 3, 0]
    assert repaired.edge_to.tolist() == [3, 0, 1, 3]


def test_forced_repair_keeps_nearest_valid_direct_target(monkeypatch):
    nodes = torch.tensor([
        [0.0, 0.0],
        [2.0, 2.0],  # invalid forced anchor
        [1.0, 0.0],  # repaired forced anchor
        [0.6, 0.0],  # nearest, but its segment is blocked
        [1.0, 0.6],  # second-nearest and valid
        [-1.0, 0.0],
    ])
    pair_from = torch.tensor([0, 0, 0])
    pair_to = torch.tensor([3, 4, 5])
    inclusive = edge_tick_samples_inclusive(nodes[pair_from], nodes[pair_to], ticks=80)
    edge_from, edge_to, edge_ticks = mirrored_edges(pair_from, pair_to, inclusive)
    graph = Roadmap(nodes, edge_from, edge_to, edge_ticks)

    def valid(q):
        invalid_anchor = (q == torch.tensor([2.0, 2.0])).all(dim=1)
        blocked_nearest = (
            (q[:, 1].abs() < 1e-6) & (q[:, 0] > 0.794) & (q[:, 0] < 0.796)
        )
        return ~(invalid_anchor | blocked_nearest)

    def unexpected_rrt(*args, **kwargs):
        raise AssertionError("the second direct target should connect")

    monkeypatch.setattr(roadmap_module, "_rrt_connect", unexpected_rrt)
    repaired = repair_forced_nodes(
        graph,
        forced_count=3,
        configs_valid=valid,
        config=RoadmapConfig(
            max_edge_distance=4.0,
            tick_step=0.05,
            repair_attempt_neighbors=3,
            repair_max_iterations=0,
        ),
        joint_low=torch.zeros(2),
        joint_high=torch.ones(2),
    )
    assert torch.equal(repaired.nodes, nodes)
    assert repaired.edge_from[-2:].tolist() == [2, 4]
    assert repaired.edge_to[-2:].tolist() == [4, 2]
def test_forced_repair_keeps_rrt_order_rng_and_splices(monkeypatch):
    nodes = torch.tensor([[0.0], [0.6], [0.9]])
    graph = Roadmap(
        nodes,
        torch.empty(0, dtype=torch.long),
        torch.empty(0, dtype=torch.long),
        torch.empty((0, 5, 1)),
    )

    def valid(q):
        return (q.unsqueeze(1) == nodes.unsqueeze(0)).all(dim=2).any(dim=1)

    seen = []
    draws = []

    def path(q_start, targets, configs_valid, config, low, high, generator):
        seen.append((q_start.clone(), targets.clone()))
        draws.append(torch.rand((), generator=generator))
        return [q_start / 2], 0

    monkeypatch.setattr(roadmap_module, "_rrt_connect", path)
    config = RoadmapConfig(
        max_edge_distance=1.0,
        tick_step=0.2,
        repair_attempt_neighbors=1,
    )
    repaired = repair_forced_nodes(
        graph,
        forced_count=3,
        configs_valid=valid,
        config=config,
        joint_low=torch.zeros(1),
        joint_high=torch.ones(1),
    )
    assert torch.equal(torch.stack([start for start, _ in seen]), nodes[1:])
    assert all(torch.equal(targets, nodes[:1]) for _, targets in seen)
    expected_generator = torch.Generator().manual_seed(0)
    assert torch.equal(torch.stack(draws), torch.rand(2, generator=expected_generator))

    expected_nodes = torch.tensor([[0.0], [0.6], [0.9], [0.3], [0.45]])
    expected_pair_from = torch.tensor([1, 3, 2, 4])
    expected_pair_to = torch.tensor([3, 0, 4, 0])
    inclusive = edge_tick_samples_inclusive(
        expected_nodes[expected_pair_from], expected_nodes[expected_pair_to],
        config.ticks_per_edge,
    )
    expected_from, expected_to, expected_ticks = mirrored_edges(
        expected_pair_from, expected_pair_to, inclusive
    )
    assert torch.equal(repaired.nodes, expected_nodes)
    assert torch.equal(repaired.edge_from, expected_from)
    assert torch.equal(repaired.edge_to, expected_to)
    assert torch.equal(repaired.edge_ticks, expected_ticks.gather(slice(None)))


def _wall_gap(q: torch.Tensor) -> torch.Tensor:
    """A wall at x in (0.45, 0.55) with a gap above y = 0.8."""
    return ~((q[:, 0] > 0.45) & (q[:, 0] < 0.55) & (q[:, 1] < 0.8))


def test_connect_node_goes_through_the_gap_and_keeps_every_tick_valid():
    graph = Roadmap(torch.tensor([[0.1, 0.5], [0.9, 0.5]]), torch.empty(0, dtype=torch.long),
                    torch.empty(0, dtype=torch.long), torch.empty((0, 10, 2)))
    config = RoadmapConfig(max_edge_distance=0.2, tick_step=0.02, repair_step=0.15,
                           repair_max_iterations=400, repair_batch=32)
    grown = connect_node(graph, 0, [1], _wall_gap, config, torch.zeros(2), torch.ones(2),
                         torch.Generator().manual_seed(0))
    assert grown is not None
    assert grown.reachable([0], torch.ones(grown.num_edges, dtype=torch.bool))[1]
    assert bool(_wall_gap(grown.nodes).all())
    assert bool(_wall_gap(grown.edge_samples(slice(0, grown.num_edges)).reshape(-1, 2)).all())


def test_connect_node_takes_a_clear_direct_edge_without_rrt(monkeypatch):
    def unexpected_rrt(*args, **kwargs):
        raise AssertionError("a clear direct edge needs no RRT-Connect")

    monkeypatch.setattr(roadmap_module, "_rrt_connect", unexpected_rrt)
    graph = Roadmap(torch.tensor([[0.1, 0.9], [0.9, 0.9]]), torch.empty(0, dtype=torch.long),
                    torch.empty(0, dtype=torch.long), torch.empty((0, 10, 2)))
    config = RoadmapConfig(max_edge_distance=0.2, tick_step=0.02)
    grown = connect_node(graph, 0, [1], _wall_gap, config, torch.zeros(2), torch.ones(2),
                         torch.Generator().manual_seed(0))
    assert grown is not None and grown.reachable([0], torch.ones(grown.num_edges, dtype=torch.bool))[1]


def test_connect_node_never_stores_an_unchecked_tick():
    """A wall thinner than RRT's coarse samples: whatever path is found, every tick the roadmap
    stores (long segments split into several edges) is valid, or nothing is added."""
    def thin_wall(q):
        return ~((q[:, 0] > 0.49) & (q[:, 0] < 0.51) & (q[:, 1] < 0.8))

    for seed in range(5):
        graph = Roadmap(torch.tensor([[0.1, 0.5], [0.9, 0.5]]), torch.empty(0, dtype=torch.long),
                        torch.empty(0, dtype=torch.long), torch.empty((0, 10, 2)))
        config = RoadmapConfig(max_edge_distance=0.2, tick_step=0.02, repair_step=0.15,
                               repair_max_iterations=400, repair_batch=32)
        grown = connect_node(graph, 0, [1], thin_wall, config, torch.zeros(2), torch.ones(2),
                             torch.Generator().manual_seed(seed))
        if grown is not None:
            assert bool(thin_wall(grown.edge_samples(slice(0, grown.num_edges)).reshape(-1, 2)).all())


def test_link_nodes_adds_only_clear_unjoined_straight_chains():
    """Nodes 0-1 are joined already; 0-2 is clear and long (split into a chain); 0-3 crosses a
    wall at x in (2.4, 2.6) and is left out; repeated and reversed pairs link once."""
    config = RoadmapConfig(max_edge_distance=1.0, tick_step=0.25)
    nodes = torch.tensor([[0.0, 0.0], [0.5, 0.0], [0.0, 2.5], [3.0, 0.0]])
    inclusive = edge_tick_samples_inclusive(nodes[[0]], nodes[[1]], config.ticks_per_edge)
    edge_from, edge_to, ticks = mirrored_edges(torch.tensor([0]), torch.tensor([1]), inclusive)
    roadmap = Roadmap(nodes, edge_from, edge_to, ticks)
    clear = lambda q: ~((q[:, 0] > 2.4) & (q[:, 0] < 2.6))  # noqa: E731

    linked = link_nodes(roadmap, [(0, 1), (0, 2), (2, 0), (0, 3)], clear, config)

    assert linked.num_nodes == 4 + 2  # 0-2 is 2.5 long: three edges through two new nodes
    assert linked.num_edges == roadmap.num_edges + 2 * 3
    path = {(a, b) for a, b in zip(linked.edge_from.tolist(), linked.edge_to.tolist())}
    assert (0, 4) in path and (4, 5) in path and (5, 2) in path and not any(3 in pair for pair in path)
