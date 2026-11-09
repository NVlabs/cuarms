# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Heuristic contract: monotone lower bound in the cost currency."""
import math

import torch

from cuarms.cost import CostModel
from cuarms.heuristic import (
    SequenceHeuristic,
    distance_heuristic,
    sequence_reachable,
)
from cuarms.problem import Stage
from cuarms.distance import _sphere_edge_distances
from toy import (
    agent_spec,
    find_edge,
    lift_primitive,
    line_with_siding,
    toy_config,
)


def test_h_zero_only_when_done():
    roadmap, _ = line_with_siding()
    config = toy_config()
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([4])), Stage(goals=frozenset([0]))], config
    )
    h = SequenceHeuristic(spec)
    assert h.h(0, 4) > 0.0  # at stage-0 goal but stage 1 remains
    assert h.h(1, 0) == 0.0
    assert h.h(1, 4) > 0.0
    assert h.h(2, 0) == 0.0  # past the end


def test_completion_strictly_beats_loitering():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = lift_primitive(roadmap, anchor=2)
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([0]))], config
    )
    h = SequenceHeuristic(spec)
    loiter = h.h(0, 2)  # standing at the anchor, manip pending
    done = h.h(1, 2)  # manip executed
    assert loiter - done >= h.manip_cost[0] > 0.0


def test_h_is_lower_bound_of_realized_cost():
    roadmap, _ = line_with_siding()
    config = toy_config()
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config)
    h = SequenceHeuristic(spec)
    # Realized cost of the direct line walk 0 -> 4 in the same currency.
    walk = roadmap.nodes[[0, 1, 2, 3, 4]]
    realized = spec.cost.path_time(walk)
    assert h.h(0, 0) <= realized + 1e-6


def test_sequence_reachability_matches_heuristic_with_directed_masks():
    roadmap, _ = line_with_siding()
    config = toy_config()
    spec = agent_spec(
        roadmap, 0,
        [Stage(goals=frozenset([2])), Stage(goals=frozenset([4]))],
        config,
    )
    generator = torch.Generator().manual_seed(4)
    for _ in range(32):
        spec.validity.edge[:, 0] = (
            torch.rand(roadmap.num_edges, generator=generator) > 0.35
        )
        expected = math.isfinite(SequenceHeuristic(spec).h(0, spec.start_node))
        assert sequence_reachable(spec) is expected


def test_sequence_reachability_does_not_price_manipulations():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = lift_primitive(roadmap, anchor=2)
    spec = agent_spec(
        roadmap,
        0,
        [
            Stage(goals=frozenset([2]), manip=prim),
            Stage(goals=frozenset([0])),
        ],
        config,
    )

    def unexpected_cost(*_args, **_kwargs):
        raise AssertionError("reachability must not evaluate the objective")

    spec.cost.trace_cost = unexpected_cost
    assert sequence_reachable(spec)


def test_path_distances_batches_independent_paths():
    config = toy_config()
    distance_config = config.cost.__class__(
        distance_metric="sphere",
        weights=config.cost.weights,
    )
    calls = []

    def distance_fn(q_from, q_to):
        calls.append(q_from.shape[0])
        return (q_to - q_from).abs().sum(dim=-1)

    cost = CostModel(
        distance_config,
        velocity_limits=torch.ones(2),
        distance_fn=distance_fn,
    )
    paths = [
        torch.tensor([[0.0, 0.0], [1.0, 2.0], [3.0, 2.0]]),
        torch.tensor([[4.0, 4.0]]),
        torch.tensor([[0.0, 1.0], [2.0, 1.0], [2.0, 5.0], [3.0, 6.0]]),
    ]

    assert cost.path_distances(paths) == [5.0, 0.0, 8.0]
    assert calls == [5]


def test_distance_heuristic_retains_batched_primitive_costs():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = lift_primitive(roadmap, anchor=2)
    spec = agent_spec(
        roadmap,
        0,
        [Stage(goals=frozenset([2]), manip=prim)],
        config,
    )

    heuristic = distance_heuristic(spec)

    assert heuristic.primitive_costs == {
        id(prim): spec.cost.path_distance(prim.trace_of(spec.agent))
    }


def test_sphere_edge_distances_matches_endpoint_formula():
    generator = torch.Generator().manual_seed(7)
    node_spheres = torch.rand(9, 5, 4, generator=generator)
    edge_from = torch.tensor([0, 1, 3, 8, 4, 2])
    edge_to = torch.tensor([1, 3, 8, 4, 2, 0])
    scale = 1.7
    source = node_spheres[edge_from]
    target = node_spheres[edge_to]
    displacement = torch.norm(
        target[..., :3] - source[..., :3], dim=-1
    )
    radii = ((source[..., 3] + target[..., 3]) / 2.0).clamp_min(0.0)
    expected = (
        scale
        * (4.0 / 3.0 * torch.pi * radii.pow(3) * displacement).sum(dim=1)
    )

    actual = _sphere_edge_distances(
        node_spheres, edge_from, edge_to, scale, chunk=2
    )
    assert torch.equal(actual, expected)


def test_cost_to_go_takes_only_the_edges_of_the_stage_modes():
    """The line's 2-3 edge is closed in mode 1: from a stage that occurs only in mode 1 the goal
    beyond it is out of reach; one that may occur in either mode keeps the straight line."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    closed = [find_edge(roadmap, 2, 3), find_edge(roadmap, 3, 2)]

    def h(modes):
        spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([5]), modes=modes)], config, num_modes=2)
        spec.validity.edge[closed, 1] = False
        return SequenceHeuristic(spec).h(0, 0)

    assert h(frozenset({1})) == math.inf
    assert h(frozenset({0, 1})) == h(None) < math.inf
