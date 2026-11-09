# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Exact adjacency oracle and lazy-row allocation contract."""
from types import SimpleNamespace

import pytest
import torch

from cuarms.candidates import valid_adjacency
from cuarms.problem import Validity
from cuarms.roadmap import Roadmap


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("mode", range(3))
def test_adjacency_matches_eager_oracle(seed, mode):
    generator = torch.Generator().manual_seed(seed)
    nodes = torch.randn(21, 2, generator=generator)
    pairs = torch.combinations(torch.arange(20))
    pairs = pairs[torch.rand(len(pairs), generator=generator) > 0.4]
    sources = torch.cat((pairs[:, 0], pairs[:, 1]))
    targets = torch.cat((pairs[:, 1], pairs[:, 0]))
    order = torch.randperm(len(sources), generator=generator)
    sources, targets = sources[order], targets[order]
    roadmap = Roadmap(nodes, sources, targets, nodes[targets, None])
    validity = Validity(
        torch.rand(21, 3, generator=generator) > 0.2,
        torch.rand(len(sources), 3, generator=generator) > 0.3,
    )
    weights = torch.randn(len(sources), generator=generator)
    weights[0] = torch.inf
    expected = [
        [(e, int(targets[e]), float(weights[e])) for e in outgoing
         if validity.edge[e, mode] and validity.node[targets[e], mode]]
        for outgoing in roadmap.out_edges
    ]
    adjacency = valid_adjacency(
        SimpleNamespace(roadmap=roadmap, validity=validity), weights, mode
    )
    assert all(row is None for row in adjacency._rows)
    assert adjacency[3] == expected[3]
    assert sum(row is not None for row in adjacency._rows) == 1
    assert adjacency[3] is adjacency[3]
    assert list(adjacency) == expected
    assert adjacency[-1] == []
    with pytest.raises(IndexError):
        adjacency[len(nodes)]


def test_adjacency_snapshots_weights_and_masks():
    nodes = torch.tensor([[0.0], [1.0]])
    roadmap = Roadmap(nodes, torch.tensor([0, 1]), torch.tensor([1, 0]), nodes.flip(0)[:, None])
    validity = Validity(torch.ones(2, 1, dtype=torch.bool), torch.ones(2, 1, dtype=torch.bool))
    weights = torch.tensor([0.1, 0.2])
    adjacency = valid_adjacency(SimpleNamespace(roadmap=roadmap, validity=validity), weights, 0)
    expected = float(weights[0])
    weights.zero_()
    validity.edge.zero_()
    assert adjacency[0] == [(0, 1, expected)]
