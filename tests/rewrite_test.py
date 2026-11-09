# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Exact regression oracle for optimize-mode high-level rewrites."""
from collections import deque
import math

import pytest

from cuarms.lacam import HLNode, LaCAM


def _reference_rewrite(search, source, target, chosen, edge_cost):
    source.outgoing_edges[target] = (edge_cost, chosen)
    queue = deque([source])
    while queue:
        current = queue.popleft()
        for successor, (transition_cost, via) in current.outgoing_edges.items():
            g_val = current.g + transition_cost
            if g_val < successor.g:
                successor.g = g_val
                successor.f = g_val + successor.h
                successor.parent = current
                successor.chosen_from_parent = via
                if successor is search._incumbent and search._record_incumbent(successor):
                    return True
                queue.append(successor)
                if search._id_bound is not None:
                    if successor.f <= search._id_bound + 1e-9:
                        search._open.push(successor)
                    else:
                        search._min_next_bound = min(search._min_next_bound, successor.f)
                elif (
                    search._incumbent is not None
                    and successor.g + search._weight * successor.h < search._upper
                ):
                    search._open.push(successor)
    return False


class _Open(list):
    push = list.append


class _Search:
    def __init__(self, incumbent, id_bound, certify):
        self._incumbent = incumbent
        self._id_bound = id_bound
        self._min_next_bound = math.inf
        self._open = _Open()
        self._weight = 1.25
        self._upper = 100.0
        self._certify = certify
        self.recorded = []

    def _record_incumbent(self, node):
        self.recorded.append(node)
        return self._certify


def _case(incumbent_name=None, id_bound=None, certify=False, decrease=False):
    values = {"s": (2.0, 0.1), "t": (math.inf, 0.2), "a": (math.inf, 0.3),
              "b": (math.inf, 0.4), "z": (math.inf, 0.5)}
    nodes = {
        name: HLNode((0,), (0,), None, None, [0.0], [0], g=g, h=h, f=g + h,
                     outgoing_edges={})
        for name, (g, h) in values.items()
    }
    choices = {}
    for tag, source, target, cost in (
        ("ss", "s", "s", 0.0),
        ("ta", "t", "a", 3.0), ("tb", "t", "b", 1.0),
        ("az", "a", "z", 1.0), ("bz", "b", "z", 0.5),
        ("zt", "z", "t", 100.0), ("zz", "z", "z", 0.0),
    ):
        choices[tag] = [tag]
        nodes[source].outgoing_edges[nodes[target]] = (cost, choices[tag])
    choices["st"] = ["st"]
    if decrease:
        for name, g in (("t", 12.0), ("a", 7.0), ("b", 13.0), ("z", 8.0)):
            nodes[name].g = g
            nodes[name].f = g + nodes[name].h
        nodes["s"].outgoing_edges.clear()
        for tag, target, cost in (("sa", "a", 5.0), ("old_st", "t", 10.0),
                                  ("sz", "z", 6.0)):
            choices[tag] = [tag]
            nodes["s"].outgoing_edges[nodes[target]] = (cost, choices[tag])
    incumbent = object() if incumbent_name == "other" else None
    if incumbent_name not in (None, "other"):
        incumbent = nodes[incumbent_name]
    return nodes, choices, _Search(incumbent, id_bound, certify)


def _snapshot(nodes, choices, search):
    names = {node: name for name, node in nodes.items()}
    def chosen_tag(chosen):
        if chosen is None:
            return None
        tag = chosen[0]
        assert chosen is choices[tag]
        return tag
    return (
        {name: (value.g.hex(), value.f.hex(), names.get(value.parent),
                chosen_tag(value.chosen_from_parent)) for name, value in nodes.items()},
        {name: tuple((names[target], cost.hex(), chosen_tag(chosen))
                     for target, (cost, chosen) in node.outgoing_edges.items())
         for name, node in nodes.items()},
        tuple(names[node] for node in search._open),
        tuple(names[node] for node in search.recorded),
        search._min_next_bound.hex(),
    )


@pytest.mark.parametrize(
    "incumbent,id_bound,certify,decrease",
    [
        (None, None, False, False), ("other", None, False, True),
        (None, 6.0, False, False), ("t", None, False, False),
        ("t", None, True, False), ("z", None, True, False),
    ],
)
def test_direct_seeded_rewrite_matches_reference(incumbent, id_bound, certify, decrease):
    old_nodes, old_choices, old_search = _case(incumbent, id_bound, certify, decrease)
    new_nodes, new_choices, new_search = _case(incumbent, id_bound, certify, decrease)
    old = _reference_rewrite(old_search, old_nodes["s"], old_nodes["t"],
                             old_choices["st"], 2.0)
    new = LaCAM._rewrite(new_search, new_nodes["s"], new_nodes["t"],
                         new_choices["st"], 2.0)
    assert new == old
    assert _snapshot(new_nodes, new_choices, new_search) == _snapshot(
        old_nodes, old_choices, old_search
    )


class _CountingDict(dict):
    items_calls = 0

    def items(self):
        self.items_calls += 1
        return super().items()


@pytest.mark.parametrize(
    "edge_cost,target_g",
    [(2.0, 3.0), (math.nan, 3.0), (2.0, math.nan), (math.inf, math.inf)],
)
def test_non_improving_rewrite_does_not_scan_source(edge_cost, target_g):
    nodes, choices, search = _case()
    nodes["s"].g = 1.0
    nodes["t"].g = target_g
    nodes["s"].outgoing_edges = _CountingDict()
    assert not LaCAM._rewrite(search, nodes["s"], nodes["t"], choices["st"], edge_cost)
    assert nodes["s"].outgoing_edges.items_calls == 0
    stored_cost, stored_chosen = nodes["s"].outgoing_edges[nodes["t"]]
    if math.isnan(edge_cost):
        assert math.isnan(stored_cost)
    else:
        assert stored_cost == edge_cost
    assert stored_chosen is choices["st"]
