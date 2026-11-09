# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Differential tests for directional constraint-prefix masks."""
from collections import deque
import itertools

import numpy as np

import cuarms.lacam as lacam_module
from cuarms.lacam import LaCAM
from cuarms.pibt import RoundState
from cuarms.problem import Problem, Stage
from cuarms.table import CollisionTable
from toy import agent_spec, line_with_siding, toy_config, trivial_modes


def _scalar_sequence(table, order):
    queue = deque([()])
    sequence = []
    while queue:
        prefix = queue.popleft()
        sequence.append(prefix)
        depth = len(prefix)
        if depth == len(order):
            continue
        agent = order[depth]
        for candidate in range(table.counts[agent]):
            if all(
                not table.collides(agent, fixed, candidate, fixed_candidate)
                for fixed, fixed_candidate in zip(order, prefix)
            ):
                queue.append(prefix + (candidate,))
    return sequence


def _assert_directional_masks(table):
    for i, j in itertools.permutations(range(len(table.counts)), 2):
        expected = tuple(
            sum(
                (not table.collides(i, j, ci, cj)) << ci
                for ci in range(table.counts[i])
            )
            for cj in range(table.counts[j])
        )
        assert table.directional_masks(i, j) == expected


def _pattern_table(counts, salt=0):
    table = CollisionTable(list(counts))
    for i, j in itertools.permutations(range(len(counts)), 2):
        ci, cj = np.indices((counts[i], counts[j]))
        table._np[i, j, : counts[i], : counts[j]] = (
            (ci * 11 + cj * 7 + i * 5 + j * 3 + salt) % 13 < 4
        )
    return table


def test_directional_masks_pin_orientation_and_bit_order():
    table = CollisionTable([3, 2])
    table._np[0, 1, :3, :2] = np.array(
        [[False, True], [True, False], [False, False]]
    )
    table._np[1, 0, :2, :3] = True
    assert table.directional_masks(0, 1) == (0b101, 0b110)
    assert table.directional_masks(1, 0) == (0, 0, 0)


def test_prefix_masks_match_scalar_directional_pair_sweep():
    for num_agents in (2, 3):
        counts = [2] * num_agents
        for i, j in itertools.permutations(range(num_agents), 2):
            for pattern in range(16):
                table = CollisionTable(counts)
                for ci, cj in itertools.product(range(2), repeat=2):
                    table._np[i, j, ci, cj] = bool(pattern & (1 << (2 * ci + cj)))
                _assert_directional_masks(table)


def test_prefix_masks_cover_orders_widths_empty_counts_and_padding():
    for case, counts in enumerate(
        ([0, 1, 3, 2], [10, 3, 2, 1], [32, 2, 2, 2], [70, 3, 1, 2])
    ):
        table = _pattern_table(counts, case)
        width = max(counts)
        if width:
            for i, j in itertools.permutations(range(4), 2):
                table._np[i, j, counts[i] :, :] = True
                table._np[i, j, :, counts[j] :] = True
                masks = table.directional_masks(i, j)
                assert len(masks) == counts[j]
                assert all(mask >> counts[i] == 0 for mask in masks)
        _assert_directional_masks(table)


def test_lacam_emits_exact_fifo_prefills_and_releases_masks(monkeypatch):
    counts = [3, 2, 2, 1]
    table = _pattern_table(counts)
    config = toy_config()
    roadmap, _ = line_with_siding()
    starts = (0, 1, 2, 3)
    specs = [
        agent_spec(roadmap, start, [Stage(goals=frozenset([5]))], config, agent=agent)
        for agent, start in enumerate(starts)
    ]
    problem = Problem(
        agents=specs, modes=trivial_modes(4, [1] * 4), config=config
    )
    search = LaCAM(problem, config, verbose=False)
    expanded = []
    runner_calls = []
    mask_calls = []
    directional_masks = table.directional_masks

    def tracked_masks(i, j):
        mask_calls.append((i, j))
        return directional_masks(i, j)

    def expand(node):
        expanded.append(node)
        node.round_state = RoundState(
            candidates=[[None] * count for count in counts],
            table=table,
            committed=[None] * 4,
        )

    def reject(state, order, priorities, who=(), where=()):
        runner_calls.append((tuple(order), tuple(who), tuple(where)))
        return False

    search.ensure_expanded = expand
    table.directional_masks = tracked_masks
    monkeypatch.setattr(lacam_module, "_run_prepared_round", reject)
    assert search.solve(starts) is None
    order = runner_calls[0][0]
    expected = _scalar_sequence(table, order)
    assert runner_calls == [(order, order[: len(prefix)], prefix) for prefix in expected]
    reached = sorted({len(prefix) for prefix in expected if len(prefix) < 4})
    assert mask_calls == [(order[d], order[p]) for d in reached for p in range(d)]
    assert expanded[0].constraint_masks == []
