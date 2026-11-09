# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""PIBT round semantics: interference inheritance, wait under inheritance."""
import pickle
from itertools import permutations, product

import pytest
import torch

import cuarms.pibt as pibt_module
from cuarms._pibt_native import RoundEngine
from cuarms.candidates import Candidate, Edge, Wait
from cuarms.pibt import (
    RoundState,
    _get_native_engine,
    _run_prepared_round,
    run_round,
)
from cuarms.table import CollisionTable


def cand(end_node, end_h, wait=False):
    slot = Wait(end_node) if wait else Edge(0, end_node)
    return Candidate(slots=(slot,), end_node=end_node, end_h=end_h)


def make_table(counts, blocked_pairs):
    table = CollisionTable(counts)
    for (i, j, ci, cj) in blocked_pairs:
        table.blocked[i, j, ci, cj] = True
        table.blocked[j, i, cj, ci] = True
    return table


def test_inheritance_forces_yield():
    # Agent 0's best move collides with EVERY agent-1 candidate except 1's
    # move-away; interference must recurse into agent 1, which yields.
    candidates = [
        [cand(1, 0.0), cand(0, 1.0, wait=True)],
        [cand(1, 0.0, wait=True), cand(2, 1.0)],  # prefers to wait in the way
    ]
    table = make_table(
        [2, 2],
        [(0, 1, 0, 0)],  # 0's move vs 1's wait collide; 0's move vs 1's move-away fine
    )
    state = RoundState(candidates=candidates, table=table)
    assert run_round(state, order=[0, 1], priorities=[2.0, 1.0])
    assert state.committed == [0, 1]  # 0 moves, 1 vacates


def test_wait_allowed_under_inheritance():
    # 0's committed move interferes with SOME candidate of 1, but 1's wait is
    # compatible: 1 may wait under inheritance (no forced vacate).
    candidates = [
        [cand(1, 0.0), cand(0, 1.0, wait=True)],
        [cand(2, 0.0), cand(1, 1.0, wait=True)],
    ]
    table = make_table([2, 2], [(0, 1, 0, 0)])  # 0.move vs 1.move collide; waits fine
    state = RoundState(candidates=candidates, table=table)
    assert run_round(state, order=[0, 1], priorities=[2.0, 1.0])
    assert state.committed[0] == 0 and state.committed[1] == 1  # 1 waits


def test_backtrack_on_failed_chain():
    # 0's best move makes agent 1 unsolvable; 0 must backtrack to its wait.
    candidates = [
        [cand(1, 0.0), cand(0, 1.0, wait=True)],
        [cand(2, 0.0)],  # single candidate
    ]
    table = make_table([2, 1], [(0, 1, 0, 0)])
    state = RoundState(candidates=candidates, table=table)
    assert run_round(state, order=[0, 1], priorities=[2.0, 1.0])
    assert state.committed == [1, 0]  # 0 waited, 1 moved


def test_prefill_constraints_respected():
    candidates = [
        [cand(1, 0.0), cand(0, 1.0, wait=True)],
        [cand(2, 0.0), cand(1, 1.0, wait=True)],
    ]
    table = make_table([2, 2], [(0, 1, 0, 0)])
    state = RoundState(candidates=candidates, table=table)
    assert run_round(
        state, order=[0, 1], priorities=[2.0, 1.0],
        prefill_agents=(0,), prefill_cands=(1,),
    )
    assert state.committed[0] == 1  # LaCAM's constraint held


def test_partial_interference_still_triggers_inheritance():
    # 0's move hits ONE of 2's candidates (its wait) while the other stays
    # free: interference with ANY candidate must trigger, recursing into 2
    # BEFORE 1 commits — 2's escape hits 1's best, so 1 yields inside the
    # chain. Without the trigger, 1 takes its best in plain order and
    # wedges 2 (no compatible candidate left), failing the round.
    candidates = [
        [cand(1, 0.0)],
        [cand(2, 0.0), cand(3, 1.0)],
        [cand(4, 0.0, wait=True), cand(5, 1.0)],
    ]
    table = make_table(
        [1, 2, 2],
        [(0, 2, 0, 0), (1, 2, 0, 1)],  # 0.move hits 2.wait; 1.best hits 2.escape
    )
    state = RoundState(candidates=candidates, table=table)
    assert run_round(state, order=[0, 1, 2], priorities=[3.0, 2.0, 1.0])
    assert state.committed == [0, 1, 1]


def test_three_agent_yield_chain():
    # 0 pushes 1, whose only escape pushes 2.
    candidates = [
        [cand(1, 0.0)],
        [cand(1, 0.0, wait=True), cand(2, 1.0)],
        [cand(2, 0.0, wait=True), cand(3, 1.0)],
    ]
    table = make_table(
        [1, 2, 2],
        [(0, 1, 0, 0), (1, 2, 1, 0)],  # 0.move hits 1.wait; 1.escape hits 2.wait
    )
    state = RoundState(candidates=candidates, table=table)
    assert run_round(state, order=[0, 1, 2], priorities=[3.0, 2.0, 1.0])
    assert state.committed == [0, 1, 1]


def _run_round_reference(state, order, priorities, agents=(), cands=(), trace=None):
    """Frozen eager-Python semantics, independent of production helpers."""
    committed = state.committed = [None] * len(state.candidates)
    open_set = set(range(len(committed)))
    for agent, candidate in zip(agents, cands):
        committed[agent] = candidate
        open_set.discard(agent)

    def conflicts_committed(agent, candidate):
        for other, other_candidate in enumerate(committed):
            if other == agent or other_candidate is None:
                continue
            if state.table._np[agent, other, candidate, other_candidate]:
                return True
        return False

    def interferes(agent, other, candidate):
        return any(
            state.table._np[agent, other, candidate, other_candidate]
            for other_candidate in range(state.table.counts[other])
        )

    def commit(agent):
        open_set.discard(agent)
        committed_snapshot = list(committed)
        open_snapshot = set(open_set)
        inherited = sorted(open_set, key=lambda other: -priorities[other])
        for candidate in range(len(state.candidates[agent])):
            if trace is not None:
                trace.append(("candidate", agent, candidate))
            if conflicts_committed(agent, candidate):
                continue
            committed[agent] = candidate
            for other in inherited:
                if committed[other] is not None or other not in open_set:
                    continue
                if not interferes(agent, other, candidate):
                    continue
                if trace is not None:
                    trace.append(("inherit", agent, other))
                if not commit(other):
                    if trace is not None:
                        trace.append(("rollback", agent, candidate))
                    break
            else:
                return True
            committed[:] = committed_snapshot
            open_set.clear()
            open_set.update(open_snapshot)
        open_set.add(agent)
        return False

    for agent in order:
        if committed[agent] is None:
            if not commit(agent):
                return False
    return True


def _assert_round_match(
    candidates,
    table,
    order,
    priorities,
    agents=(),
    cands=(),
    native_dispatch=None,
):
    reference = RoundState(candidates, table, [9] * len(candidates))
    actual_state = RoundState(candidates, table, [9] * len(candidates))
    expected = _run_round_reference(
        reference, order, priorities, agents, cands
    )
    if native_dispatch is not None:
        engine = _get_native_engine(actual_state)
        assert engine
        output = [None] * len(candidates)
        native_result = engine.try_run(order, priorities, agents, cands, output)
        if native_dispatch:
            assert native_result in (0, 1)
            assert (bool(native_result), output) == (expected, reference.committed)
        else:
            assert native_result == -1
    actual = run_round(actual_state, order, priorities, agents, cands)
    assert (actual, actual_state.committed) == (expected, reference.committed)


def _assert_two_agent_match(candidates, table, order, agents=(), cands=()):
    _assert_round_match(
        candidates, table, order, [2.0, 1.0], agents, cands
    )


def _candidates(counts):
    return [
        [cand(index, float(index)) for index in range(count)]
        for count in counts
    ]


@pytest.mark.parametrize("num_agents", (1, 5))
def test_unsupported_agent_counts_skip_native_table_introspection(num_agents):
    class GenericTable:
        @property
        def counts(self):
            raise AssertionError("unsupported agent count inspected native metadata")

    candidates = _candidates((1,) * num_agents)
    state = RoundState(candidates, GenericTable(), [9] * num_agents)
    agents = tuple(range(num_agents))
    assert _get_native_engine(state) is False
    assert run_round(
        state,
        list(agents),
        [float(num_agents - agent) for agent in agents],
        agents,
        (0,) * num_agents,
    )
    assert state.committed == [0] * num_agents


def _set_symmetric_bits(table, counts, bits):
    table._np.fill(False)
    bit = 0
    for first_agent in range(len(counts)):
        for second_agent in range(first_agent + 1, len(counts)):
            for first in range(counts[first_agent]):
                for second in range(counts[second_agent]):
                    blocked = bool(bits & (1 << bit))
                    table._np[first_agent, second_agent, first, second] = blocked
                    table._np[second_agent, first_agent, second, first] = blocked
                    bit += 1


def test_two_agent_specialization_exhausts_symmetric_tables():
    for counts in product(range(5), repeat=2):
        candidates = _candidates(counts)
        table = CollisionTable(list(counts))
        for bits in range(1 << (counts[0] * counts[1])):
            _set_symmetric_bits(table, counts, bits)
            for order in ([0, 1], [1, 0]):
                _assert_two_agent_match(candidates, table, order)
                for fixed_agent in (0, 1):
                    for fixed_cand in range(counts[fixed_agent]):
                        _assert_two_agent_match(
                            candidates,
                            table,
                            order,
                            (fixed_agent,),
                            (fixed_cand,),
                        )

        for first in range(counts[0]):
            for second in range(counts[1]):
                for order in ([0, 1], [1, 0]):
                    _assert_two_agent_match(
                        candidates, table, order, (0, 1), (first, second)
                    )


def _set_directed_bits(table, counts, forward, reverse):
    bit = 0
    for first in range(counts[0]):
        for second in range(counts[1]):
            table._np[0, 1, first, second] = bool(forward & (1 << bit))
            table._np[1, 0, second, first] = bool(reverse & (1 << bit))
            bit += 1


def test_two_agent_specialization_preserves_directed_table_semantics():
    for counts in product(range(3), repeat=2):
        candidates = _candidates(counts)
        table = CollisionTable(list(counts))
        patterns = range(1 << (counts[0] * counts[1]))
        for forward, reverse in product(patterns, repeat=2):
            _set_directed_bits(table, counts, forward, reverse)
            for order in ([0, 1], [1, 0]):
                _assert_two_agent_match(candidates, table, order)
                for fixed_agent in (0, 1):
                    for fixed_cand in range(counts[fixed_agent]):
                        _assert_two_agent_match(
                            candidates,
                            table,
                            order,
                            (fixed_agent,),
                            (fixed_cand,),
                        )


def test_two_agent_specialization_keeps_forward_clear_failure():
    counts = (10, 10)
    candidates = _candidates(counts)
    table = CollisionTable(list(counts))
    table._np[0, 1, 0, :] = False
    table._np[1, 0, :, 0] = True
    _assert_two_agent_match(candidates, table, [0, 1])


def test_two_agent_dispatch_preserves_irregular_api_inputs():
    candidates = _candidates((2, 2))
    table = CollisionTable([2, 2])
    table._np[0, 1, 0, :] = False
    table._np[1, 0, :, 0] = True

    for order in ([0, 1], [1, 0]):
        _assert_two_agent_match(candidates, table, order, (0, 0), (0, 1))
        _assert_two_agent_match(candidates, table, order, (0, 1), (1,))
        _assert_two_agent_match(candidates, table, order, (0,), (1, 0))
    _assert_two_agent_match(candidates, table, [0])
    _assert_two_agent_match(candidates, table, [0, 0])


def _priorities(order):
    priorities = [0.0] * len(order)
    for rank, agent in enumerate(order):
        priorities[agent] = float(len(order) - rank)
    return priorities


def test_three_agent_dispatch_exhausts_symmetric_two_candidate_tables():
    counts = (2, 2, 2)
    candidates = _candidates(counts)
    table = CollisionTable(list(counts))
    for bits in range(1 << 12):
        _set_symmetric_bits(table, counts, bits)
        for order in permutations(range(3)):
            _assert_round_match(
                candidates,
                table,
                order,
                _priorities(order),
                native_dispatch=True,
            )


def test_four_agent_dispatch_exhausts_directed_single_candidate_tables():
    counts = (1, 1, 1, 1)
    candidates = _candidates(counts)
    table = CollisionTable(list(counts))
    directed_pairs = tuple(
        (first, second) for first in range(4) for second in range(4) if first != second
    )
    for bits in range(1 << len(directed_pairs)):
        table._np.fill(False)
        for bit, (first, second) in enumerate(directed_pairs):
            table._np[first, second, 0, 0] = bool(bits & (1 << bit))
        for order in permutations(range(4)):
            _assert_round_match(
                candidates,
                table,
                order,
                _priorities(order),
                native_dispatch=True,
            )


def _set_directed_pattern(table, counts):
    table._np.fill(False)
    for first in range(len(counts)):
        for second in range(len(counts)):
            if first == second:
                continue
            for first_cand in range(counts[first]):
                for second_cand in range(counts[second]):
                    key = 17 * first + 13 * second + 7 * first_cand + 5 * second_cand
                    table._np[first, second, first_cand, second_cand] = key % 11 < 3
            table._np[first, second, : counts[first], counts[second] :] = True


def test_dispatch_preserves_directed_ragged_and_count_boundaries():
    count_sets = (
        (0, 0, 0),
        (0, 1, 10),
        (2, 5, 9),
        (3, 7, 8),
        (4, 6, 10),
        (0, 0, 0, 0),
        (0, 3, 10, 32),
        (1, 4, 10, 32),
    )
    for counts in count_sets:
        candidates = _candidates(counts)
        table = CollisionTable(list(counts))
        _set_directed_pattern(table, counts)
        for order in (tuple(range(len(counts))), tuple(reversed(range(len(counts))))):
            _assert_round_match(
                candidates,
                table,
                order,
                _priorities(order),
                native_dispatch=True,
            )
            _assert_round_match(
                candidates,
                table,
                order,
                [1.0] * len(counts),
                native_dispatch=False,
            )


def test_dispatch_preserves_prefill_depth_and_irregular_fallback():
    for counts in ((2, 3, 2), (2, 1, 3, 2)):
        candidates = _candidates(counts)
        table = CollisionTable(list(counts))
        _set_directed_pattern(table, counts)
        order = tuple(reversed(range(len(counts))))
        priorities = _priorities(order)
        for depth in range(len(counts) + 1):
            for agents in permutations(range(len(counts)), depth):
                cands = tuple(
                    index % counts[agent] for index, agent in enumerate(agents)
                )
                _assert_round_match(
                    candidates,
                    table,
                    order,
                    priorities,
                    agents,
                    cands,
                    native_dispatch=True,
                )

        irregular = (
            (order[:-1], priorities, (), ()),
            ((0, 0), priorities, (), ()),
            (order, [1] * len(counts), (), ()),
            (order, priorities[:-2] + [1.0, 1.0], (), ()),
            (order, priorities, (0, 0), (0, 1)),
            (order, priorities, (0, 1), (1,)),
            (order, priorities, tuple(range(len(counts))), (99,) + (0,) * (len(counts) - 1)),
        )
        for fallback_order, fallback_priorities, agents, cands in irregular:
            _assert_round_match(
                candidates,
                table,
                fallback_order,
                fallback_priorities,
                agents,
                cands,
                native_dispatch=False,
            )


def test_reference_freezes_rollback_trace_and_failure_residue():
    candidates = _candidates((2, 1, 1))
    table = make_table([2, 1, 1], [(0, 1, 0, 0)])
    trace = []
    state = RoundState(candidates, table, [9, 9, 9])
    assert _run_round_reference(state, [0, 1, 2], [3.0, 2.0, 1.0], trace=trace)
    assert state.committed == [1, 0, 0]
    assert trace[:5] == [
        ("candidate", 0, 0),
        ("inherit", 0, 1),
        ("candidate", 1, 0),
        ("rollback", 0, 0),
        ("candidate", 0, 1),
    ]
    actual = RoundState(candidates, table, [9, 9, 9])
    assert run_round(actual, [0, 1, 2], [3.0, 2.0, 1.0])
    assert actual.committed == state.committed

    directed = CollisionTable([1, 1, 1])
    directed._np[2, 0, 0, 0] = True
    candidates = _candidates((1, 1, 1))
    reference = RoundState(candidates, directed, [9, 9, 9])
    actual = RoundState(candidates, directed, [9, 9, 9])
    assert not _run_round_reference(reference, [0, 1, 2], [3.0, 2.0, 1.0])
    assert not run_round(actual, [0, 1, 2], [3.0, 2.0, 1.0])
    assert actual.committed == reference.committed == [0, 0, None]


def test_native_dispatch_is_used_for_canonical_round(monkeypatch):
    candidates = _candidates((2, 2, 2))
    table = CollisionTable([2, 2, 2])
    _set_directed_pattern(table, (2, 2, 2))
    reference = RoundState(candidates, table, [9, 9, 9])
    expected = _run_round_reference(reference, [0, 1, 2], [3.0, 2.0, 1.0])

    def reject_fallback(*_args, **_kwargs):
        raise AssertionError("canonical round entered the Python PIBT recursion")

    monkeypatch.setattr(pibt_module, "_commit", reject_fallback)
    actual = RoundState(candidates, table, [9, 9, 9])
    assert run_round(actual, [0, 1, 2], [3.0, 2.0, 1.0]) is expected
    assert actual.committed == reference.committed


def test_native_dispatch_preserves_deep_four_agent_rollback():
    counts = (2, 2, 2, 2)
    candidates = _candidates(counts)
    table = CollisionTable(list(counts))
    for indices in (
        (0, 1, 0, 0),
        (1, 2, 0, 0),
        (1, 2, 1, 0),
        (2, 3, 0, 0),
        (3, 2, 0, 0),
        (3, 2, 1, 0),
        (2, 1, 1, 0),
    ):
        table._np[indices] = True

    reference = RoundState(candidates, table, [9] * 4)
    trace = []
    assert _run_round_reference(
        reference, [0, 1, 2, 3], [4.0, 3.0, 2.0, 1.0], trace=trace
    )
    assert reference.committed == [0, 1, 1, 0]
    assert sum(event[0] == "rollback" for event in trace) >= 3
    _assert_round_match(
        candidates,
        table,
        [0, 1, 2, 3],
        [4.0, 3.0, 2.0, 1.0],
        native_dispatch=True,
    )


@pytest.mark.parametrize("counts", ((2, 3, 2), (2, 1, 3, 2)))
def test_prepared_dispatch_preserves_every_lacam_prefix_depth(
    counts, monkeypatch
):
    candidates = _candidates(counts)
    table = CollisionTable(list(counts))
    _set_directed_pattern(table, counts)
    order = tuple(reversed(range(len(counts))))
    priorities = _priorities(order)
    actual_state = RoundState(candidates, table, [9] * len(candidates))
    outcomes = set()
    for depth in range(len(counts) + 1):
        agents = order[:depth]
        cands = tuple(
            (index + 1) % counts[agent] for index, agent in enumerate(agents)
        )
        reference = RoundState(candidates, table, [9] * len(candidates))
        expected = _run_round_reference(
            reference, order, priorities, agents, cands
        )
        actual = _run_prepared_round(
            actual_state, order, priorities, agents, cands
        )
        assert (actual, actual_state.committed) == (
            expected,
            reference.committed,
        )
        outcomes.add((actual, tuple(actual_state.committed)))
        if depth == 0:
            assert actual_state._native_engine

            def reject_revalidation(_state):
                raise AssertionError("prepared dispatch repeated validation")

            monkeypatch.setattr(
                pibt_module, "_get_native_engine", reject_revalidation
            )
    assert len(outcomes) > 1


def test_prepared_dispatch_rejects_noncanonical_internal_inputs():
    state = RoundState(
        _candidates((1, 1, 1)), CollisionTable([1, 1, 1]), [9] * 3
    )
    with pytest.raises(ValueError, match="canonical contract"):
        _run_prepared_round(state, [0, 0, 2], [3.0, 2.0, 1.0])
    assert state.committed == [9, 9, 9]


def test_public_dispatch_revalidates_a_prepared_state_after_mutation():
    candidates = _candidates((1, 1, 1))
    table = CollisionTable([1, 1, 1])
    state = RoundState(candidates, table, [9] * 3)
    assert _run_prepared_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    prepared_engine = state._native_engine

    replacement = CollisionTable([1, 1, 1])
    replacement.blocked[2, 0, 0, 0] = True
    state.table = replacement
    assert not run_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    assert state.committed == [0, 0, None]
    assert state._native_engine is not prepared_engine


def test_prepared_dispatch_sees_in_place_table_mutation():
    state = RoundState(
        _candidates((1, 1, 1)), CollisionTable([1, 1, 1]), [9] * 3
    )
    assert _run_prepared_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    prepared_engine = state._native_engine

    state.table.blocked[2, 0, 0, 0] = True
    assert not _run_prepared_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    assert state.committed == [0, 0, None]
    assert state._native_engine is prepared_engine


def test_native_cache_tracks_mutable_round_structure():
    counts = (1, 1, 1)
    candidates = _candidates(counts)
    table = CollisionTable(list(counts))
    state = RoundState(candidates, table, [9] * 3)
    engine = _get_native_engine(state)
    assert engine
    assert run_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    assert state.committed == [0, 0, 0]
    assert _get_native_engine(state) is engine

    table._np[2, 0, 0, 0] = True
    assert not run_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    assert state.committed == [0, 0, None]
    assert _get_native_engine(state) is engine

    replacement = CollisionTable(list(counts))
    state.table = replacement
    assert run_round(
        state,
        [0, 1, 2],
        [3.0, 2.0, 1.0],
        prefill_agents=(2,),
        prefill_cands=(0,),
    )
    replacement_engine = _get_native_engine(state)
    assert replacement_engine and replacement_engine is not engine

    replacement.counts[0] = True
    assert _get_native_engine(state) is False
    replacement.counts[0] = 1
    candidates[0].append(cand(9, 9.0))
    assert _get_native_engine(state) is False
    candidates[0].pop()
    recovered_engine = _get_native_engine(state)
    assert recovered_engine and recovered_engine is not replacement_engine


@pytest.mark.parametrize(
    "runner", (run_round, _run_prepared_round), ids=("public", "prepared")
)
def test_round_state_pickle_drops_and_rebuilds_native_cache(runner):
    candidates = _candidates((1, 1, 1))
    state = RoundState(candidates, CollisionTable([1, 1, 1]), [9] * 3)
    assert run_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    assert state._native_engine

    restored = pickle.loads(pickle.dumps(state))
    assert restored._native_engine is None
    assert restored._native_blocked is None
    assert restored._native_table is None
    assert restored._native_signature is None
    restored.table.blocked[2, 0, 0, 0] = True
    assert restored.table._np[2, 0, 0, 0]
    assert not runner(restored, [0, 1, 2], [3.0, 2.0, 1.0])
    assert restored.committed == [0, 0, None]


def test_collision_table_subclass_uses_python_contract():
    class AlwaysBlockedTable(CollisionTable):
        def collides(self, *_args):
            return True

        def any_against(self, *_args):
            return True

    state = RoundState(
        _candidates((1, 1, 1)), AlwaysBlockedTable([1, 1, 1]), [9] * 3
    )
    assert _get_native_engine(state) is False
    assert not run_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    assert state.committed == [None, None, None]


@pytest.mark.parametrize("num_agents", (3, 4))
def test_collision_table_subclass_skips_native_metadata(num_agents):
    class OpaqueTable(CollisionTable):
        def __init__(self):
            pass

        @property
        def counts(self):
            raise AssertionError("table subclass entered native metadata")

    candidates = _candidates((1,) * num_agents)
    state = RoundState(candidates, OpaqueTable(), [9] * num_agents)
    agents = tuple(range(num_agents))
    assert _get_native_engine(state) is False
    assert run_round(
        state,
        list(agents),
        [float(num_agents - agent) for agent in agents],
        agents,
        (0,) * num_agents,
    )
    assert state.committed == [0] * num_agents


def test_malformed_prefill_preserves_exception_and_residue():
    candidates = _candidates((1, 1, 1))
    table = CollisionTable([1, 1, 1])
    output = [7, 7, 7]
    engine = _get_native_engine(RoundState(candidates, table, [9] * 3))
    assert engine.try_run(
        [0, 1, 2], [3.0, 2.0, 1.0], (9,), (0,), output
    ) == -1
    assert output == [7, 7, 7]

    reference = RoundState(candidates, table, [9] * 3)
    actual = RoundState(candidates, table, [9] * 3)
    reference_error = actual_error = None
    try:
        _run_round_reference(
            reference, [0, 1, 2], [3.0, 2.0, 1.0], (9,), (0,)
        )
    except Exception as error:
        reference_error = error
    try:
        run_round(actual, [0, 1, 2], [3.0, 2.0, 1.0], (9,), (0,))
    except Exception as error:
        actual_error = error
    assert type(actual_error) is type(reference_error) is IndexError
    assert actual.committed == reference.committed == [None, None, None]


def test_native_engine_rejects_overflowing_buffer_dimensions():
    with pytest.raises(ValueError, match="wrong byte length"):
        RoundEngine(bytearray(), [0, 0, 0], 1 << 32)


def test_native_engine_freezes_direct_count_length():
    class StatefulCounts:
        calls = 0

        def __len__(self):
            self.calls += 1
            return 3 if self.calls == 1 else 99

        def __getitem__(self, _index):
            return 0

    counts = StatefulCounts()
    RoundEngine(bytearray(), counts, 0)
    assert counts.calls == 1


def test_native_engine_rejects_count_length_before_narrowing_to_int():
    class HugeCounts:
        def __len__(self):
            return (1 << 32) + 3

    with pytest.raises((OverflowError, ValueError)):
        RoundEngine(bytearray(), HugeCounts(), 0)


def test_native_engine_freezes_direct_candidate_counts():
    class StatefulCounts:
        calls = [0, 0, 0]

        def __len__(self):
            return 3

        def __getitem__(self, index):
            self.calls[index] += 1
            return 0 if self.calls[index] == 1 else 1

    counts = StatefulCounts()
    RoundEngine(bytearray(), counts, 0)
    assert counts.calls == [1, 1, 1]


def test_oversized_indices_retain_python_fallback_residue():
    candidates = _candidates((1, 1, 1))
    table = CollisionTable([1, 1, 1])
    priorities = [3.0, 2.0, 1.0]
    huge = 1 << 100
    engine = _get_native_engine(RoundState(candidates, table, [9] * 3))
    output = [7, 7, 7]
    assert engine.try_run([huge, 1, 2], priorities, (), (), output) == -1
    assert engine.try_run([0, 1, 2], priorities, (huge,), (0,), output) == -1
    assert engine.try_run([0, 1, 2], priorities, (0,), (huge,), output) == -1
    assert output == [7, 7, 7]

    _assert_round_match(
        candidates,
        table,
        [0, 1, 2],
        priorities,
        (0, 1, 2),
        (huge, 0, 0),
        native_dispatch=False,
    )
