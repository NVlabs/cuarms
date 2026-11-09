# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Prebuilt collision tables must reproduce the built-table search."""
import dataclasses

import torch

from cuarms.candidates import Manip
from cuarms.lacam import LaCAM
from cuarms.preflight import run_preflight
from cuarms.problem import Problem, ManipPrimitive, Stage
from cuarms.refine import plan_cost
from cuarms.roadmap import Roadmap
from cuarms.solve import solve
from cuarms.table import _PrebuiltSlotStore
from toy import (
    add_held_pool,
    agent_spec,
    carry_modes,
    line_with_siding,
    pick_primitive,
    toy_fk,
    toy_config,
    trivial_modes,
)


def _with_prebuilt(config, on: bool):
    return dataclasses.replace(
        config, search=dataclasses.replace(config.search, prebuilt_table=on)
    )


def _assert_same_search(build_problem):
    """Solve with built and prebuilt tables and compare the results."""
    default = solve(build_problem(False), fk_spheres=toy_fk, verbose=False)
    prebuilt = solve(build_problem(True), fk_spheres=toy_fk, verbose=False)
    assert prebuilt.stats.solved == default.stats.solved
    # Identical verdicts => identical trajectory: every counter matches.
    assert prebuilt.stats.hl_expansions == default.stats.hl_expansions
    assert prebuilt.stats.rounds_attempted == default.stats.rounds_attempted
    assert prebuilt.stats.revisits == default.stats.revisits
    assert prebuilt.stats.rounds == default.stats.rounds
    assert len(prebuilt.plan.paths) == len(default.plan.paths)
    for ours, theirs in zip(prebuilt.plan.paths, default.plan.paths):
        assert torch.equal(ours, theirs)
    return default, prebuilt


def test_prebuilt_identity_travel_swap():
    # Pure travel: tick-vs-tick slot gathers only (edge-edge tick-aligned,
    # edge/node any-tick, node-node).
    def build(on):
        roadmap, _ = line_with_siding()
        config = _with_prebuilt(toy_config(), on)
        specs = [
            agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config),
            agent_spec(roadmap, 4, [Stage(goals=frozenset([0]))], config, agent=1),
        ]
        return Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)

    _assert_same_search(build)


def test_prebuilt_identity_manip_dwell_optimize():
    # Manip-bearing (swept) candidates + a min_duration dwell, under
    # optimize-mode DFBnB: swept-vs-slot rows and swept-vs-swept pieces all
    # fire, and the incumbent bookkeeping must land on the same upper.
    def build(on):
        roadmap, _ = line_with_siding()
        config = _with_prebuilt(toy_config(optimize=True), on)
        prim = ManipPrimitive(
            agent=0, op=0, entry_node=2, exit_node=2,
            q_trace=roadmap.nodes[2].unsqueeze(0).repeat(3, 1), min_duration=0.5,
        )
        specs = [
            agent_spec(
                roadmap, 0,
                [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([0]))],
                config,
            ),
            agent_spec(roadmap, 5, [Stage(goals=frozenset([4]))], config, agent=1),
        ]
        return Problem(agents=specs, modes=trivial_modes(2, [2, 1]), config=config)

    default, prebuilt = _assert_same_search(build)
    assert prebuilt.stats.upper_bound == default.stats.upper_bound
    assert prebuilt.stats.solutions_found == default.stats.solutions_found


def test_prebuilt_identity_carry_modes():
    # Held-op gather pools: the carrier's travel spheres CHANGE with the
    # mode (object riding the grasp), so the slot tables are keyed per
    # (held_i, held_j) pair and both combos must assemble identically.
    def build(on):
        roadmap, _ = line_with_siding()
        config = _with_prebuilt(toy_config(), on)
        prim = pick_primitive(roadmap, anchor=1, op=0, agent=0)
        specs = [
            agent_spec(
                roadmap, 1,
                [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([2]))],
                config, num_modes=2,
            ),
            agent_spec(roadmap, 5, [Stage(goals=frozenset([4]))], config, num_modes=2, agent=1),
        ]
        add_held_pool(specs[0], 0)
        return Problem(
            agents=specs, modes=carry_modes([2, 1], op=0, carrier=0), config=config
        )

    _assert_same_search(build)


def test_prebuilt_identity_pair_carry():
    # Pair-carry group commit: the leader's composed pair volume and the
    # follower's inert row and the leader both ride the swept lane through
    # assemble, and a third robot crossing the corridor exercises the
    # swept-vs-slot pieces — prebuilt == built bit-identical.
    def build(on):
        roadmap, _ = line_with_siding()
        config = _with_prebuilt(toy_config(), on)
        prim = ManipPrimitive(
            agent=0, op=0, entry_node=1, exit_node=2,
            q_trace=torch.cat(
                [torch.stack([roadmap.nodes[1], roadmap.nodes[2]]),
                 torch.stack([roadmap.nodes[4], roadmap.nodes[3]])], dim=1),
            min_duration=0.2,
            participants=(0, 1), participant_dofs=(2, 2),
            participant_entries=(1, 4), participant_exits=(2, 3),
        )
        specs = [
            agent_spec(
                roadmap, 1,
                [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([0]))],
                config,
            ),
            agent_spec(
                roadmap, 4,
                [Stage(goals=frozenset([4]), manip=prim), Stage(goals=frozenset([5]))],
                config, agent=1,
            ),
            agent_spec(roadmap, 5, [Stage(goals=frozenset([6]))], config, agent=2),
        ]
        return Problem(
            agents=specs, modes=trivial_modes(3, [2, 2, 1]), config=config
        )

    _assert_same_search(build)


def test_prebuilt_identity_zero_edge_roadmap():
    # A hold-only robot's one-node, zero-edge subgraph (the rebuild
    # subproblem shape for a parked robot): E = 0 slot pools must assemble.
    def build(on):
        line, _ = line_with_siding()
        config = _with_prebuilt(toy_config(), on)
        parked = Roadmap(
            torch.tensor([[0.0, 0.6]]),
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, dtype=torch.long),
            torch.zeros(0, line.ticks_per_edge, 2),
        )
        specs = [
            agent_spec(parked, 0, [Stage(goals=frozenset([0]))], config),
            agent_spec(line, 0, [Stage(goals=frozenset([5]))], config, agent=1),
        ]
        return Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)

    _assert_same_search(build)


def test_rebuild_subproblem_search_turns_on_prebuilt_tables():
    # rebuild._subproblem_search_config is the mandated switch-on point;
    # the default search keeps the built path.
    from cuarms.refine.rebuild import _subproblem_search_config

    roadmap, _ = line_with_siding()
    config = toy_config()
    specs = [agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config)]
    problem = Problem(agents=specs, modes=trivial_modes(1, [1]), config=config)
    assert problem.config.search.prebuilt_table is False  # default untouched
    tuned = _subproblem_search_config(
        problem, problem.config.refine, seed=1, time_limit=None
    )
    assert tuned.config.search.prebuilt_table is True


def test_shared_prebuilt_slots_are_exact_and_keep_search_state_fresh():
    roadmap, _ = line_with_siding()
    config = _with_prebuilt(toy_config(optimize=True), True)
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=2,
        exit_node=2,
        q_trace=roadmap.nodes[2].unsqueeze(0).repeat(3, 1),
        min_duration=0.5,
    )
    agents = [
        agent_spec(
            roadmap,
            0,
            [
                Stage(goals=frozenset([2]), manip=prim),
                Stage(goals=frozenset([0])),
            ],
            config,
        ),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([4]))], config, agent=1),
    ]
    problem = Problem(
        agents=agents, modes=trivial_modes(2, [2, 1]), config=config
    )
    run_preflight(problem, toy_fk)
    plain = solve(problem, fk_spheres=None, verbose=False)
    slots = _PrebuiltSlotStore.prepare(problem.agents, problem.config.table)
    first_reused = solve(
        problem, fk_spheres=None, verbose=False, prebuilt_slots=slots
    )
    first_tables = dict(slots.tables)
    second_reused = solve(
        problem, fk_spheres=None, verbose=False, prebuilt_slots=slots
    )
    reused = [first_reused, second_reused]
    assert plain.stats.solved
    assert first_tables and slots.tables.keys() == first_tables.keys()
    assert all(slots.tables[key] is table for key, table in first_tables.items())
    ignored = {
        "preflight_seconds",
        "search_init_seconds",
        "search_seconds",
        "first_solution_seconds",
        "last_improvement_seconds",
        "table_gate_domain",
        "table_gate_survivors",
        "table_gate_hits",
        "table_dense_fallbacks",
    }
    expected_stats = {
        key: value for key, value in vars(plain.stats).items() if key not in ignored
    }

    def round_signature(result):
        def slot_signature(slot):
            if isinstance(slot, Manip):
                return type(slot).__name__, id(slot.prim), slot.span
            return type(slot).__name__, tuple(vars(slot).values())

        return tuple(
            tuple(
                (
                    tuple(slot_signature(slot) for slot in candidate.slots),
                    candidate.end_node,
                    candidate.end_h,
                    None if candidate.manip is None else id(candidate.manip),
                )
                for candidate in round_candidates
            )
            for round_candidates in result.rounds
        )

    for result in reused:
        assert round_signature(result) == round_signature(plain)
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(result.plan.paths, plain.plan.paths)
        )
        assert result.plan.time_floors == plain.plan.time_floors
        assert result.plan.events == plain.plan.events
        assert result.plan.stage_completion_rounds == plain.plan.stage_completion_rounds
        assert result.plan.stage_completion_ticks == plain.plan.stage_completion_ticks
        assert plan_cost(problem, result.plan).hex() == plan_cost(
            problem, plain.plan
        ).hex()
        assert {
            key: value
            for key, value in vars(result.stats).items()
            if key not in ignored
        } == expected_stats

    first = LaCAM(
        problem,
        config,
        verbose=False,
        prebuilt_slots=slots,
    )
    second = LaCAM(
        problem,
        config,
        verbose=False,
        prebuilt_slots=slots,
    )
    assert first.generator is not second.generator
    assert first.stats is not second.stats
    assert first._round_plan_cache is not second._round_plan_cache
    assert first._prebuilt_tables is not second._prebuilt_tables
    assert first._prebuilt_tables._slot_tables is second._prebuilt_tables._slot_tables
    assert first._prebuilt_tables._swept_rows is not second._prebuilt_tables._swept_rows
    assert first._prebuilt_tables._pairs is not second._prebuilt_tables._pairs
