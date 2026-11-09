# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Fixed-budget rounds under slot-list candidates: slot spans sum to the
budget, min_duration sizes the Manip span, floors span the round tail
(structural dwell absorption), stretch is oversized-sole-trace only."""
import dataclasses
import torch

from cuarms.candidates import (
    Edge,
    Manip,
    Wait,
    enumerate_candidates,
    manip_span,
    nominal_tick_seconds,
    realize,
    valid_adjacency,
)
from cuarms.heuristic import slot_heuristic
from cuarms.problem import Event, Problem, ManipPrimitive, Stage
from cuarms.retime import retime
from cuarms.solve import solve
from toy import (
    agent_spec,
    lift_primitive,
    line_with_siding,
    toy_fk,
    toy_config,
    trivial_modes,
)


def _cand_ticks(cand, roadmap, config):
    """Realized tick count of a candidate (Candidate no longer caches it)."""
    return realize(cand.slots, roadmap.ticks_per_edge, config.search.horizon).ticks


def _enumerate(spec, node, config, successor=False):
    # The beam contract: heuristic tables, adjacency weights, and slot_cost
    # share one currency — the slot tables, as in the joint search.
    heuristic = slot_heuristic(spec)
    adjacency = valid_adjacency(spec, heuristic.edge_weights, mode=0)
    return enumerate_candidates(
        spec, heuristic, node, 0, True, adjacency,
        adjacency if successor else None,
        spec.validity.node[:, 0].tolist() if successor else None,
        config.search, nominal_tick_seconds(spec, config),
        torch.Generator().manual_seed(0),
    )


def test_h1_manip_is_entry_only_but_sole_slot_fits():
    # Budget = 1 slot: [Edge, Manip] needs 2 spans, so an agent one edge
    # from the entry gets NO manip candidate this round, while standing at
    # the entry yields the sole-slot one realized to the budget.
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=1)
    prim = lift_primitive(roadmap, anchor=1)
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([0]))], config
    )
    assert all(c.manip is None for c in _enumerate(spec, node=0, config=config))
    direct = [c for c in _enumerate(spec, node=1, config=config) if c.manip is prim]
    assert len(direct) == 1
    (slot,) = direct[0].slots
    assert isinstance(slot, Manip) and slot.prim is prim and slot.span == 1
    assert _cand_ticks(direct[0], roadmap, config) == config.search.horizon * roadmap.ticks_per_edge


def test_h2_edge_then_manip_fills_the_budget():
    # Budget = 2 slots: one Edge slot to the entry plus the span-1 Manip.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = lift_primitive(roadmap, anchor=1)
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([0]))], config
    )
    with_manip = [c for c in _enumerate(spec, node=0, config=config) if c.manip is prim]
    assert len(with_manip) == 1
    first, second = with_manip[0].slots
    assert isinstance(first, Edge) and first.node == 1
    assert isinstance(second, Manip) and second.prim is prim
    assert _cand_ticks(with_manip[0], roadmap, config) == config.search.horizon * roadmap.ticks_per_edge


def test_post_manip_wait_and_edge_continuations_compete():
    # Standing at the entry with 2 slots of budget: the beam emits BOTH the
    # dwell-absorbing [Manip, Wait] and the progress [Manip, Edge] shapes
    # as ordinary entries competing on merit; without a successor adjacency
    # (unmapped mode) only Wait continuations appear.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = lift_primitive(roadmap, anchor=1)
    spec = agent_spec(
        roadmap, 1, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    cands = [c for c in _enumerate(spec, node=1, config=config, successor=True) if c.manip is prim]
    shapes = {tuple(type(slot).__name__ for slot in c.slots) for c in cands}
    assert ("Manip", "Wait") in shapes
    assert ("Manip", "Edge") in shapes
    progress = next(
        c for c in cands if isinstance(c.slots[1], Edge) and c.slots[1].node == 2
    )
    still = next(c for c in cands if isinstance(c.slots[1], Wait))
    assert progress.end_node == 2 and progress.end_h < still.end_h
    for c in _enumerate(spec, node=1, config=config):
        if c.manip is not prim:
            continue
        index = next(i for i, slot in enumerate(c.slots) if isinstance(slot, Manip))
        assert all(isinstance(slot, Wait) for slot in c.slots[index + 1 :])


def test_exact_fill_manip_candidate_is_enumerated():
    # Admission boundary: two Edge slots to the entry plus the span-1 Manip
    # consume spans + span == horizon EXACTLY — the candidate must exist
    # (dropping it pushes every such stage one round later).
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=3)
    prim = lift_primitive(roadmap, anchor=2)
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([0]))], config
    )
    exact = [c for c in _enumerate(spec, node=0, config=config) if c.manip is prim]
    assert len(exact) == 1
    assert [type(slot).__name__ for slot in exact[0].slots] == ["Edge", "Edge", "Manip"]
    assert _cand_ticks(exact[0], roadmap, config) == config.search.horizon * roadmap.ticks_per_edge


def test_wait_eviction_keeps_the_best_manip_candidate():
    # k_top = 2 fills with two manip-bearing candidates (the pure wait
    # loses on merit): the guaranteed wait must evict the WORST — the best
    # (manip + progress edge) stays at the front, the wait sits last, and
    # the list is replaced-into, not appended-past k_top.
    roadmap, _ = line_with_siding()
    config = toy_config(k_top=2)
    prim = lift_primitive(roadmap, anchor=1)
    spec = agent_spec(
        roadmap, 1, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    cands = _enumerate(spec, node=1, config=config, successor=True)
    assert len(cands) == config.search.select.k_top
    assert cands[0].manip is prim and cands[0].end_node == 2
    assert cands[-1].is_pure_wait


def test_timed_events_size_the_manip_span():
    # A 3-tick trace with a 0.5 s gripper event: retime holds the event for
    # 0.5 s (~5.6 ticks at 0.09 s), so 3 + 5.6 ticks span 3 four-tick slots.
    roadmap, _ = line_with_siding()
    config = toy_config()
    anchor_q = roadmap.nodes[1]
    lift = anchor_q + torch.tensor([0.0, 0.2])
    prim = ManipPrimitive(
        agent=0, op=0, entry_node=1, exit_node=1,
        q_trace=torch.stack([anchor_q, lift, anchor_q]),
        events=(Event(tick=1, kind="close", duration=0.5),),
    )
    spec = agent_spec(
        roadmap, 1, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    tick_seconds = nominal_tick_seconds(spec, config)
    assert manip_span(prim, roadmap.ticks_per_edge, tick_seconds) == 3
    without = dataclasses.replace(prim, events=())
    assert manip_span(without, roadmap.ticks_per_edge, tick_seconds) == 1
    # Two arms' events on one tick are held together, for the longer one.
    paired = dataclasses.replace(prim, events=prim.events + (Event(tick=1, kind="open", duration=0.2),))
    assert manip_span(paired, roadmap.ticks_per_edge, tick_seconds) == 3


def test_min_duration_sizes_the_manip_span():
    # tick_seconds = tick_step / v_ref = 0.09 s; a 0.5 s dwell needs ~5.6
    # ticks > one 4-tick slot, so the 3-tick trace spans 2 slots — the
    # whole h2 round — and realizes trace + hold-padding to the budget.
    roadmap, _ = line_with_siding()
    config = toy_config()
    anchor_q = roadmap.nodes[1]
    lift = anchor_q + torch.tensor([0.0, 0.2])
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=1,
        exit_node=1,
        q_trace=torch.stack([anchor_q, lift, anchor_q]),
        min_duration=0.5,
    )
    spec = agent_spec(
        roadmap, 1, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    tick_seconds = nominal_tick_seconds(spec, config)
    assert manip_span(prim, roadmap.ticks_per_edge, tick_seconds) == 2
    cands = [c for c in _enumerate(spec, node=1, config=config, successor=True) if c.manip is prim]
    assert cands and all(len(c.slots) == 1 for c in cands)
    assert _cand_ticks(cands[0], roadmap, config) == config.search.horizon * roadmap.ticks_per_edge


def test_post_manip_edge_advances_through_arrival_stage():
    # Manip at 1 (3-tick trace, 0.3 s dwell -> span 1), then travel stages
    # {2} and {3}: one round realizes [trace(3), hold-padding(1), edge(4)],
    # its floor spans the manip slot only (never post-manip motion), and
    # the edge arrival at 2 credits the travel stage — node 3 falls in the
    # second round.
    roadmap, _ = line_with_siding()
    config = toy_config()
    anchor_q = roadmap.nodes[1]
    lift = anchor_q + torch.tensor([0.0, 0.2])
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=1,
        exit_node=1,
        q_trace=torch.stack([anchor_q, lift, anchor_q]),
        min_duration=0.3,
    )
    stages = [
        Stage(goals=frozenset([1]), manip=prim),
        Stage(goals=frozenset([2])),
        Stage(goals=frozenset([3])),
    ]
    spec = agent_spec(roadmap, 1, stages, config)
    problem = Problem(agents=[spec], modes=trivial_modes(1, [3]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    budget = result.stats.round_ticks
    chosen = result.rounds[result.plan.stage_completion_rounds[(0, 0)]][0]
    assert chosen.manip is prim
    assert isinstance(chosen.slots[-1], Edge) and chosen.slots[-1].node == 2
    assert result.stats.rounds == 2
    path = result.plan.paths[0]
    assert path.shape[0] == 1 + result.stats.rounds * budget
    assert path[4].allclose(anchor_q)  # hold-padding at the exit config
    assert path[budget].allclose(roadmap.nodes[2])  # edge arrival at round end
    [floor] = result.plan.time_floors
    assert (floor.first, floor.last, floor.seconds) == (1, 3, 0.3)
    assert path[-1].allclose(roadmap.nodes[3])


def test_direct_manip_floor_spans_round_tail_and_absorbs():
    # Agent 0 welds in place (2-tick still trace, 0.5 s dwell) while agent 1
    # travels two edges (0.6 s) in the same round: the round holds the fixed
    # budget, the floor spans the trace plus its still tail, and retiming
    # with the floor costs nothing extra — concurrent motion absorbs the
    # dwell.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=2,
        exit_node=2,
        q_trace=roadmap.nodes[2].unsqueeze(0).repeat(2, 1),
        min_duration=0.5,
    )
    specs = [
        agent_spec(
            roadmap, 2,
            [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([2]))],
            config,
        ),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([3]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 1]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    budget = result.stats.round_ticks
    assert result.stats.stretched_rounds == 0
    assert result.plan.paths[0].shape[0] == 1 + result.stats.rounds * budget
    offset = 1 + result.plan.stage_completion_rounds[(0, 0)] * budget
    [floor] = result.plan.time_floors
    assert (floor.first, floor.last, floor.seconds) == (offset, offset + budget - 2, 0.5)
    costs = [spec.cost for spec in specs]
    baseline = retime(dataclasses.replace(result.plan, time_floors=()), costs, dt=0.05)
    floored = retime(result.plan, costs, dt=0.05)
    assert baseline.makespan >= 0.5
    assert abs(floored.makespan - baseline.makespan) < 1e-6


def test_min_duration_span_holds_across_both_slots_and_absorbs():
    # h3: a 2-tick still weld with a 0.5 s dwell needs 5.6 nominal ticks >
    # one 4-tick slot -> span 2. The committed [Manip(2), Edge] realizes
    # trace + hold-padding across BOTH manip slots, the floor spans exactly
    # them (never the trailing edge), and the peer's concurrent motion
    # absorbs the dwell completely under retime.
    roadmap, siding = line_with_siding()
    config = toy_config(horizon=3)
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=2,
        exit_node=2,
        q_trace=roadmap.nodes[2].unsqueeze(0).repeat(2, 1),
        min_duration=0.5,
    )
    specs = [
        agent_spec(
            roadmap, 2, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([1]))], config
        ),
        # Three edges of travel (5 -> siding) keep the peer moving through
        # every floored segment, whatever slot shape it commits.
        agent_spec(roadmap, 5, [Stage(goals=frozenset([siding]))], config, agent=1),
    ]
    assert manip_span(prim, roadmap.ticks_per_edge, nominal_tick_seconds(specs[0], config)) == 2
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 1]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    assert result.stats.rounds == 1 and result.stats.stretched_rounds == 0
    chosen = result.rounds[0][0]
    manip_slot, tail = chosen.slots
    assert isinstance(manip_slot, Manip) and manip_slot.span == 2
    assert isinstance(tail, Edge) and tail.node == 1
    layout = realize(chosen.slots, roadmap.ticks_per_edge, config.search.horizon)
    assert layout.slot_ranges == ((0, 8), (8, 12))
    assert layout.trace_range == (0, 2) and layout.hold_range == (2, 8)
    assert layout.floor_range == (0, 8)  # both manip slots, not the edge
    held_still = result.plan.paths[0][1:9]
    assert held_still.allclose(roadmap.nodes[2].expand_as(held_still))
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[1])
    [floor] = result.plan.time_floors
    assert (floor.first, floor.last, floor.seconds) == (1, 7, 0.5)
    costs = [spec.cost for spec in specs]
    baseline = retime(dataclasses.replace(result.plan, time_floors=()), costs, dt=0.05)
    floored = retime(result.plan, costs, dt=0.05)
    assert baseline.makespan >= 0.5
    assert abs(floored.makespan - baseline.makespan) < 1e-6


def test_stretched_round_matches_oversized_sole_trace():
    # A 6-tick trace against a 4-tick budget stretches exactly its own round
    # to the trace length; every other round stays budget-length.
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=1)
    anchor_q = roadmap.nodes[2]
    lift = anchor_q + torch.tensor([0.0, 0.2])
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=2,
        exit_node=2,
        q_trace=torch.stack([anchor_q, lift, anchor_q]).repeat(2, 1),
    )
    spec = agent_spec(
        roadmap, 2, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([0]))], config
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    budget = result.stats.round_ticks
    assert prim.ticks > budget
    assert result.stats.stretched_rounds == 1
    assert result.plan.paths[0].shape[0] == 1 + prim.ticks + (result.stats.rounds - 1) * budget
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[0])
