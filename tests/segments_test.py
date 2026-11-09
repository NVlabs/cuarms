# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Segments representation: flatten_rounds + assemble_segments reproduce
the legacy round-walking assembly bit for bit (paths, events, floor SET),
emit completion ticks (dwell included), and support the edits refinement
makes (variable holds, free-motion splices). legacy_assemble is the frozen
oracle these equivalence tests compare against.
"""
import pytest
import torch

from cuarms.candidates import Candidate, Edge, Manip, Wait, realize
from cuarms.problem import Event, Problem, ManipPrimitive, Stage
from cuarms.refine.geometry import op_completion_ticks
from cuarms.retime import TickPlan, TimeFloor, retime
from cuarms.segments import (
    Free,
    Hold,
    ManipSeg,
    assemble_segments,
    flatten_rounds,
    sequence_boundaries,
)
from cuarms.solve import solve
from slot_reference import _slot_tick_configs
from toy import (
    agent_spec,
    carry_prim,
    edge_seg,
    lift_primitive as _lift_primitive,
    line_with_siding,
    pair_problem,
    toy_fk,
    toy_config,
    trivial_modes,
)


def legacy_assemble(problem, rounds, starts):
    """Verbatim pre-segments solve.assemble() (commit 72d4228d)."""
    horizon = problem.config.search.horizon
    budget = horizon * problem.agents[0].roadmap.ticks_per_edge
    paths = [
        [problem.agents[agent].roadmap.nodes[starts[agent]].unsqueeze(0)]
        for agent in range(problem.num_agents)
    ]
    events = []
    stage_completion = {}
    floors = []
    stretched = 0
    current = list(starts)
    offset = 1
    for round_idx, chosen in enumerate(rounds):
        layouts = [
            realize(cand.slots, problem.agents[agent].roadmap.ticks_per_edge, horizon)
            for agent, cand in enumerate(chosen)
        ]
        configs = [
            _slot_tick_configs(problem, agent, cand, layout, current[agent])
            for agent, (cand, layout) in enumerate(zip(chosen, layouts))
        ]
        length = max(budget, max(c.shape[0] for c in configs))
        if length > budget:
            stretched += 1
        for agent, (cand, layout, cfg) in enumerate(zip(chosen, layouts, configs)):
            if cfg.shape[0] < length:
                pad = paths[agent][-1][-1:] if cfg.shape[0] == 0 else cfg[-1:]
                cfg = torch.cat([cfg, pad.expand(length - cfg.shape[0], -1)], dim=0)
            paths[agent].append(cfg)
            prim = cand.manip
            if prim is not None:
                for event, anchor in zip(prim.events, layout.event_ticks):
                    events.append((offset + anchor, agent, event))
                if prim.min_duration > 0.0:
                    first_tick, still_end = layout.floor_range
                    if still_end == layout.ticks and length > layout.ticks:
                        still_end = length
                    first = offset + first_tick
                    last = offset + still_end - 2
                    if first > last:
                        first = last = first - 1
                    floors.append(TimeFloor(first, last, prim.min_duration))
                stage_index = next(
                    s
                    for s, stage in enumerate(problem.agents[agent].stages)
                    if prim in stage.manips
                )
                stage_completion[(agent, stage_index)] = round_idx
            current[agent] = cand.end_node
        offset += length

    plan = TickPlan(
        paths=[torch.cat(p, dim=0) for p in paths],
        time_floors=tuple(floors),
        events=tuple(sorted(events, key=lambda entry: entry[0])),
        stage_completion_rounds=stage_completion,
    )
    return plan, stretched


def _assert_equivalent(problem, rounds, starts):
    legacy, legacy_stretched = legacy_assemble(problem, rounds, starts)
    sequences, stretched, completion_rounds = flatten_rounds(problem, rounds, starts)
    plan = assemble_segments(problem, sequences, completion_rounds)
    assert stretched == legacy_stretched
    for new, old in zip(plan.paths, legacy.paths):
        assert torch.equal(new, old)
    assert sorted(plan.events, key=lambda e: (e[0], e[1])) == sorted(
        legacy.events, key=lambda e: (e[0], e[1])
    )
    # Floor ORDER is (first, agent) in the new producer vs commit order in
    # the legacy one; the set semantics is what retime() consumes.
    floor_key = lambda f: (f.first, f.last, f.seconds)  # noqa: E731
    assert sorted(plan.time_floors, key=floor_key) == sorted(
        legacy.time_floors, key=floor_key
    )
    assert plan.stage_completion_rounds == legacy.stage_completion_rounds
    # Completion ticks: every executed manip present, tick = floor end + 1
    # segment convention (the primitive's last tick, dwell included).
    for (agent, stage), tick in plan.stage_completion_ticks.items():
        assert 0 <= tick < plan.paths[agent].shape[0]
    cost_models = [spec.cost for spec in problem.agents]
    assert retime(plan, cost_models, dt=0.1).makespan == retime(
        legacy, cost_models, dt=0.1
    ).makespan
    return plan, sequences


def test_manip_floor_one_tick_falls_back_to_a_dwell():
    # A 1-tick manip has no segments of its own: its floor stretches the
    # ARRIVING travel segment, which must never be paced — scaling would
    # rescale a different motion's edge instead of the primitive's trace.
    from cuarms.segments import manip_floor

    floor = manip_floor(at=3, width=1, seconds=2.0, paced=True)
    assert (floor.first, floor.last, floor.paced) == (2, 2, False)
    wide = manip_floor(at=3, width=4, seconds=2.0, paced=True)
    assert (wide.first, wide.last, wide.paced) == (3, 5, True)


def test_stage_index_with_same_entry_realizations():
    # ManipPrimitive is eq=False (identity): two alternative realizations may
    # legally share (agent, op, entry_node). `prim in stage.manips` and
    # stage_index must compare by identity, never by tuple-eq over q_trace
    # (which raises on a multi-element bool). Pre-fix this crashed.
    roadmap, _ = line_with_siding()
    anchor = roadmap.nodes[2]
    trace_a = torch.stack([anchor, anchor])
    trace_b = torch.stack([anchor + 0.01, anchor])
    p1 = ManipPrimitive(agent=0, op=0, entry_node=2, exit_node=2, q_trace=trace_a)
    p2 = ManipPrimitive(agent=0, op=0, entry_node=2, exit_node=2, q_trace=trace_b)
    stage = Stage(goals=frozenset([2]), manips=(p1, p2))
    assert p2 in stage.manips  # identity membership, no tensor-eq crash
    assert hash(p1) != hash(anchor)  # hashable at all (eq=False keeps __hash__)
    config = toy_config()
    spec = agent_spec(
        roadmap, 0, [stage, Stage(goals=frozenset([0]))], config,
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    from cuarms.segments import stage_index
    assert stage_index(problem, 0, p1) == 0
    assert stage_index(problem, 0, p2) == 0


def _solve_toy(stages_per_agent, starts, modes=None, horizon=2):
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=horizon)
    specs = [
        agent_spec(roadmap, start, stages, config, agent=agent)
        for agent, (start, stages) in enumerate(zip(starts, stages_per_agent))
    ]
    problem = Problem(
        agents=specs,
        modes=modes or trivial_modes(len(specs), [len(s) for s in stages_per_agent]),
        config=config,
    )
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    return problem, result, roadmap


def test_flatten_assemble_matches_legacy_travel_only():
    problem, result, _ = _solve_toy(
        [
            [Stage(goals=frozenset([5]))],
            [Stage(goals=frozenset([0]))],
        ],
        starts=(0, 5),
    )
    starts = tuple(spec.start_node for spec in problem.agents)
    _assert_equivalent(problem, result.rounds, starts)


def test_flatten_assemble_matches_legacy_manip_dwell_events():
    roadmap, _ = line_with_siding()
    prim = _lift_primitive(
        roadmap, anchor=2, min_duration=0.3, events=[Event(tick=1, kind="close")]
    )
    problem, result, _ = _solve_toy(
        [
            [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([4]))],
            [Stage(goals=frozenset([5]))],
        ],
        starts=(1, 5),
        horizon=3,
    )
    starts = tuple(spec.start_node for spec in problem.agents)
    plan, sequences = _assert_equivalent(problem, result.rounds, starts)
    assert plan.events and plan.time_floors
    # Completion tick is the ManipSeg's last tick, dwell included: the floor
    # spanning [first, last] covers segments up to the segment before it.
    [(key, tick)] = list(plan.stage_completion_ticks.items())
    [floor] = plan.time_floors
    assert tick == floor.last + 1
    # The manip segment exists in the flattened sequence with its padding.
    manips = [s for seq in sequences for s in seq if isinstance(s, ManipSeg)]
    assert len(manips) == 1 and manips[0].prim is prim


def test_flatten_assemble_matches_legacy_stretched_round():
    # A trace longer than the round budget stretches its round; the other
    # agent pads at its final config and floors extend over the padding.
    roadmap, _ = line_with_siding()
    anchor_q = roadmap.nodes[1]
    lift = anchor_q + torch.tensor([0.0, 0.2])
    long_trace = torch.cat(
        [torch.stack([anchor_q, lift, anchor_q])] * 4
        + [anchor_q.unsqueeze(0)]
    )  # 13 ticks > budget 8 (horizon 2 x 4 ticks)
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=1,
        exit_node=1,
        q_trace=long_trace,
        min_duration=0.5,
    )
    problem, result, _ = _solve_toy(
        [
            [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([0]))],
            [Stage(goals=frozenset([5]))],
        ],
        starts=(1, 4),
    )
    assert result.stats.stretched_rounds >= 1
    starts = tuple(spec.start_node for spec in problem.agents)
    _assert_equivalent(problem, result.rounds, starts)


def test_hold_merging_never_changes_tick_totals():
    problem, result, _ = _solve_toy(
        [
            [Stage(goals=frozenset([5]))],
            [Stage(goals=frozenset([0]))],
        ],
        starts=(0, 5),
    )
    starts = tuple(spec.start_node for spec in problem.agents)
    sequences, _, _ = flatten_rounds(problem, result.rounds, starts)
    total = result.plan.paths[0].shape[0]
    tpe = problem.agents[0].roadmap.ticks_per_edge
    for sequence in sequences:
        ticks = sum(
            tpe if isinstance(s, Edge) else s.ticks for s in sequence
        )
        assert ticks == total
        # No two adjacent Holds at the same node (merged).
        for a, b in zip(sequence, sequence[1:]):
            if isinstance(a, Hold) and isinstance(b, Hold):
                assert a.node != b.node or a.node is None


def test_free_splice_assembles_and_retimes():
    # Replace a Hold run with a shorter Free motion + Hold: assemble_segments
    # accepts the edit, tick totals hold, and retime sees the new configs.
    problem, result, roadmap = _solve_toy(
        [
            [Stage(goals=frozenset([5]))],
            [Stage(goals=frozenset([0]))],
        ],
        starts=(0, 5),
    )
    starts = tuple(spec.start_node for spec in problem.agents)
    sequences, _, completion = flatten_rounds(problem, result.rounds, starts)
    baseline = assemble_segments(problem, sequences, completion)
    # Robot 0: splice a Free that revisits its own first edge's ticks
    # (guaranteed-continuous stand-in for a shortcut) over an equal width.
    seq = sequences[0]
    edge_idx = next(i for i, s in enumerate(seq) if isinstance(s, Edge))
    edge = seq[edge_idx]
    q = roadmap.edge_ticks[edge.edge]
    seq[edge_idx] = Free(q_ticks=q.clone())
    edited = assemble_segments(problem, sequences, completion)
    for new, old in zip(edited.paths, baseline.paths):
        assert torch.equal(new, old)
    cost_models = [spec.cost for spec in problem.agents]
    assert (
        retime(edited, cost_models, dt=0.1).makespan
        == retime(baseline, cost_models, dt=0.1).makespan
    )


# --- Pair-carry segments: synchronized coupled spans ---


def _hold(roadmap, node, ticks):
    return Hold(config=roadmap.nodes[node], ticks=ticks, node=node)


def _pair_fixture(routes, homes, min_duration=0.2, events=()):
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = carry_prim(roadmap, routes, min_duration=min_duration, events=events)
    problem = pair_problem(config, roadmap, prim, starts=(1, 4), homes=homes)
    return roadmap, problem, prim


def test_pair_flatten_synchronized_manip_segs():
    # Coupled rounds flatten into one shared span on both participants.
    _, problem, prim = _pair_fixture(((1, 1, 1), (4, 4, 4)), homes=(0, 5))
    result = solve(problem, toy_fk, verbose=False)
    assert result.stats.solved
    starts = tuple(spec.start_node for spec in problem.agents)
    sequences, _, completion = flatten_rounds(problem, result.rounds, starts)
    spans = {}
    for agent in (0, 1):
        bounds = sequence_boundaries(problem, agent, sequences[agent])
        [(index, seg)] = [
            (i, s) for i, s in enumerate(sequences[agent])
            if isinstance(s, ManipSeg) and s.prim is prim
        ]
        spans[agent] = (bounds[index], bounds[index + 1])
        assert seg.ticks - seg.pad == prim.ticks
    assert spans[0] == spans[1]
    plan = assemble_segments(problem, sequences, completion)  # span assert green
    assert (0, 0) in plan.stage_completion_ticks
    assert (1, 0) in plan.stage_completion_ticks


def test_pair_events_emitted_once_leader_tagged():
    # The shared prim sits in BOTH sequences; its events fire once, from the
    # leader's (attach/detach attribution stays with prim.agent).
    _, problem, prim = _pair_fixture(
        ((1, 1, 1), (4, 4, 4)), homes=(0, 5), events=(Event(tick=1, kind="close"),))
    result = solve(problem, toy_fk, verbose=False)
    assert result.stats.solved
    hits = [(tick, agent) for tick, agent, event in result.plan.events if event.kind == "close"]
    assert len(hits) == 1 and hits[0][1] == prim.agent


def test_pair_completion_ticks_are_shared():
    roadmap, problem, prim = _pair_fixture(((1, 1), (4, 4)), homes=(1, 4), min_duration=0.0)
    tpe = roadmap.ticks_per_edge
    chosen = [
        Candidate(slots=(Manip(prim, 1), Wait(1)), end_node=1, end_h=0.0),
        Candidate(slots=(Manip(prim, 1), Wait(4)), end_node=4, end_h=0.0),
    ]
    sequences, _, completion = flatten_rounds(problem, [chosen], (1, 4))
    plan = assemble_segments(problem, sequences, completion)
    ticks = plan.stage_completion_ticks
    assert ticks[(0, 0)] == ticks[(1, 0)] == 2 * tpe
    assert op_completion_ticks(problem, plan) == {prim.op: 2 * tpe}


def test_pair_floors_pay_min_duration_once():
    roadmap, problem, prim = _pair_fixture(((1, 1), (4, 4)), homes=(1, 4), min_duration=0.3)
    sequences = [
        [_hold(roadmap, 1, 1), ManipSeg(prim, pad=6)],
        [_hold(roadmap, 4, 1), ManipSeg(prim, pad=6)],
    ]
    plan = assemble_segments(problem, sequences)
    assert len(plan.time_floors) == 1
    cost_models = [spec.cost for spec in problem.agents]
    assert retime(plan, cost_models, dt=0.1).makespan == pytest.approx(0.3)


def test_follower_path_carries_its_own_arm():
    # Each sequence's coupled span realizes its OWN arm's trace block; soc
    # prices both arms while makespan pays the shared clock once.
    roadmap, problem, prim = _pair_fixture(((1, 2), (4, 3)), homes=(2, 3), min_duration=0.0)
    chosen = [
        Candidate(slots=(Manip(prim, 1), Wait(2)), end_node=2, end_h=0.0),
        Candidate(slots=(Manip(prim, 1), Wait(3)), end_node=3, end_h=0.0),
    ]
    sequences, _, completion = flatten_rounds(problem, [chosen], (1, 4))
    plan = assemble_segments(problem, sequences, completion)
    for agent in (0, 1):
        assert torch.equal(plan.paths[agent][1 : 1 + prim.ticks], prim.trace_of(agent))
    retimed = retime(plan, [spec.cost for spec in problem.agents], dt=0.1)
    assert retimed.makespan > 0.0
    assert retimed.sum_of_costs == pytest.approx(2 * retimed.makespan)


def test_pair_entry_assert_fires_off_the_entry():
    # flatten's per-participant entry read: the follower one node off its own
    # entry (leader home) fails loudly, never a silently shifted trace.
    roadmap, problem, prim = _pair_fixture(((1, 1), (4, 4)), homes=(1, 4))
    chosen = [
        Candidate(slots=(Manip(prim, 1), Wait(1)), end_node=1, end_h=0.0),
        Candidate(slots=(Manip(prim, 1), Wait(4)), end_node=4, end_h=0.0),
    ]
    with pytest.raises(AssertionError, match="off its entry node"):
        flatten_rounds(problem, [chosen], (1, 3))


def test_desynchronized_coupled_span_asserts():
    # assemble_segments is the enforcing invariant: a shifted or missing
    # participant span fails, even when tick totals agree.
    roadmap, problem, prim = _pair_fixture(((1, 1), (4, 4)), homes=(1, 4))
    shifted = [
        [_hold(roadmap, 1, 1), ManipSeg(prim, pad=2), _hold(roadmap, 1, 4)],
        [_hold(roadmap, 4, 5), ManipSeg(prim, pad=2)],
    ]
    with pytest.raises(AssertionError, match="desynchronized coupled span"):
        assemble_segments(problem, shifted)
    missing = [
        [_hold(roadmap, 1, 1), ManipSeg(prim, pad=2), _hold(roadmap, 1, 4)],
        [_hold(roadmap, 4, 9)],
    ]
    with pytest.raises(AssertionError, match="desynchronized coupled span"):
        assemble_segments(problem, missing)


def test_variable_hold_expresses_sub_slot_shifts():
    # A Hold can shrink by d ticks with the freed width appended after the
    # following motion — the shift move's representational requirement, not
    # expressible with fixed-width Wait slots.
    problem, result, roadmap = _solve_toy(
        [
            [Stage(goals=frozenset([5]))],
            [Stage(goals=frozenset([0]))],
        ],
        starts=(0, 5),
    )
    starts = tuple(spec.start_node for spec in problem.agents)
    sequences, _, completion = flatten_rounds(problem, result.rounds, starts)
    seq = sequences[0]
    hold_idx, hold = next(
        (i, s) for i, s in enumerate(seq) if isinstance(s, Hold) and s.ticks > 3
    )
    edge_idx = next(
        (i for i in range(hold_idx + 1, len(seq)) if isinstance(seq[i], Edge)), None
    )
    if edge_idx is None:
        # Shift has nothing to pull earlier for this plan shape; the
        # representational property is exercised by the splice test above.
        pytest.skip("solved toy plan has no Edge after the chosen Hold")
    d = 3
    hold.ticks -= d
    end_node = int(roadmap.edge_to[seq[edge_idx].edge])
    seq.insert(edge_idx + 1, Hold(config=roadmap.nodes[end_node], ticks=d, node=end_node))
    edited = assemble_segments(problem, sequences, completion)
    assert edited.paths[0].shape[0] == result.plan.paths[0].shape[0]
    # The edge's ticks now start d ticks earlier than in the incumbent.
    moved = edited.paths[0][1 : -d]
    original = result.plan.paths[0][1 + d :]
    assert torch.equal(moved[-roadmap.ticks_per_edge :], original[-roadmap.ticks_per_edge :])
