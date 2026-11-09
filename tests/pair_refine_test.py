# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Refine policy for pair carries. The coupled volume is ONE
leader-attributed TimedSet co-owned by every participant (certify exempts
participants, enforces third robots); shortcut edits structurally exclude
coupled spans (counted as coupled_span_skips); rebuild clones a shared prim
ONCE per attempt (identity aliased into both remapped chains, per-participant
node remaps, counted skips on provenance loss); the SIPP lane refuses pair
problems at construction."""
import dataclasses

import pytest
import torch

from cuarms.config import RefineConfig
from cuarms.preflight import run_preflight
from cuarms.problem import Problem, ManipPrimitive, ModeMap, Stage
from cuarms.refine import make_state, refine
from cuarms.refine.geometry import (build_plan_geometry, certify_edits,
                                     replace_robot_geometry)
from cuarms.refine.moves import shortcut
from cuarms.refine.moves.base import splice, travel_windows
from cuarms.refine.rebuild import (
    _rebuild_problem,
    _stage_steps,
    refine_rebuild,
    visited_node_path,
)
from cuarms.refine.score import (
    _relaxed_robot_time,
    cost_lower_bound,
)
from cuarms.refine.sipp_refiner import SippRefiner
from cuarms.segments import (
    Hold,
    ManipSeg,
    assemble_segments,
    sequence_boundaries,
)
from cuarms.solve import Result, SolveStats
from toy import (
    RADIUS,
    agent_spec,
    carry_prim,
    config_spheres,
    edge_seg,
    line_with_siding,
    min_separation,
    pair_problem,
    static_validity,
    toy_fk,
    toy_config,
    trivial_modes,
)

SPAN_AT = 4  # both participants' pre-rendezvous Hold width
SPAN_LAST = SPAN_AT + 3 + 2  # 3 trace ticks + pad 2


def _refine_config(**overrides):
    base = dict(budget_iterations=8, seed=0, num_samples=32,
                min_saving=1e-4)
    base.update(overrides)
    return RefineConfig(**base)


def _callbacks(problem):
    return toy_fk, static_validity(problem)


def _pair_incumbent(third=True, **refine_overrides):
    """The pair toy incumbent: mirrored 4-tick pre-rendezvous Holds, the
    still carry (entries == exits == (1, 4)) at tick SPAN_AT with pad 2,
    one post-carry travel leg each; optional parked third robot at the
    siding."""
    roadmap, siding = line_with_siding()
    config = dataclasses.replace(
        toy_config(), refine=_refine_config(**refine_overrides))
    prim = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)))
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 4), homes=(0, 5),
        third=(siding, [Stage(goals=frozenset([siding]))]) if third else None)
    run_preflight(problem, toy_fk)
    tpe = roadmap.ticks_per_edge
    r0 = [Hold(roadmap.nodes[1], SPAN_AT, 1), ManipSeg(prim, pad=2),
          edge_seg(roadmap, 1, 0), Hold(roadmap.nodes[0], 4, 0)]
    r1 = [Hold(roadmap.nodes[4], SPAN_AT, 4), ManipSeg(prim, pad=2),
          edge_seg(roadmap, 4, 5), Hold(roadmap.nodes[5], 4, 5)]
    sequences = [r0, r1]
    if third:
        total = SPAN_LAST + tpe + 4
        sequences.append([Hold(roadmap.nodes[siding], total, siding)])
    plan = assemble_segments(problem, sequences)
    return problem, prim, sequences, plan


def _coupled_starts(problem, sequences):
    """Per agent, the start tick of its coupled ManipSeg."""
    out = {}
    for agent in (0, 1):
        bounds = sequence_boundaries(problem, agent, sequences[agent])
        out[agent] = next(
            at for segment, at in zip(sequences[agent], bounds)
            if isinstance(segment, ManipSeg)
            and len(segment.prim.participants) > 1
        )
    return out


def test_coupled_timedset_emitted_once_leader_attributed():
    problem, prim, sequences, plan = _pair_incumbent()
    geometry = build_plan_geometry(problem, sequences, plan)
    coupled = [ts for ts in geometry.timed if len(ts.participants) > 1]
    assert len(coupled) == 1  # once, never per participant
    [ts] = coupled
    assert ts.robot == prim.agent == 0
    assert ts.participants == frozenset({0, 1})
    assert (ts.first, ts.last) == (SPAN_AT, SPAN_LAST)
    assert torch.equal(ts.spheres.cpu(), prim.swept)
    # Both participants' per-tick travel rows stay PAD during the span.
    for agent in (0, 1):
        assert bool(
            (geometry.per_tick[SPAN_AT:SPAN_LAST, agent, :, 3] <= 0).all())


def test_certify_exempts_participants_enforces_third_robot():
    problem, prim, sequences, plan = _pair_incumbent()
    geometry = build_plan_geometry(problem, sequences, plan)
    roadmap = problem.agents[0].roadmap
    probe = config_spheres(roadmap.nodes[4]).reshape(1, 1, 4)  # follower anchor

    def certify(robot, ticks):
        ticks = torch.tensor(ticks, dtype=torch.long)
        ok = certify_edits(
            geometry, robot, probe.expand(ticks.numel(), -1, -1),
            torch.zeros(ticks.numel(), dtype=torch.long), ticks, 1,
            problem.config.table.margin,
            member_margin=problem.config.preflight.member_margin,
        )
        return bool(ok[0])

    inside = [SPAN_AT + 1, SPAN_AT + 2]
    assert not certify(2, inside)  # the pair volume blocks a third robot
    assert certify(0, inside)  # co-owned: the leader's edits are exempt
    assert certify(1, inside)  # ... and the follower's
    late = [plan.paths[0].shape[0] - 2]  # follower long gone from node 4
    assert certify(2, late)


def test_coupled_participants_must_share_one_span():
    problem, prim, sequences, _ = _pair_incumbent()
    desynced = [list(seq) for seq in sequences]
    desynced[0][1] = ManipSeg(prim, pad=0)
    desynced[0][3] = Hold(
        problem.agents[0].roadmap.nodes[0], 6, 0)
    with pytest.raises(AssertionError, match="desynchronized coupled span"):
        assemble_segments(problem, desynced)


def test_pair_stage_steps_advance_participants_atomically():
    problem, _, sequences, _ = _pair_incumbent(third=False)
    steps = _stage_steps(problem, sequences)
    assert [counts for tick, counts in steps if tick == SPAN_LAST] == [(1, 1)]
    assert (1, 0) not in [counts for _, counts in steps]


def test_pair_span_uses_the_joint_pre_mode():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = carry_prim(roadmap, ((1, 1, 2), (4, 4, 3)))
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 4), homes=(2, 3)
    )
    problem.modes = ModeMap(2, {(0, 0): 0, (1, 1): 1}, {})
    sequences = [
        [Hold(roadmap.nodes[1], 2, 1), ManipSeg(prim, pad=2)],
        [Hold(roadmap.nodes[4], 2, 4), ManipSeg(prim, pad=2)],
    ]
    steps = _stage_steps(problem, sequences)
    _, _, _, occupied = visited_node_path(problem, 0, sequences[0], steps)
    assert occupied[-1] == {0}


def test_travel_windows_never_cover_the_coupled_span():
    problem, _, sequences, _ = _pair_incumbent()
    for agent in (0, 1):
        windows = travel_windows(problem, agent, sequences[agent])
        assert windows  # pre- and post-span travel is still editable
        for first, last in windows:
            assert last <= SPAN_AT or first >= SPAN_LAST


def test_pair_participant_commit_takes_the_full_geometry_rebuild(monkeypatch):
    """An accepted single-robot step for a PAIR participant must skip the
    incremental geometry lane because its coupled TimedSet is co-owned."""
    import cuarms.refine.loop as loop_mod
    from cuarms.refine.loop import Incumbent, Step
    from cuarms.refine.stats import plan_cost
    from cuarms.solve import SolveStats

    problem, prim, sequences, plan = _pair_incumbent()
    fk, validity = _callbacks(problem)
    incumbent = Incumbent(problem, sequences, plan, [], SolveStats(solved=True),
                          plan_cost(problem, plan), fk, validity)
    calls = 0
    real = loop_mod.replace_robot_geometry

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(loop_mod, "replace_robot_geometry", counted)
    candidate = list(sequences)
    candidate[0] = list(sequences[0])  # robot 0 is a pair participant
    incumbent.commit(Step(problem, candidate, plan, incumbent.cost, robot=0))
    assert calls == 0  # full rebuild, never the incremental lane
    fresh = build_plan_geometry(problem, candidate, plan)
    assert torch.equal(incumbent.state.geometry.per_tick, fresh.per_tick)
    coupled = [ts for ts in incumbent.state.geometry.timed
               if len(ts.participants) > 1]
    assert coupled and all(
        ts.last == max(f.last for f in fresh.timed
                       if len(f.participants) > 1) for ts in coupled)


def test_replace_robot_geometry_refuses_pair_participants():
    """The incremental lane's own backstop for the loop gate: a pair
    participant's rebuild dies at the loud assert."""
    problem, _prim, sequences, plan = _pair_incumbent()
    geometry = build_plan_geometry(problem, sequences, plan)
    with pytest.raises(AssertionError, match="full geometry rebuild"):
        replace_robot_geometry(problem, geometry, 0, sequences[0], plan)


def test_prioritized_skips_coupled_suffix_counted():
    problem, _, sequences, plan = _pair_incumbent()
    fk, validity = _callbacks(problem)
    state = make_state(problem, sequences, plan, fk, validity)
    meta = {}
    edits = shortcut.propose(
        problem, state, torch.Generator().manual_seed(0), meta)
    # A pair robot's suffix contains the coupled ManipSeg, so every
    # prioritized (suffix-slide) candidate is proposed-and-skipped, counted;
    # only window-local path edits may remain for the pair robots.
    assert meta.get("prioritized_coupled_skips", 0) >= 2
    assert not any(
        e.meta.get("variant") == "prioritized" and e.robot in (0, 1)
        for e in edits
    )


def test_shortcut_counts_coupled_window_exclusions():
    problem, _, sequences, plan = _pair_incumbent(third=False)
    fk, validity = _callbacks(problem)
    state = make_state(problem, sequences, plan, fk, validity)
    meta = {}
    shortcut.propose(problem, state, torch.Generator().manual_seed(0), meta)
    # Both robots carry exactly one coupled span; propose covers every
    # robot, so both spans are surfaced — not silent.
    assert meta.get("coupled_span_skips") == 2


def test_moves_leave_coupled_spans_bit_identical():
    # Pair robots get no prioritized edits at all (coupled-suffix skips);
    # the edits that remain (third-robot edits, off-span path shortcuts)
    # must leave both coupled spans' ticks bit-identical through splice +
    # assemble. The third robot gets a travel leg so there is something to
    # propose.
    problem, _, sequences, _ = _pair_incumbent()
    roadmap = problem.agents[2].roadmap
    siding = problem.agents[2].start_node
    total = sequence_boundaries(problem, 2, sequences[2])[-1]
    sequences[2] = [
        Hold(roadmap.nodes[siding], total - roadmap.ticks_per_edge, siding),
        edge_seg(roadmap, siding, 3),
    ]
    plan = assemble_segments(problem, sequences)
    fk, validity = _callbacks(problem)
    state = make_state(problem, sequences, plan, fk, validity)
    generator = torch.Generator().manual_seed(0)
    checked = 0
    for move in (shortcut.propose,):
        for edit in move(problem, state, generator, {}):
            candidate = list(sequences)
            candidate[edit.robot] = splice(
                problem, edit.robot, sequences[edit.robot], edit)
            # assemble runs the span-alignment assert; starts stay put and
            # the trace ticks are bit-identical for BOTH participants.
            new_plan = assemble_segments(problem, candidate)
            starts = _coupled_starts(problem, candidate)
            assert starts == {0: SPAN_AT, 1: SPAN_AT}
            for agent in (0, 1):
                assert torch.equal(
                    new_plan.paths[agent][SPAN_AT:SPAN_AT + 3],
                    plan.paths[agent][SPAN_AT:SPAN_AT + 3])
            checked += 1
    assert checked >= 1


def test_cost_lower_bound_prices_each_participants_own_arm():
    # Leader's trace moves 1 -> 2 (0.3 s), the follower's is still (its
    # 0.2 s dwell floor): the relaxed walk must price each arm's OWN block,
    # not the [T, 4] pair trace (which would crash the dof-2 cost model).
    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    prim = carry_prim(roadmap, ((1, 2), (4, 4)))
    problem = pair_problem(config, roadmap, prim, starts=(1, 4), homes=(2, 4))
    run_preflight(problem, toy_fk)
    r0 = [Hold(roadmap.nodes[1], 4, 1), ManipSeg(prim, pad=3),
          Hold(roadmap.nodes[2], 4, 2)]
    r1 = [Hold(roadmap.nodes[4], 4, 4), ManipSeg(prim, pad=3),
          Hold(roadmap.nodes[4], 4, 4)]
    plan = assemble_segments(problem, [r0, r1])
    times = [
        _relaxed_robot_time(spec, path)
        for spec, path in zip(problem.agents, plan.paths)
    ]
    assert times[0] == pytest.approx(0.3)
    assert times[1] == pytest.approx(0.2)  # min_duration, own still arm
    assert cost_lower_bound(problem, plan) == pytest.approx(0.3)


def test_edit_refine_end_to_end_on_the_pair_toy():
    # The loop-init path (cost_lower_bound on a pair problem) plus the full
    # propose/certify/accept pipeline: never regresses, keeps separation,
    # and every accepted edit leaves the coupled spans synchronized.
    problem, _, sequences, plan = _pair_incumbent()
    result = Result(rounds=[], plan=plan, stats=SolveStats(solved=True),
                      segments=sequences)
    fk, validity = _callbacks(problem)
    refined, stats = refine(problem, result, fk=fk, validity=validity,
                            verbose=False)
    assert stats.final_cost <= stats.initial_cost + 1e-9
    assert stats.lower_bound > 0.0
    assert min_separation(refined.plan.paths[:2]) >= 2 * RADIUS - 1e-6
    assert _coupled_starts(problem, refined.segments) == {0: SPAN_AT, 1: SPAN_AT}


def test_rebuild_clones_the_shared_prim_once():
    problem, prim, sequences, _ = _pair_incumbent()
    _, validity = _callbacks(problem)
    meta = {}
    built = _rebuild_problem(
        problem, sequences, [(seq, []) for seq in sequences], validity,
        meta=meta)
    assert built is not None and meta == {}
    small, remaps, _ = built
    lead, follow = (small.agents[a].stages[0].manips[0] for a in (0, 1))
    assert lead is follow and lead is not prim  # ONE clone, both chains
    assert lead.entry_of(0) == remaps[0][prim.entry_of(0)]
    assert lead.entry_of(1) == remaps[1][prim.entry_of(1)]
    assert lead.exit_of(0) == remaps[0][prim.exit_of(0)]
    assert lead.exit_of(1) == remaps[1][prim.exit_of(1)]
    for agent in (0, 1):
        assert small.agents[agent].stages[0].goals == frozenset(
            [lead.entry_of(agent)])


def test_rebuild_provenance_broken_participant_is_a_counted_skip():
    problem, _, sequences, _ = _pair_incumbent()
    _, validity = _callbacks(problem)
    broken = [list(seq) for seq in sequences]
    off = broken[1][-1]  # the follower's final Hold goes off-roadmap
    broken[1][-1] = Hold(off.config + 0.01, off.ticks, node=None)
    meta = {}
    built = _rebuild_problem(
        problem, broken, [(seq, []) for seq in broken], validity, meta=meta)
    assert built is None  # the WHOLE attempt, never a partial pair
    assert meta["coupled_rebuild_skips"] == 1


def test_rebuild_drops_an_off_subgraph_pair_alternative_consistently():
    roadmap, siding = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    executed = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)))
    off_map = carry_prim(roadmap, ((siding,) * 3, (siding,) * 3))
    problem = pair_problem(
        config, roadmap, (executed, off_map), starts=(1, 4), homes=(0, 5))
    run_preflight(problem, toy_fk)
    r0 = [Hold(roadmap.nodes[1], SPAN_AT, 1), ManipSeg(executed, pad=2),
          edge_seg(roadmap, 1, 0), Hold(roadmap.nodes[0], 4, 0)]
    r1 = [Hold(roadmap.nodes[4], SPAN_AT, 4), ManipSeg(executed, pad=2),
          edge_seg(roadmap, 4, 5), Hold(roadmap.nodes[5], 4, 5)]
    _, validity = _callbacks(problem)
    meta = {}
    built = _rebuild_problem(
        problem, [r0, r1], [(r0, []), (r1, [])], validity, meta=meta)
    assert built is not None
    small, _, _ = built
    for agent in (0, 1):  # dropped from BOTH chains, the survivor aliased
        assert len(small.agents[agent].stages[0].manips) == 1
    assert (small.agents[0].stages[0].manips[0]
            is small.agents[1].stages[0].manips[0])
    assert meta["coupled_rebuild_skips"] == 1


def test_rebuild_end_to_end_never_regresses_the_pair_toy():
    # The follower carries a planted post-carry wiggle (4 -> 5 -> 4 -> 5);
    # the rebuild re-solve must contain the coupled primitive (group commit
    # inside the subproblem) and never worsen. Any accepted subproblem plan
    # passed assemble's span-alignment assert during its own flatten.
    roadmap, siding = line_with_siding()
    config = dataclasses.replace(
        toy_config(), refine=_refine_config(budget_iterations=4))
    prim = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)))
    problem = pair_problem(config, roadmap, prim, starts=(1, 4), homes=(0, 5))
    run_preflight(problem, toy_fk)
    tpe = roadmap.ticks_per_edge
    r0 = [Hold(roadmap.nodes[1], SPAN_AT, 1), ManipSeg(prim, pad=2),
          edge_seg(roadmap, 1, 0), Hold(roadmap.nodes[0], 2 * tpe + 4, 0)]
    r1 = [Hold(roadmap.nodes[4], SPAN_AT, 4), ManipSeg(prim, pad=2),
          edge_seg(roadmap, 4, 5), edge_seg(roadmap, 5, 4),
          edge_seg(roadmap, 4, 5), Hold(roadmap.nodes[5], 4, 5)]
    plan = assemble_segments(problem, [r0, r1])
    result = Result(rounds=[], plan=plan, stats=SolveStats(solved=True),
                      segments=[r0, r1])
    fk, validity = _callbacks(problem)
    refined, stats = refine_rebuild(problem, result, fk=fk, validity=validity,
                                    verbose=False)
    assert stats.final_cost <= stats.initial_cost + 1e-9
    assert stats.moves["rebuild"].certified >= 1  # a re-solve actually ran
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6


def test_sipp_refiner_refuses_pair_problems_at_construction():
    problem, _, _, _ = _pair_incumbent()
    with pytest.raises(AssertionError, match="frozen team"):
        SippRefiner(problem)
