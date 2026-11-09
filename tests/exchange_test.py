# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Exchange exemption for the handover pair-row clear.

Marks part: `exchange_marks` derivation over one agent round — only
Edge-free candidates are ever marked (wait-padded Manip candidates carry their
prim's (op, exchange_ops); pure-Wait candidates of a pinned chained round carry
the stage's), welded-travel candidates stay unmarked, empty exchange_ops is the
None fast path, and stage realizations must agree on exchange_ops.

Table part: `apply_exchange_exemption` (mutual-handshake post-verdict
clear) and its ensure_expanded threading, gated by an exact-mask oracle on a
toy handover whose take trace ends ON the pinned giver: production blocked ==
build_table + a brute-force mutual rule over hand-derived marks, on BOTH table
paths, with the named window cells (cleared contacts, blocked welded travel)
asserted individually.

Preflight part: the exchange-handshake contract rejects every malformed handshake shape —
one-sided or same-agent listings, pairs without a chained side, a missing
pin-producer requires, and a chained exchange stage requiring no counterpart —
as PreflightError.
"""
import dataclasses

import pytest
import torch

from cuarms.candidates import (
    Candidate,
    Edge,
    Manip,
    Wait,
    enumerate_candidates,
    exchange_hold_candidates,
    exchange_marks,
    gather_plan_spheres,
    nominal_tick_seconds,
    valid_adjacency,
)
from cuarms.heuristic import SequenceHeuristic
from cuarms.lacam import LaCAM
from cuarms.preflight import PreflightError, run_preflight
from cuarms.problem import Problem, ManipPrimitive, Stage
from cuarms.table import CollisionTable, apply_exchange_exemption, build_table
from prebuilt_test import _assert_same_search, _with_prebuilt
from toy import (
    agent_spec,
    expand_node as _expand,
    find_edge,
    line_with_siding,
    toy_fk,
    toy_config,
    trivial_modes,
)

# Handover op vocabulary: take <-> release <-> depart handshake.
OP_PRESENT, OP_TAKE, OP_RELEASE, OP_DEPART = 1, 2, 3, 4


def _trace_primitive(roadmap, entry, exit, op, exchange_ops=frozenset(), agent=0):
    trace = torch.stack([roadmap.nodes[entry], roadmap.nodes[exit]])
    return ManipPrimitive(
        agent=agent,
        op=op,
        entry_node=entry,
        exit_node=exit,
        q_trace=trace,
        min_duration=0.2,
        exchange_ops=exchange_ops,
    )


def _dwell_primitive(roadmap, anchor, op, exchange_ops=frozenset(), agent=0):
    return _trace_primitive(roadmap, anchor, anchor, op, exchange_ops, agent)


def _welded(cand):
    return any(isinstance(slot, Edge) for slot in cand.slots)


def _enumerate(spec, node, stage_idx, config):
    heuristic = SequenceHeuristic(spec)
    adjacency = valid_adjacency(spec, heuristic.edge_weights, mode=0)
    return enumerate_candidates(
        spec, heuristic, node, stage_idx, True, adjacency, adjacency,
        spec.validity.node[:, 0].tolist(), config.search,
        nominal_tick_seconds(spec, config), torch.Generator().manual_seed(0),
    )


def test_marks_none_when_no_exchange_ops():
    # Empty-default fast path: an ordinary manip stage (every existing
    # domain) yields None, not a list of Nones.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _dwell_primitive(roadmap, anchor=1, op=0)
    spec = agent_spec(
        roadmap, 0,
        [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))],
        config,
    )
    cands = _enumerate(spec, 1, 0, config)
    assert any(cand.manip is prim for cand in cands)
    assert exchange_marks(spec, 0, cands) is None


def test_marks_wait_padded_manip_and_welded_travel():
    # Rule (a): a Manip candidate is marked with its prim's (op, exchange_ops)
    # iff every other slot is a Wait. Any Edge slot — pre- or post-manip
    # welded travel — disqualifies, and pure waits of a NON-chained stage
    # stay unmarked (nothing pins the agent there).
    roadmap, _ = line_with_siding()
    take = _dwell_primitive(
        roadmap, anchor=1, op=OP_TAKE, exchange_ops=frozenset([OP_RELEASE])
    )
    spec = agent_spec(
        roadmap, 1,
        [Stage(goals=frozenset([1]), manip=take), Stage(goals=frozenset([3]))],
        toy_config(),
    )
    e01, e12 = find_edge(roadmap, 0, 1), find_edge(roadmap, 1, 2)
    padded = Candidate(slots=(Wait(1), Manip(take, 1)), end_node=1, end_h=0.0)
    sole = Candidate(slots=(Manip(take, 3),), end_node=1, end_h=0.0)
    pre_travel = Candidate(slots=(Edge(e01, 1), Manip(take, 1)), end_node=1, end_h=0.0)
    post_travel = Candidate(slots=(Manip(take, 1), Edge(e12, 2)), end_node=2, end_h=0.0)
    pure_wait = Candidate(slots=(Wait(1), Wait(1)), end_node=1, end_h=0.0)
    marks = exchange_marks(
        spec, 0, [padded, sole, pre_travel, post_travel, pure_wait]
    )
    mark = (OP_TAKE, frozenset([OP_RELEASE]))
    assert marks == [mark, mark, None, None, None]


def test_exchange_hold_realization_survives_selection():
    # Selection guarantee behind rule (a): when the successor stage's goal is
    # NOT the prim's exit, the beam welds post-manip travel into every kept
    # realization — exchange_hold_candidates must still land one Edge-free
    # Manip + Waits-at-exit realization in the slice (the only markable form,
    # the sole passage past a pinned counterpart).
    roadmap, _ = line_with_siding()
    config = toy_config()
    release = _trace_primitive(
        roadmap, entry=1, exit=2, op=OP_RELEASE,
        exchange_ops=frozenset([OP_TAKE, OP_DEPART]),
    )
    spec = agent_spec(
        roadmap, 1,
        [Stage(goals=frozenset([1]), manip=release), Stage(goals=frozenset([5]))],
        config,
    )
    cands = _enumerate(spec, 1, 0, config)
    hold = [c for c in cands if c.manip is release and not _welded(c)]
    assert hold and all(c.end_node == 2 for c in hold)
    marks = exchange_marks(spec, 0, cands)
    assert marks[cands.index(hold[0])] == (
        OP_RELEASE, frozenset([OP_TAKE, OP_DEPART])
    )
    # The guarantee itself: with only welded realizations selected, the
    # append produces exactly the Manip + Waits-at-exit form.
    stage = spec.stages[0]
    welded_only = [c for c in cands if c.manip is release and _welded(c)]
    appended = exchange_hold_candidates(
        spec, stage, 1, welded_only, None, roadmap.ticks_per_edge, 0.09,
        config.search.horizon,
    )
    assert len(appended) == 1 and appended[0].end_node == 2
    assert not _welded(appended[0])


def test_no_hold_realization_without_exchange_ops_or_off_entry():
    # Empty-exchange fast path (every existing domain) and the entry gate:
    # exchange_hold_candidates appends nothing for an ordinary prim, and
    # nothing for an exchange prim when the agent is not at its entry.
    roadmap, _ = line_with_siding()
    config = toy_config()
    ordinary = _trace_primitive(roadmap, entry=1, exit=2, op=0)
    release = _trace_primitive(
        roadmap, entry=1, exit=2, op=OP_RELEASE,
        exchange_ops=frozenset([OP_TAKE]),
    )
    ticks = roadmap.ticks_per_edge
    for prim, node in ((ordinary, 1), (release, 0)):
        stage = Stage(goals=frozenset([prim.entry_node]), manip=prim)
        spec = agent_spec(
            roadmap, node, [stage, Stage(goals=frozenset([5]))], config
        )
        assert exchange_hold_candidates(
            spec, stage, node, [], None, ticks, 0.09, config.search.horizon
        ) == []


def test_marks_pinned_pure_waits_of_a_chained_stage():
    # Rule (b): with the giver's CURRENT stage the chained release, pure-Wait
    # candidates of the pinned round carry (release, {take, depart}); the
    # stage's own Manip candidate goes through rule (a); welded post-manip
    # travel stays unmarked.
    roadmap, _ = line_with_siding()
    config = toy_config()
    release = _dwell_primitive(
        roadmap, anchor=1, op=OP_RELEASE,
        exchange_ops=frozenset([OP_TAKE, OP_DEPART]),
    )
    stages = [
        Stage(goals=frozenset([1]), manip=_dwell_primitive(roadmap, 1, OP_PRESENT)),
        Stage(goals=frozenset([1]), manip=release, chained=True),
        Stage(goals=frozenset([3])),
    ]
    spec = agent_spec(roadmap, 0, stages, config)
    e12 = find_edge(roadmap, 1, 2)
    pure_wait = Candidate(slots=(Wait(1), Wait(1)), end_node=1, end_h=0.0)
    manip = Candidate(slots=(Manip(release, 1), Wait(1)), end_node=1, end_h=0.0)
    post_travel = Candidate(slots=(Manip(release, 1), Edge(e12, 2)), end_node=2, end_h=0.0)
    marks = exchange_marks(spec, 1, [pure_wait, manip, post_travel])
    handshake = frozenset([OP_TAKE, OP_DEPART])
    assert marks == [(OP_RELEASE, handshake), (OP_RELEASE, handshake), None]


# test_marks_chained_stage_pinned_round_via_enumeration was deleted: rule (b)
# on hand-built candidates is test_marks_pinned_pure_waits_of_a_chained_stage,
# and marks over PRODUCTION-enumerated candidates gate the exact-mask oracle
# (test_exchange_exact_mask_oracle) on all four exchange-window states.


def test_marks_none_for_chained_stage_without_exchange_ops():
    # A chained stage alone grants nothing: with empty exchange_ops the
    # pinned round is unmarked (None fast path).
    roadmap, _ = line_with_siding()
    config = toy_config()
    stages = [
        Stage(goals=frozenset([1]), manip=_dwell_primitive(roadmap, 1, 0)),
        Stage(goals=frozenset([1]), manip=_dwell_primitive(roadmap, 1, 1), chained=True),
        Stage(goals=frozenset([3])),
    ]
    spec = agent_spec(roadmap, 0, stages, config)
    assert exchange_marks(spec, 1, _enumerate(spec, 1, 1, config)) is None


def test_marks_none_for_finished_agent():
    # Past the last stage there is no manip and no pin: pure waits unmarked.
    roadmap, _ = line_with_siding()
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([1]))], toy_config())
    pure_wait = Candidate(slots=(Wait(1), Wait(1)), end_node=1, end_h=0.0)
    assert exchange_marks(spec, 1, [pure_wait]) is None


def test_marks_assert_realizations_share_exchange_ops():
    # stage_grasps precedent: alternative realizations of one op must agree
    # on exchange_ops — the pure-Wait mark is otherwise ill-defined.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prims = (
        _dwell_primitive(roadmap, 1, OP_RELEASE, exchange_ops=frozenset([OP_TAKE])),
        _dwell_primitive(roadmap, 2, OP_RELEASE, exchange_ops=frozenset([OP_DEPART])),
    )
    stages = [
        Stage(goals=frozenset([1]), manip=_dwell_primitive(roadmap, 1, OP_PRESENT)),
        Stage(goals=frozenset([1, 2]), manips=prims, chained=True),
        Stage(goals=frozenset([3])),
    ]
    spec = agent_spec(roadmap, 0, stages, config)
    pure_wait = Candidate(slots=(Wait(1), Wait(1)), end_node=1, end_h=0.0)
    with pytest.raises(AssertionError, match="disagree on exchange_ops"):
        exchange_marks(spec, 1, [pure_wait])


# --- apply_exchange_exemption and the ensure_expanded threading ---


def test_apply_exemption_clears_only_mutual_pairs():
    # The mutual-handshake rule, symmetric writes, and the clear count.
    # Agent 0's candidate 1 belongs to a SECOND fabricated handover
    # (ops 5 <-> 6): its handshake against the first fails and never clears.
    table = CollisionTable([3, 2])
    table.set_blocked(torch.ones((2, 2, 3, 3), dtype=torch.bool))
    apply_exchange_exemption(table, [
        [(OP_TAKE, frozenset([OP_RELEASE])), (5, frozenset([6])), None],
        [(OP_RELEASE, frozenset([OP_TAKE, OP_DEPART])), None],
    ])
    assert not table.collides(0, 1, 0, 0) and not table.collides(1, 0, 0, 0)
    assert table.collides(0, 1, 1, 0)  # cross-handover: handshake fails
    assert table.collides(0, 1, 2, 0)  # unmarked candidate
    assert table.collides(0, 1, 0, 1)  # unmarked counterpart
    assert table.exchange_clears == 1


def test_apply_exemption_none_marks_are_a_no_op():
    table = CollisionTable([2, 2])
    table.set_blocked(torch.ones((2, 2, 2, 2), dtype=torch.bool))
    before = table.blocked.clone()
    apply_exchange_exemption(table, [None, None])
    apply_exchange_exemption(table, [[(OP_TAKE, frozenset([OP_RELEASE])), None], None])
    assert torch.equal(table.blocked, before)
    assert table.exchange_clears == 0


def _handover_problem(config, take_requires=frozenset([OP_PRESENT])):
    """Two agents exchanging at node 2 on one line: the receiver's take trace
    ENDS on the pinned giver (co-located spheres — the certified contact the
    raw table refuses), release retreats the giver to node 1, depart returns
    the receiver to node 3."""
    roadmap, _ = line_with_siding()
    present = _dwell_primitive(roadmap, 2, OP_PRESENT)
    release = _trace_primitive(
        roadmap, 2, 1, OP_RELEASE, frozenset([OP_TAKE, OP_DEPART])
    )
    take = _trace_primitive(roadmap, 3, 2, OP_TAKE, frozenset([OP_RELEASE]), agent=1)
    depart = _trace_primitive(roadmap, 2, 3, OP_DEPART, frozenset([OP_RELEASE]), agent=1)
    giver = agent_spec(roadmap, 0, [
        Stage(goals=frozenset([2]), manip=present),
        Stage(goals=frozenset([2]), manip=release, chained=True,
              requires=frozenset([OP_TAKE])),
        Stage(goals=frozenset([0])),
    ], config)
    receiver = agent_spec(roadmap, 5, [
        Stage(goals=frozenset([3]), manip=take, requires=take_requires),
        Stage(goals=frozenset([2]), manip=depart, chained=True,
              requires=frozenset([OP_RELEASE])),
        Stage(goals=frozenset([5])),
    ], config, agent=1)
    return Problem(
        agents=[giver, receiver], modes=trivial_modes(2, [3, 3]), config=config
    )


def _handover_lacam(prebuilt=False):
    config = _with_prebuilt(toy_config(), prebuilt)
    problem = _handover_problem(config)
    run_preflight(problem, toy_fk)
    return LaCAM(problem, config)


def _hand_marks(spec, stage_idx, cands):
    """Oracle-side mark derivation by slot inspection, independent of
    exchange_marks."""
    stage = spec.stages[stage_idx] if stage_idx < len(spec.stages) else None
    pinned = stage is not None and stage.chained and bool(stage.manips[0].exchange_ops)
    marks = []
    for cand in cands:
        if cand.manip is not None and cand.manip.exchange_ops and not _welded(cand):
            marks.append((cand.manip.op, cand.manip.exchange_ops))
        elif pinned and cand.is_pure_wait:
            marks.append((stage.op, stage.manips[0].exchange_ops))
        else:
            marks.append(None)
    return marks


def _reference_blocked(lacam, node):
    """build_table verdicts (no exemption) + the brute-force mutual clear."""
    problem = lacam.problem
    rounds, marks = [], []
    for agent in range(problem.num_agents):
        spec = problem.agents[agent]
        agent_round, _marks = lacam._agent_round(agent, node)
        rounds.append(gather_plan_spheres(spec, agent_round.spheres, agent_round.held))
        marks.append(_hand_marks(spec, node.stages[agent], agent_round.candidates))
    raw = build_table(rounds, lacam.config.table).blocked
    reference = raw.clone()
    clears = 0
    for i in range(len(marks)):
        for j in range(i + 1, len(marks)):
            for ca, mark_a in enumerate(marks[i]):
                for cb, mark_b in enumerate(marks[j]):
                    if mark_a is None or mark_b is None:
                        continue
                    if mark_b[0] in mark_a[1] and mark_a[0] in mark_b[1]:
                        reference[i, j, ca, cb] = False
                        reference[j, i, cb, ca] = False
                        clears += 1
    return raw, reference, clears


# Exchange-window round states as (config, stages): the giver presents while
# the receiver travels (no marks anywhere), the receiver approaches the pinned
# giver (welded travel), take executes onto the pinned giver, and the pinned
# wait-wait / release round at the certified contact.
WINDOW_STATES = {
    "present": ((2, 4), (0, 0)),
    "approach": ((2, 4), (1, 0)),
    "take": ((2, 3), (1, 0)),
    "exchange": ((2, 2), (1, 1)),
}


@pytest.mark.parametrize("prebuilt", [False, True])
def test_exchange_exact_mask_oracle(prebuilt):
    # Production blocked — through _agent_round's state-keyed mark cache and
    # the single ensure_expanded call site, on EITHER table path — equals the
    # reference exactly; unmarked rounds stay byte-identical to the raw table.
    lacam = _handover_lacam(prebuilt)
    for name, (config, stages) in WINDOW_STATES.items():
        node = _expand(lacam, config, stages)
        raw, reference, clears = _reference_blocked(lacam, node)
        table = node.round_state.table
        assert torch.equal(table.blocked, reference), name
        assert table.exchange_clears == clears, name
        if name in ("take", "exchange"):
            assert clears > 0, name  # the exemption fired for real
        else:
            assert clears == 0, name
            assert torch.equal(table.blocked, raw), name


def test_exchange_window_cells():
    # The named soundness cells on the built path; the
    # oracle test pins prebuilt == built.
    lacam = _handover_lacam()
    take = lacam.problem.agents[1].stages[0].manip
    release = lacam.problem.agents[0].stages[1].manip

    # Approach round: the pinned giver has ONLY pure waits; the receiver's
    # welded [Edge, Manip(take)] and plain travel onto node 2 stay BLOCKED.
    node = _expand(lacam, (2, 4), (1, 0))
    giver, receiver = node.round_state.candidates
    table = node.round_state.table
    assert all(cand.is_pure_wait for cand in giver)
    welded_take = [i for i, c in enumerate(receiver) if c.manip is take and _welded(c)]
    assert welded_take, "the approach round must weld travel into take"
    travel = [i for i, c in enumerate(receiver) if c.manip is None and c.end_node == 2]
    for i in welded_take + travel:
        assert table.collides(1, 0, i, 0)

    # Take round: wait-padded take (never welded here — the agent sits at the
    # entry and the successor stage is chained) clears against the pinned
    # giver; the raw table refuses the same cells.
    node = _expand(lacam, (2, 3), (1, 0))
    _, receiver = node.round_state.candidates
    table = node.round_state.table
    raw, _, _ = _reference_blocked(lacam, node)
    takes = [i for i, c in enumerate(receiver) if c.manip is take]
    assert takes
    for i in takes:
        assert not _welded(receiver[i])
        assert raw[1, 0, i, 0] and not table.collides(1, 0, i, 0)

    # Exchange round: the pinned wait-wait contact and the wait-padded
    # release clear; welded [Manip(release), Edge] stays blocked.
    node = _expand(lacam, (2, 2), (1, 1))
    giver, receiver = node.round_state.candidates
    table = node.round_state.table
    raw, _, _ = _reference_blocked(lacam, node)
    assert all(cand.is_pure_wait for cand in receiver)
    giver_wait = next(i for i, c in enumerate(giver) if c.is_pure_wait)
    assert raw[0, 1, giver_wait, 0] and not table.collides(0, 1, giver_wait, 0)
    releases = [i for i, c in enumerate(giver) if c.manip is release]
    padded = [i for i in releases if not _welded(giver[i])]
    welded_release = [i for i in releases if _welded(giver[i])]
    assert padded and welded_release
    for i in padded:
        assert raw[0, 1, i, 0] and not table.collides(0, 1, i, 0)
    for i in welded_release:
        assert table.collides(0, 1, i, 0)


def test_handover_solve_prebuilt_identity():
    # End-to-end: the search commits THROUGH the cleared contact cells, and
    # the built and prebuilt paths stay bit-identical on the same fixture.
    default, _ = _assert_same_search(
        lambda on: _handover_problem(_with_prebuilt(toy_config(), on))
    )
    assert default.stats.solved


# --- Preflight: the exchange-handshake static contract ---


def _prim(problem, agent, stage_idx):
    return problem.agents[agent].stages[stage_idx].manips[0]


def _c15_error(problem):
    """Exchange-handshake authoring violations fail preflight."""
    with pytest.raises(PreflightError) as info:
        run_preflight(problem, toy_fk)
    return str(info.value)


def test_c15_one_sided_listing_rejected():
    problem = _handover_problem(toy_config())
    _prim(problem, 0, 1).exchange_ops = frozenset([OP_DEPART])  # release drops take
    assert "op 3 does not list op 2 back" in _c15_error(problem)


def test_c15_same_agent_listing_rejected():
    # take <-> depart is mutual but both live on the receiver: the pinned
    # counterpart the certificate covered is always the OTHER arm.
    problem = _handover_problem(toy_config())
    _prim(problem, 1, 0).exchange_ops = frozenset([OP_DEPART])
    _prim(problem, 1, 1).exchange_ops = frozenset([OP_TAKE])
    _prim(problem, 0, 1).exchange_ops = frozenset()
    assert "both ops on agent 1" in _c15_error(problem)


def test_c15_pair_without_a_chained_side_rejected():
    # present <-> take is mutual and cross-agent, but neither stage is
    # chained: nothing pins either arm at the certified contact.
    problem = _handover_problem(toy_config())
    _prim(problem, 0, 0).exchange_ops = frozenset([OP_TAKE])
    _prim(problem, 1, 0).exchange_ops = frozenset([OP_PRESENT])
    _prim(problem, 0, 1).exchange_ops = frozenset()
    _prim(problem, 1, 1).exchange_ops = frozenset()
    assert "neither stage is chained" in _c15_error(problem)


def test_c15_missing_pin_producer_requires_rejected():
    # take must require present — the op whose completion pins the giver at
    # the certified config release's chained stage holds.
    problem = _handover_problem(toy_config(), take_requires=frozenset())
    assert "op 2 must require op 1, the pin producer of chained op 3" in _c15_error(problem)


def test_c15_chained_stage_must_require_a_counterpart():
    # release now certifies only against depart, so its chained stage's
    # requires ({take}) names no counterpart: nothing orders the exchange
    # before release's cleared candidates commit.
    problem = _handover_problem(toy_config())
    _prim(problem, 0, 1).exchange_ops = frozenset([OP_DEPART])
    _prim(problem, 1, 0).exchange_ops = frozenset()
    assert "op 3: chained exchange stage requires no counterpart op" in _c15_error(problem)


def test_c15_exchange_stage_rejects_multiple_realizations():
    problem = _handover_problem(toy_config())
    stage = problem.agents[0].stages[1]
    alternative = dataclasses.replace(stage.manips[0])
    problem.agents[0].stages = (
        problem.agents[0].stages[0],
        dataclasses.replace(stage, manip=None, manips=(stage.manips[0], alternative)),
        problem.agents[0].stages[2],
    )
    assert "multiple realizations" in _c15_error(problem)


def test_c15_exchange_realizations_cannot_disagree():
    problem = _handover_problem(toy_config())
    stage = problem.agents[0].stages[1]
    alternative = dataclasses.replace(stage.manips[0], exchange_ops=frozenset())
    problem.agents[0].stages = (
        problem.agents[0].stages[0],
        dataclasses.replace(stage, manip=None, manips=(stage.manips[0], alternative)),
        problem.agents[0].stages[2],
    )
    assert "disagree on exchange_ops" in _c15_error(problem)
