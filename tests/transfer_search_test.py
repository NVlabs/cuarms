# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""End-to-end toy handover through the exchange exemption.

The giver picks at node 1, carries to node 2, and presents; the receiver's
take lands ON the pinned giver (the certified contact the raw table refuses),
the chained release retreats the giver to node 1, and the chained depart
returns the receiver to node 3 with the object. Ownership lives in the mode
map: the giver holds op_pick from pick to take's completion, the receiver
holds op_take after — the transfer flip of a handover's mode replay. Asserts: the search solves, the event stream orders present <
attach(take) < detach(release) < depart, both arms stay pinned across the
exchange window, retiming keeps attach strictly before detach, the held range holds on
the release primitive, the exemption clears exactly the oracle's certified
pairs on this fixture, and the no-exemption / one-sided variants fail loudly
(deadlock).
"""
import pytest
import torch

from cuarms.lacam import LaCAM
from cuarms.preflight import PreflightError, run_preflight
from cuarms.problem import Event, Problem, ManipPrimitive, ModeMap, Stage
from cuarms.retime import retime
from cuarms.segments import ManipSeg, sequence_boundaries
from cuarms.solve import solve
from exchange_test import (
    OP_DEPART,
    OP_PRESENT,
    OP_RELEASE,
    OP_TAKE,
    _reference_blocked,
)
from toy import (
    add_held_pool,
    agent_spec,
    expand_node as _expand,
    held_grasp,
    line_with_siding,
    toy_fk,
    toy_config,
)

OP_PICK = 0
CONTACT_NODE = 2  # both arms meet here for the exchange


def _prim(roadmap, agent, op, trace_nodes, *, events=(), held_range,
          exchange_ops=frozenset(), min_duration=0.2):
    pose, spheres = held_grasp()
    return ManipPrimitive(
        agent=agent,
        op=op,
        entry_node=trace_nodes[0],
        exit_node=trace_nodes[-1],
        q_trace=torch.stack([roadmap.nodes[node] for node in trace_nodes]),
        min_duration=min_duration,
        events=tuple(events),
        held_spheres=spheres,
        grasp_pose=pose,
        held_range=held_range,
        exchange_ops=exchange_ops,
    )


def handover_problem(config, exchange="mutual"):
    """The toy handover. `exchange` selects the handshake variant: "mutual"
    (take <-> release <-> depart), "none" (no listings — the pinned contact
    deadlocks the raw table), or "one_sided" (take drops its listing — the
    exchange-handshake authoring bug)."""
    roadmap, _ = line_with_siding()
    mutual = exchange == "mutual"
    listed = exchange != "none"
    pick = _prim(roadmap, 0, OP_PICK, [1, 1, 1],
                 events=[Event(1, "attach")], held_range=(1, 3))
    present = _prim(roadmap, 0, OP_PRESENT, [2, 2], held_range=(0, 2))
    release = _prim(
        roadmap, 0, OP_RELEASE, [2, 2, 1],
        events=[Event(1, "detach")], held_range=(0, 1),
        exchange_ops=frozenset([OP_TAKE, OP_DEPART]) if listed else frozenset(),
    )
    # take = approach + close: attach on arrival, then a settle tick whose
    # dwell floor (min_duration > the 0.3s approach) keeps wall time between
    # attach and the giver's detach under retiming.
    take = _prim(
        roadmap, 1, OP_TAKE, [3, 2, 2],
        events=[Event(1, "attach")], held_range=(1, 3),
        exchange_ops=frozenset([OP_RELEASE]) if mutual else frozenset(),
        min_duration=1.0,
    )
    depart = _prim(
        roadmap, 1, OP_DEPART, [2, 3], held_range=(0, 2),
        exchange_ops=frozenset([OP_RELEASE]) if listed else frozenset(),
    )
    giver = agent_spec(roadmap, 0, [
        Stage(goals=frozenset([1]), manip=pick),
        Stage(goals=frozenset([2]), manip=present),
        Stage(goals=frozenset([2]), manip=release, chained=True,
              requires=frozenset([OP_TAKE])),
        Stage(goals=frozenset([0])),
    ], config, num_modes=3)
    receiver = agent_spec(roadmap, 5, [
        Stage(goals=frozenset([3]), manip=take, requires=frozenset([OP_PRESENT])),
        Stage(goals=frozenset([2]), manip=depart, chained=True,
              requires=frozenset([OP_RELEASE])),
        Stage(goals=frozenset([5])),
    ], config, num_modes=3, agent=1)
    add_held_pool(giver, OP_PICK)
    add_held_pool(receiver, OP_TAKE)
    # Ownership flips at take's completion (receiver stage >= 1): giver holds
    # op_pick from pick's completion until then, receiver op_take after.
    modes = ModeMap(
        num_modes=3,
        mode_of_stages={
            (g, r): 2 if r >= 1 else (1 if g >= 1 else 0)
            for g in range(5) for r in range(4)
        },
        held={(0, 1): OP_PICK, (1, 2): OP_TAKE},
    )
    return Problem(agents=[giver, receiver], modes=modes, config=config)


@pytest.fixture(scope="module")
def solved():
    config = toy_config()
    problem = handover_problem(config)
    return problem, solve(problem, toy_fk, verbose=False)


def _manip_start(problem, result, agent, prim):
    """Global first tick of the primitive's ManipSeg in the assembled plan."""
    bounds = sequence_boundaries(problem, agent, result.segments[agent])
    starts = [
        first for segment, first in zip(result.segments[agent], bounds)
        if isinstance(segment, ManipSeg) and segment.prim is prim
    ]
    assert len(starts) == 1, "the primitive must execute exactly once"
    return starts[0]


def _event_tick(plan, agent, kind):
    ticks = [t for t, a, event in plan.events if a == agent and event.kind == kind]
    assert len(ticks) == 1, f"agent {agent} must emit exactly one {kind}"
    return ticks[0]


# test_search_completes was deleted: every consumer of the module-scoped
# `solved` fixture (test_completion_order first) fails loudly on an unsolved
# result — the smoke assert pinned nothing extra.


def test_completion_order(solved):
    # present < attach(take) < detach(release) < depart-start: the triple
    # edge's temporal footprint in the assembled tick frame.
    problem, result = solved
    plan = result.plan
    present_done = plan.stage_completion_ticks[(0, 1)]
    attach = _event_tick(plan, agent=1, kind="attach")
    detach = _event_tick(plan, agent=0, kind="detach")
    depart_start = _manip_start(
        problem, result, 1, problem.agents[1].stages[1].manip
    )
    assert present_done < attach < detach < depart_start


def test_exchange_pins_both_arms(solved):
    # The giver holds present's exit from present's completion through
    # release's first tick; the receiver holds take's exit through depart's
    # first tick — the chained-stage pins the exemption's soundness leans on.
    problem, result = solved
    plan = result.plan
    contact = problem.agents[0].roadmap.nodes[CONTACT_NODE]
    present_done = plan.stage_completion_ticks[(0, 1)]
    release_start = _manip_start(
        problem, result, 0, problem.agents[0].stages[2].manip
    )
    assert present_done < release_start
    assert (plan.paths[0][present_done:release_start + 1] == contact).all()
    take_done = plan.stage_completion_ticks[(1, 0)]
    depart_start = _manip_start(
        problem, result, 1, problem.agents[1].stages[1].manip
    )
    assert take_done < depart_start
    assert (plan.paths[1][take_done:depart_start + 1] == contact).all()


def test_retimed_attach_strictly_before_detach(solved):
    # The retimed emit orders the ownership events: take's dwell floor keeps
    # wall time between attach and detach even where still ticks compress.
    problem, result = solved
    plan = result.plan
    retimed = retime(plan, [spec.cost for spec in problem.agents], dt=0.05)
    attach = _event_tick(plan, agent=1, kind="attach")
    detach = _event_tick(plan, agent=0, kind="detach")
    assert float(retimed.tick_time[attach]) < float(retimed.tick_time[detach])


def test_release_satisfies_c9(solved):
    # held_range = (0, detach) with detach >= 1: the payload stays in the
    # swept certificate through the detach, behind a >=1-tick contact dwell.
    problem, _ = solved
    release = problem.agents[0].stages[2].manip
    detach = next(e.tick for e in release.events if e.kind == "detach")
    assert detach >= 1
    assert release.held_range == (0, detach)


def test_ownership_flips_in_modes(solved):
    # Mode of the pinned pre-take tuple holds op_pick on the giver; take's
    # completion hands op_take to the receiver and empties the giver.
    problem, _ = solved
    modes = problem.modes
    pinned = modes.mode_of((2, 0))
    exchanged = modes.mode_of((2, 1))
    assert modes.held_op(0, pinned) == OP_PICK
    assert modes.held_op(1, pinned) is None
    assert modes.held_op(0, exchanged) is None
    assert modes.held_op(1, exchanged) == OP_TAKE


def test_exchange_round_clears_exactly_the_certified_pairs():
    # The pinned wait-wait round at the contact, on the held-object fixture:
    # production blocked == build_table + the brute-force mutual rule, the
    # clear count matches, and the raw table refuses the contact the
    # exemption clears.
    config = toy_config()
    problem = handover_problem(config)
    run_preflight(problem, toy_fk)
    lacam = LaCAM(problem, config)
    node = _expand(lacam, (CONTACT_NODE, CONTACT_NODE), (2, 1))
    raw, reference, clears = _reference_blocked(lacam, node)
    table = node.round_state.table
    assert torch.equal(table.blocked, reference)
    assert table.exchange_clears == clears and clears > 0
    giver, receiver = node.round_state.candidates
    giver_wait = next(i for i, c in enumerate(giver) if c.is_pure_wait)
    receiver_wait = next(i for i, c in enumerate(receiver) if c.is_pure_wait)
    assert raw[0, 1, giver_wait, receiver_wait]
    assert not table.collides(0, 1, giver_wait, receiver_wait)


def test_missing_exemption_deadlocks():
    # Same geometry, no exchange_ops: take's trace always ends on the pinned
    # giver, nothing clears the contact, and the circular wait (release
    # requires take, take needs the contact) starves the search.
    config = toy_config(time_limit=2.0)
    problem = handover_problem(config, exchange="none")
    result = solve(problem, toy_fk, verbose=False)
    assert not result.stats.solved


def test_one_sided_handshake_fails_loudly():
    # take drops its listing while release still lists take: preflight rejects the
    # authoring bug at preflight, before any search runs.
    problem = handover_problem(toy_config(), exchange="one_sided")
    with pytest.raises(PreflightError) as info:
        solve(problem, toy_fk, verbose=False)
    assert "does not list" in str(info.value)
