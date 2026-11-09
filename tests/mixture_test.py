# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Refiner mixtures on the shared loop (refine.algorithm '+'-expressions):
determinism under budget_iterations for both validated mixtures, with
ALTERNATING accepting refiners so every cross-refiner on_accept invalidation path
runs (a stale PairTableCache surfaces as cert=table_bug), plus the loud
NotImplementedError bail."""
import dataclasses
import json

import pytest

from cuarms.config import RefineConfig
from cuarms.problem import Problem, Stage
from cuarms.refine import run_refinement
from cuarms.segments import Hold, assemble_segments
from cuarms.solve import Result, SolveStats
from toy import (
    RADIUS,
    agent_spec,
    edge_seg,
    line_with_siding,
    min_separation,
    static_validity as _static_validity,
    toy_fk,
    toy_config,
    trivial_modes,
)

_TRACE_KEYS = ("i", "move", "proposed", "improving", "certified", "accepted",
               "cost", "robot", "kind", "skip", "cert", "mispredicted",
               "relaxed_rejected", "heuristic_rejected", "searched", "trialed")
_LANE_OF = {"shortcut": "edit", "sipp": "sipp", "rebuild": "rebuild"}


def _records(tmp_path, run_id):
    return [json.loads(line)
            for line in (tmp_path / f"{run_id}.jsonl").read_text().splitlines()]


def _iter_trace(records):
    return [tuple(r.get(key) for key in _TRACE_KEYS)
            for r in records if r.get("type") == "iter"]


def _assert_alternating(records, want_lanes, adjacent=True):
    accepts = [_LANE_OF[r["move"]] for r in records
               if r.get("type") == "iter" and r.get("accepted") == 1]
    assert set(accepts) == want_lanes, accepts
    if adjacent:
        assert accepts[0] != accepts[1], f"accepts never alternate: {accepts}"
    # A stale cross-refiner PairTableCache surfaces here (certification
    # rejecting table-safe rows) — the mixture's one tripwire today.
    assert not any(r.get("cert") == "table_bug" for r in records)


def _edit_sipp_plant(refine_config, weights=(1.0, 1.0)):
    """Asymmetric wins for BOTH refiners on line_with_siding: robot 0 dwells
    8 pointless ticks mid-path (an edit win: the prioritized shortcut slides
    the suffix over the pointless dwell); robot 1 makes a 4 <-> 5 round trip
    its goal (= its start, node 4) never needed — geometry only a wholesale
    sipp replan removes."""
    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=refine_config)
    config = dataclasses.replace(
        config, cost=dataclasses.replace(config.cost, weights=weights))
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([3]))], config),
        agent_spec(roadmap, 4, [Stage(goals=frozenset([4]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    horizon = 40
    r0 = [Hold(roadmap.nodes[0], 1, 0), edge(0, 1), edge(1, 2),
          Hold(roadmap.nodes[2], 8, 2), edge(2, 3),
          Hold(roadmap.nodes[3], horizon - 21, 3)]
    r1 = [Hold(roadmap.nodes[4], 24, 4), edge(4, 5), edge(5, 4),
          Hold(roadmap.nodes[4], horizon - 32, 4)]
    sequences = [r0, r1]
    plan = assemble_segments(problem, sequences)
    result = Result(rounds=[], plan=plan, stats=SolveStats(solved=True),
                      segments=sequences)
    return problem, result


def test_edit_sipp_mixture_alternates_and_is_deterministic(tmp_path):
    """Round-robin edit+sipp: both refiners accept (alternating), traces and
    final costs reproduce exactly, and no accept poisons the sipp refiner's
    tables (edit accepts carry the edited robot -> granular invalidation)."""
    traces, finals = [], []
    for run in range(2):
        # min_saving screens every geometric chord so the edit lane keeps
        # only timing candidates (dwell slides) — robot 1's round trip
        # stays a sipp-only win, as the plant intends.
        config = RefineConfig(budget_iterations=10, algorithm="edit+sipp",
                              seed=0, moves=("shortcut",), min_saving=1e9,
                              log_dir=str(tmp_path))
        problem, result = _edit_sipp_plant(config)
        refined, stats = run_refinement(problem, result, fk=toy_fk,
                                        validity=_static_validity(problem),
                                        run_id=f"es{run}", verbose=False)
        records = _records(tmp_path, f"es{run}")
        traces.append(_iter_trace(records))
        finals.append(stats.final_cost)
        assert stats.final_cost < stats.initial_cost
        assert stats.moves["sipp"].accepted >= 1
        assert stats.moves["shortcut"].accepted >= 1
        assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6
        # The edit lane lands several chord accepts before sipp's win
        # certifies — adjacency is not required, both lanes accepting is.
        _assert_alternating(records, {"edit", "sipp"}, adjacent=False)
    assert traces[0] == traces[1] and finals[0] == finals[1]


def test_unsupported_expression_bails_loudly():
    problem, result = _edit_sipp_plant(RefineConfig(budget_iterations=2))
    for expression in ("rebind", "sipp+rebind", "bogus"):
        problem.config = dataclasses.replace(
            problem.config,
            refine=dataclasses.replace(problem.config.refine,
                                       algorithm=expression))
        with pytest.raises(NotImplementedError, match="supported"):
            run_refinement(problem, result, verbose=False)


def test_peer_accept_invalidation_is_granular_per_robot():
    """SippRefiner.on_accept on a peer Step naming ONE robot (an edit accept)
    evicts exactly that robot's target-side tables — frozen path, pair rows
    keyed (*, robot), the csr memo — and leaves peers' frozen paths and all
    query-side rows alone; robot=None (a whole-plan step) still nukes every robot."""
    from cuarms.refine.loop import Step
    from cuarms.refine.sipp_refiner import SippRefiner

    config = RefineConfig(budget_iterations=4, algorithm="sipp", seed=0)
    problem, result = _edit_sipp_plant(config)
    refiner = SippRefiner(problem)

    def seed_cache():
        refiner.cache.frozen = {0: "F0", 1: "F1"}
        refiner.cache.pairs = {(0, 1): "K01", (1, 0): "K10"}
        refiner.cache.member_pairs = {0: "M0"}
        refiner.cache.own = {0: "O0", 1: "O1"}
        refiner.cache.csr = {0: "C0"}

    step = Step(problem=problem, sequences=[list(s) for s in result.segments],
                plan=result.plan, cost=1.0, robot=1)
    seed_cache()
    refiner.on_accept(None, step, own=False)
    assert refiner.cache.frozen == {0: "F0"}  # peer's frozen path survives
    assert refiner.cache.pairs == {(1, 0): "K10"}  # only target-side rows evicted
    assert refiner.cache.own == {0: "O0", 1: "O1"}  # query side untouched
    assert refiner.cache.member_pairs == {0: "M0"}
    assert refiner.cache.csr == {}  # global columns shifted

    whole_plan = Step(problem=problem, sequences=step.sequences, plan=result.plan,
                      cost=1.0, robot=None)
    seed_cache()
    refiner.on_accept(None, whole_plan, own=False)
    assert refiner.cache.frozen == {} and refiner.cache.pairs == {}
    assert refiner.cache.csr == {}


def test_edit_accept_step_carries_the_edited_robot():
    """A Step must name the edited robot when exactly one changed (so a peer
    sipp refiner invalidates one robot's tables, not all of them), and carry
    robot=None when a batch accept changed several."""
    import time

    from cuarms.refine.engine import EditRefiner
    from cuarms.refine.loop import EventLog, Incumbent, Loop
    from cuarms.refine.stats import RefineStats, plan_cost

    config = RefineConfig(budget_iterations=10, algorithm="edit", seed=0,
                          moves=("shortcut",))
    problem, result = _edit_sipp_plant(config)
    incumbent = Incumbent(problem=problem,
                          sequences=[list(s) for s in result.segments],
                          plan=result.plan, rounds=result.rounds,
                          solve_stats=result.stats,
                          cost=plan_cost(problem, result.plan), fk=toy_fk,
                          validity=_static_validity(problem))
    loop = Loop(config=config, stats=RefineStats(), log=EventLog(None),
                incumbent=incumbent, started=time.monotonic())
    refiner = EditRefiner(problem, toy_fk)
    step = None
    for _ in range(8):
        loop.iteration += 1
        res = refiner.step(loop)
        if res.step is not None:
            step = res.step
            break
    assert step is not None, "the planted shift win never landed"
    changed = [robot for robot in range(problem.num_agents)
               if step.sequences[robot] is not incumbent.sequences[robot]]
    if len(changed) == 1:
        assert changed == [step.robot]
    else:
        assert step.robot is None and len(changed) > 1


def test_scheduler_rotates_deterministically():
    from cuarms.refine.loop import Scheduler

    class _Stub:
        def __init__(self, name):
            self.name = name

        def exhausted(self, loop):
            return False

    rotation = Scheduler([_Stub("fast"), _Stub("slow")])
    assert [rotation.draw(None).name for _ in range(4)] == [
        "fast", "slow", "fast", "slow"]


def test_scheduler_parks_until_the_next_accept():
    """A refiner's exhausted step is scoped to the incumbent it saw: the
    scheduler parks it, a peer's accept revives it (run_refiners calls
    revive() on every accept), and the loop only exits exhausted when
    every refiner is parked."""
    from cuarms.refine.loop import Scheduler

    class _Stub:
        def __init__(self, name):
            self.name = name

        def exhausted(self, loop):
            return False

    dead, live = _Stub("dead"), _Stub("live")
    scheduler = Scheduler([dead, live])
    scheduler.park(dead)
    assert [scheduler.draw(None).name for _ in range(2)] == ["live", "live"]
    assert not scheduler.all_parked()
    scheduler.revive()  # what run_refiners does on an accepted step
    assert {scheduler.draw(None).name for _ in range(2)} == {"dead", "live"}
    scheduler.park(dead)
    scheduler.park(live)
    assert scheduler.all_parked() and scheduler.draw(None) is None
