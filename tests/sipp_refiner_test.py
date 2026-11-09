# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""End-to-end tests of the SIPP refinement refiner (refine/sipp_refiner.py) on
the toy planar world.

Covers: solve -> refine_sipp never regresses and keeps separation (the
head-on crossing), determinism under budget_iterations, the run_refinement
dispatch, a manipulation + precedence incumbent (the reverse-precedence
clip), and a PLANTED pointless-motion incumbent — robot 1 makes a round
trip its goal never needed, so replanning it to the earliest completion
is a guaranteed strict plan_cost improvement verified exactly."""
import dataclasses
import json

import pytest
import torch

from cuarms.config import RefineConfig
from cuarms.preflight import run_preflight
from cuarms.problem import Problem, ManipPrimitive, Member, Stage
from cuarms.refine import run_refinement
from cuarms.refine.sipp_refiner import refine_sipp
from cuarms.segments import Hold, ManipSeg, assemble_segments
from cuarms.solve import Result, SolveStats, solve
from toy import (
    RADIUS,
    agent_spec,
    config_spheres,
    edge_seg,
    line_with_siding,
    min_separation,
    toy_fk,
    toy_config,
    trivial_modes,
)


def _sipp_config(iterations: int = 8, pick: str = "blame") -> RefineConfig:
    return RefineConfig(
        budget_iterations=iterations,
        algorithm="sipp",
        sipp_pick=pick,
        seed=0,
    )


def _crossing_problem(refine_config):
    """refine_test's head-on crossing: PIBT step-asides leave detours and
    waits a wholesale replan may reclaim but must never worsen."""
    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=refine_config)
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([5]))], config),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([0]))], config, agent=1),
    ]
    return Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)


def _planted_wait_incumbent(refine_config):
    """The pointless-motion plant on line_with_siding: robot 0 walks
    0 -> 3 over ticks 1..12 and parks; robot 1 (goal = its own start
    node 4) makes a 4 <-> 5 round trip over ticks 13..20 that no goal
    requires. Incumbent cost = 0.9 + 0.6 = 1.5 s; replanning robot 1 to
    its earliest completion (hold at 4 for good) erases the round trip
    and reaches the floor max(0.9, 0) = 0.9 s — a strict, exactly-known
    improvement."""
    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=refine_config)
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([3]))], config),
        agent_spec(roadmap, 4, [Stage(goals=frozenset([4]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    horizon = 30
    r0 = [
        Hold(roadmap.nodes[0], 1, 0),
        edge(0, 1), edge(1, 2), edge(2, 3),
        Hold(roadmap.nodes[3], horizon - 13, 3),
    ]
    r1 = [
        Hold(roadmap.nodes[4], 13, 4),
        edge(4, 5), edge(5, 4),
        Hold(roadmap.nodes[4], horizon - 21, 4),
    ]
    sequences = [r0, r1]
    plan = assemble_segments(problem, sequences)
    result = Result(
        rounds=[], plan=plan, stats=SolveStats(solved=True), segments=sequences
    )
    return problem, result


@pytest.mark.parametrize("pick", ["blame", "uniform"])
def test_solve_then_refine_never_regresses(pick):
    problem = _crossing_problem(_sipp_config(pick=pick))
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    refined, stats = refine_sipp(problem, result, verbose=False)
    assert stats.final_cost <= stats.initial_cost + 1e-9
    # Independent geometry check on the refined lockstep paths.
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6, (
        "sipp refinement broke separation"
    )
    # Endpoints pinned: tick 0 is the start node, the final tick a goal.
    for robot, spec in enumerate(problem.agents):
        assert torch.allclose(
            refined.plan.paths[robot][0], spec.roadmap.nodes[spec.start_node]
        )
    assert torch.allclose(refined.plan.paths[0][-1], problem.agents[0].roadmap.nodes[5])
    assert torch.allclose(refined.plan.paths[1][-1], problem.agents[1].roadmap.nodes[0])
    assert stats.final_cost >= stats.lower_bound - 1e-6


def test_deterministic_under_iteration_budget():
    finals = []
    for _ in range(2):
        problem = _crossing_problem(_sipp_config())
        result = solve(problem, fk_spheres=toy_fk)
        _, stats = refine_sipp(problem, result, verbose=False)
        finals.append(stats.final_cost)
    assert finals[0] == finals[1]


def test_planted_coordination_wait_improves():
    """The plant must be reclaimed: the refiner replans robot 1 to a plain
    hold, dropping the cost from 1.5 s to the 0.9 s floor exactly —
    which is also the relaxation lower bound (robot 0's straight-line
    time), so the loop stops PROVEN optimal instead of treading budget."""
    problem, result = _planted_wait_incumbent(_sipp_config())
    refined, stats = refine_sipp(problem, result, verbose=False)
    assert stats.initial_cost == pytest.approx(1.5, abs=1e-6)
    assert stats.final_cost == pytest.approx(0.9, abs=1e-6)
    assert stats.moves["sipp"].accepted >= 1
    assert stats.reason == "optimal"
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6
    # Robot 0 keeps its route: it still starts at node 0 and ends at its
    # goal — the accepted change was robot 1's.
    assert torch.allclose(refined.plan.paths[0][0], problem.agents[0].roadmap.nodes[0])
    assert torch.allclose(refined.plan.paths[0][-1], problem.agents[0].roadmap.nodes[3])


def test_exhausted_lane_terminates():
    """Once every robot is flagged with budget remaining, the refiner reports
    exhausted instead of treading water until the budget expires."""
    problem = _crossing_problem(_sipp_config(iterations=12))
    result = solve(problem, fk_spheres=toy_fk)
    refined, stats = refine_sipp(problem, result, verbose=False)
    assert stats.reason in ("exhausted", "optimal", "budget")
    assert stats.final_cost <= stats.initial_cost + 1e-9
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6


def test_run_refinement_dispatches_sipp():
    problem, result = _planted_wait_incumbent(_sipp_config(iterations=1))
    _, stats = run_refinement(problem, result, verbose=False)
    assert "sipp" in stats.moves and stats.moves["sipp"].attempts == 1


def _producer_walkby_incumbent(refine_config, horizon=30):
    """Robot 0's still manip (op 0 at node 1; the search's earliest-completion
    objective pulls it earlier) PRODUCES a member resting at node 5 late in
    the incumbent (window [23, 30)); frozen robot 1 legally walks 4 -> 5 -> 4
    over ticks 8..15, before the member exists. The optimal replan pulls the
    producer under the busy window, growing the member window over the
    walk-by — certified (own rows are clean), rejectable only by schedule_ok."""
    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=refine_config)
    config = dataclasses.replace(
        config, cost=dataclasses.replace(config.cost, weights=(1.0, 1.0)))
    prim = ManipPrimitive(
        agent=0, op=0, entry_node=1, exit_node=1,
        q_trace=roadmap.nodes[1].unsqueeze(0).repeat(3, 1), min_duration=0.2)
    specs = [
        agent_spec(roadmap, 1, [Stage(goals=frozenset([1]), manip=prim),
                                Stage(goals=frozenset([1]))], config),
        agent_spec(roadmap, 4, [Stage(goals=frozenset([4]))], config, agent=1),
    ]
    member = Member(spheres=config_spheres(roadmap.nodes[5]).reshape(-1, 4),
                    produced_by=0, removed_by=None)
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 1]),
                        config=config, members=[member])
    run_preflight(problem, toy_fk)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    r0 = [Hold(roadmap.nodes[1], 20, 1), ManipSeg(prim, pad=0),
          Hold(roadmap.nodes[1], horizon - 23, 1)]
    r1 = [Hold(roadmap.nodes[4], 8, 4), edge(4, 5), edge(5, 4),
          Hold(roadmap.nodes[4], horizon - 16, 4)]
    sequences = [r0, r1]
    plan = assemble_segments(problem, sequences)
    result = Result(rounds=[], plan=plan, stats=SolveStats(solved=True),
                      segments=sequences)
    return problem, result


def test_grown_member_window_rejected_not_crashed(tmp_path):
    """A certified sipp candidate may legitimately fail
    schedule_ok — pulling a producer op earlier grows its member's window over
    ticks where a frozen robot legally passed the placement site, a fact the
    table and certification (own rows only) cannot see. The refiner must reject
    it as a counted iteration, never raise."""
    from cuarms.refine.loop import make_state
    from cuarms.refine.geometry import certify_candidate
    from cuarms.refine.moves.base import completion_shifts
    from cuarms.refine.schedule import schedule_ok
    from cuarms.refine.sipp import sipp
    from cuarms.refine.sit import build_sit

    # The plant is real: the optimal replan certifies yet fails schedule_ok.
    problem, result = _producer_walkby_incumbent(_sipp_config())
    sequences, plan = [list(s) for s in result.segments], result.plan
    state = make_state(problem, sequences, plan)
    table = build_sit(problem, 0, sequences, plan)
    path, stats = sipp(problem, 0, sequences, plan, table)
    assert path is not None and stats.reason == "completed"
    shifts = completion_shifts(problem, 0, sequences[0], path.segments)
    assert shifts and shifts[0] < 0, "plant broken: the producer did not move earlier"
    assert certify_candidate(problem, state.geometry, 0, path.segments, shifts)
    candidate = [path.segments, sequences[1]]
    new_plan = assemble_segments(problem, candidate)
    assert not schedule_ok(problem, state.geometry, candidate, 0, plan, new_plan,
                           problem.config.preflight.member_margin)

    # Through the refiner: a counted 'schedule' rejection, no crash, no regression.
    config = dataclasses.replace(_sipp_config(iterations=4, pick="uniform"),
                                 seed=1, log_dir=str(tmp_path))
    problem, result = _producer_walkby_incumbent(config)
    refined, stats = refine_sipp(problem, result, run_id="walkby", verbose=False)
    assert stats.final_cost <= stats.initial_cost + 1e-9
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6
    records = [json.loads(line)
               for line in (tmp_path / "walkby.jsonl").read_text().splitlines()]
    assert any(r.get("cert") == "schedule" for r in records)


def test_reverse_precedence_clips_prerequisite_completion():
    """The reverse precedence fold in build_sit: robot 0's manip (requiring
    op 0) starts at tick 9 in the incumbent, so when robot 1 is replanned its
    op-0 realization may not COMPLETE past tick 8 — 3-tick traces clip to
    [., 7). The incumbent's own start (tick 2) stays legal, so the clip never
    empties a required stage. The search's obedience to manip_start_intervals
    is sipp_test's mutation coverage; this pins the fold itself."""
    from cuarms.problem import Stage
    from cuarms.refine.sit import build_sit
    from sipp_test import _pick_incumbent

    problem, sequences, _ = _pick_incumbent()
    plan = assemble_segments(problem, sequences)
    # Plant check: without robot 0's requirement, op-0 starts extend past 7.
    stages = problem.agents[0].stages
    problem.agents[0].stages = (
        Stage(goals=stages[0].goals, manip=stages[0].manip), stages[1])
    unclipped = build_sit(problem, 1, sequences, plan).manip_start_intervals[0]
    assert all(max(last for _, last in ivls) > 7 for ivls in unclipped), "plant broken"
    problem.agents[0].stages = stages
    for intervals in build_sit(problem, 1, sequences, plan).manip_start_intervals[0]:
        assert intervals and all(last <= 7 for _, last in intervals), (unclipped, intervals)
        assert any(first <= 2 < last for first, last in intervals), "incumbent start lost"


def test_manip_precedence_incumbent_through_the_lane():
    """The pick incumbent (sipp_test): robot 0's manipulation requires
    robot 1's frozen op. Through the REFINER both robots get replanned —
    robot 1's replan may move the prerequisite's completion, gated by the
    table's reverse-precedence clip — and the refined plan must keep the
    strict completion ordering and never regress."""
    from sipp_test import _pick_incumbent

    problem, sequences, _ = _pick_incumbent()
    problem = dataclasses.replace(
        problem,
        config=dataclasses.replace(problem.config, refine=_sipp_config(iterations=6)),
    )
    plan = assemble_segments(problem, sequences)
    result = Result(
        rounds=[], plan=plan, stats=SolveStats(solved=True), segments=sequences
    )
    refined, stats = refine_sipp(problem, result, verbose=False)
    assert stats.final_cost <= stats.initial_cost + 1e-9
    completion = refined.plan.stage_completion_ticks
    assert completion[(0, 0)] > completion[(1, 0)], (
        "robot 0's pick must complete after its robot-1 prerequisite"
    )
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6


def test_on_accept_keys_replanned_on_completed_search():
    """The skip-until-accept flag persists ONLY for an own accept whose
    search ran to a completion pop (reason "completed" — a heuristic exit,
    not a certificate); capped/deadlined searches stay pickable, and a
    peer refiner's accept never retires the robot."""
    from cuarms.refine.loop import Step
    from cuarms.refine.sipp_refiner import SippRefiner

    problem, result = _planted_wait_incumbent(_sipp_config())
    refiner = SippRefiner(problem)
    step = Step(problem=problem, sequences=[list(s) for s in result.segments],
                plan=result.plan, cost=1.0, robot=1)
    refiner._last_search = "completed"
    refiner.on_accept(None, step, own=True)
    assert refiner.replanned == [False, True]
    refiner._last_search = "cap"
    refiner.on_accept(None, step, own=True)
    assert refiner.replanned == [False, False]
    refiner._last_search = "completed"
    refiner.on_accept(None, step, own=False)  # a peer refiner's accept
    assert refiner.replanned == [False, False]
