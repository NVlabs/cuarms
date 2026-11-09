# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""refine.algorithm "batched": the population shortcutter on the toy problems."""
import dataclasses

import pytest
import torch

from cuarms.config import RefineConfig
from cuarms.cost import CostModel
from cuarms.problem import Member
from cuarms.refine import iter_refinement, plan_cost, run_refinement
from cuarms.refine.batched import BatchedRefiner
from cuarms.refine.loop import Incumbent
from cuarms.refine.score import time_maxima
from cuarms.retime import TickPlan, plan_seconds
from cuarms.segments import Free, assemble_segments
from cuarms.solve import SolveStats, solve
from cuarms.spheres import swept_envelope
from refine_test import _arch_problem, _callbacks, _crossing_problem
from toy import RADIUS, config_spheres, min_separation, toy_fk


def _batched_config():
    return RefineConfig(algorithm="batched", budget_iterations=10, seed=0, min_saving=1e-4)


def _with_weights(problem, weights):
    """The problem under other cost weights, its agents' cost models sharing the config's."""
    cost = dataclasses.replace(problem.config.cost, weights=weights)
    agents = [dataclasses.replace(spec, cost=CostModel(cost, spec.cost.velocity_limits, spec.cost.distance_fn))
              for spec in problem.agents]
    return dataclasses.replace(problem, agents=agents, config=dataclasses.replace(problem.config, cost=cost))


def _seeded(problem, sequences, plan):
    """A batched refiner seeded with the plan of `sequences`."""
    refiner = BatchedRefiner(problem, *_callbacks(problem))
    refiner._seed(Incumbent(problem=problem, sequences=sequences, plan=plan, rounds=[], solve_stats=SolveStats(),
                            cost=plan_cost(problem, plan), needs_times=False))
    return refiner


def _tick_times(refiner):
    """Each plan's tick times [K, T-1] and, without each robot, [N, K, T-1] (as a round has them)."""
    times = refiner.model.segment_time(refiner.paths[:, :, :-1], refiner.paths[:, :, 1:])
    base, _, others = time_maxima(times.transpose(0, 1))
    return base, others


def _polyline(points, ticks):
    """`ticks` configs evenly spaced along the polyline through `points`."""
    points = torch.tensor(points)
    lengths = (points[1:] - points[:-1]).norm(dim=-1)
    cumulative = torch.cat([torch.zeros(1), lengths.cumsum(0)])
    at = torch.linspace(0.0, float(cumulative[-1]), ticks)
    leg = (torch.searchsorted(cumulative, at, right=True) - 1).clamp(max=lengths.numel() - 1)
    alpha = ((at - cumulative[leg]) / lengths[leg]).unsqueeze(1)
    return points[leg] + alpha * (points[leg + 1] - points[leg])


def test_run_refinement_dispatches_batched():
    """run_refinement (the CLI's and postprocess's path) runs the batched refiner, which reclaims
    the planted detour under the arch."""
    problem, roadmap = _arch_problem(_batched_config())
    result = solve(problem, fk_spheres=toy_fk)
    fk, validity = _callbacks(problem)
    refined, stats = run_refinement(problem, result, fk=fk, validity=validity, verbose=False)
    assert stats.moves["batched"].accepted >= 1
    assert plan_cost(problem, refined.plan) < plan_cost(problem, result.plan) - 0.05
    assert torch.allclose(refined.plan.paths[0][0], roadmap.nodes[0])
    assert torch.allclose(refined.plan.paths[0][-1], roadmap.nodes[5])


def test_batched_keeps_clear_of_resting_objects():
    """A resting object on the line under the arch, where the shortcut runs without it: every
    plan keeps clear of it."""
    center, radius = torch.tensor([0.75, 0.0]), 0.03
    for members in ([], [Member(spheres=torch.tensor([[0.75, 0.0, 0.0, radius]]))]):
        problem, _ = _arch_problem(_batched_config())
        problem = dataclasses.replace(problem, members=members)
        result = solve(problem, fk_spheres=toy_fk)
        steps = list(iter_refinement(problem, result, *_callbacks(problem)))
        assert steps
        clearance = min(float((step.plan.paths[0] - center).norm(dim=-1).min()) for step in steps)
        assert (clearance >= RADIUS + radius) == bool(members)


def test_batched_crossing_improves_and_keeps_separation():
    problem, _ = _crossing_problem(_batched_config())
    result = solve(problem, fk_spheres=toy_fk)
    steps = list(iter_refinement(problem, result, *_callbacks(problem)))
    costs = [plan_cost(problem, result.plan)] + [plan_cost(problem, step.plan) for step in steps]
    assert len(costs) > 1 and all(after < before for before, after in zip(costs, costs[1:]))
    for step in steps:
        assert min_separation(step.plan.paths) >= 2 * RADIUS - 1e-6
        for robot, path in enumerate(step.plan.paths):
            assert torch.equal(path[0], result.plan.paths[robot][0])
            assert torch.equal(path[-1], result.plan.paths[robot][-1])


def test_batched_segments_spell_the_plan():
    """A plan's segments expand to exactly its rows (TPG schedules from the segments), also when
    a chord moved a robot inside its start hold: the hold covers only still ticks."""
    problem, _ = _crossing_problem(_batched_config())
    result = solve(problem, fk_spheres=toy_fk)
    # Both robots wait three more ticks at their starts; robot 0 then leaves one tick early.
    segments = [[dataclasses.replace(sequence[0], ticks=sequence[0].ticks + 3), *sequence[1:]]
                for sequence in result.segments]
    refiner = _seeded(problem, segments, assemble_segments(problem, segments))
    refiner.paths[0, 0, 3] = refiner.paths[0, 0, 4]
    plan = assemble_segments(problem, refiner._sequences(0))
    assert all(torch.equal(path, rows) for path, rows in zip(plan.paths, refiner.paths[0].cpu()))


def test_batched_is_deterministic():
    finals = []
    for _ in range(2):
        problem, _ = _crossing_problem(_batched_config())
        result = solve(problem, fk_spheres=toy_fk)
        finals.append(list(iter_refinement(problem, result, *_callbacks(problem)))[-1].plan.paths)
    assert all(torch.equal(a, b) for a, b in zip(*finals))


@pytest.mark.parametrize("weights", [(1.0, 0.0, 0.0), (1.0, 0.0, 0.25), (0.01, 0.0, 1.0), (1.0, 1.0, 0.1),
                                     (0.1, 1.0, 0.0)])
def test_batched_gain_matches_plan_cost(weights):
    """THE pricing contract: each candidate's gain is the exact plan-cost drop of splicing it
    alone, under every weighting (the default (1, 1, 0.1) included): a window moves the
    completions it reaches, which the sum of completions charges robot by robot."""
    problem, _ = _crossing_problem(_batched_config())
    problem = _with_weights(problem, weights)
    result = solve(problem, fk_spheres=toy_fk)
    refiner = _seeded(problem, [list(sequence) for sequence in result.segments], result.plan)
    base, others = _tick_times(refiner)
    candidates = refiner._propose(others)
    _, spheres = refiner._scene_ok(candidates)
    gain = refiner._gain(candidates, base, others)
    models = [spec.cost for spec in problem.agents]
    before, (makespan, soc) = plan_cost(problem, result.plan), plan_seconds(result.plan, models)
    kinds, soc_apart = set(), False
    for i in (candidates.plan == 0).nonzero().squeeze(1).tolist():
        saved = refiner.paths[0].clone(), refiner.spheres[0].clone(), int(refiner.lengths[0])
        refiner._apply(candidates, spheres, 0, [i])
        plan = TickPlan(paths=list(refiner.paths[0, :, : int(refiner.lengths[0])]))
        assert float(gain[i]) == pytest.approx(before - plan_cost(problem, plan), abs=1e-5)
        new_makespan, new_soc = plan_seconds(plan, models)
        soc_apart |= abs((soc - new_soc) - (makespan - new_makespan)) > 1e-3
        refiner.paths[0], refiner.spheres[0], refiner.lengths[0] = saved
        kinds.add(int(candidates.robot[i]) < 0)
    assert kinds == {False, True}  # single-robot chords and composites both priced
    assert soc_apart  # some candidates change the sum of completions apart from the makespan


def test_batched_drops_single_chords_that_collide_together():
    """Robot 0 crosses left to right over a high apex; robot 1 waits, then goes bottom to top
    around the west. Each one's straight chord over the plan clears the other's incumbent, but
    the two chords meet at the origin: spliced together, both are dropped and the plan stays."""
    problem, _ = _crossing_problem(_batched_config())
    ticks = 81
    paths = [_polyline([[-0.4, 0.0], [0.0, 1.2], [0.4, 0.0]], ticks),
             torch.cat([torch.tensor([[0.0, -0.4]]).expand(40, 2),
                        _polyline([[0.0, -0.4], [-1.0, -0.4], [-1.0, 0.4], [0.0, 0.4]], ticks - 40)])]
    assert min_separation(paths) >= 2 * RADIUS + 0.1
    sequences = [[Free(q_ticks=path, spheres=config_spheres(path))] for path in paths]
    refiner = _seeded(problem, sequences, assemble_segments(problem, sequences))
    refiner._sample = lambda plan: (torch.ones_like(plan), torch.full_like(plan, ticks - 2))
    c = refiner._propose(_tick_times(refiner)[1])
    ok, spheres = refiner._scene_ok(c)
    ok &= refiner._peers_ok(c, spheres)
    picks = []
    for robot in (0, 1):  # plan 0's chord of the robot nearest the origin at the middle tick
        rows = ((c.robot[c.owner] == robot) & (c.plan[c.owner] == 0)
                & (c.first[c.owner] + c.pos == ticks // 2)).nonzero().squeeze(1)
        nearest = rows[c.samples[c.source[rows]].norm(dim=-1).argmin()]
        assert float(c.samples[c.source[nearest]].norm()) < RADIUS / 2
        picks.append(int(c.owner[nearest]))
    assert bool(ok[picks].all())
    improved, dropped = refiner._commit(c, spheres, [picks] + [[] for _ in range(refiner.population - 1)])
    assert (improved, dropped) == ([], 2)
    assert torch.equal(refiner.paths[0], torch.stack(paths))


def test_batched_certify_catches_contact_between_ticks():
    """Robot 0 steps from (0, -0.5) to (0, 0.5) while robot 1 steps from (-0.5, 0) to (0.5, 0):
    clear at both ticks and across them (the t-1/t/t+1 slack), but both pass the origin halfway.
    The swept check rejects it; a robot 1 that stays far away passes."""
    problem, _ = _crossing_problem(_batched_config())
    refiner = BatchedRefiner(problem, *_callbacks(problem))

    def sphere(x, y):
        return [[x, y, 0.0, 0.1]]

    def pooled(rows):  # [P, S, 4] rows of one path -> the rows, then the same swept
        rows = torch.tensor(rows)
        return torch.cat([rows, swept_envelope(rows)])

    mover = pooled([sphere(0.0, -0.5), sphere(0.0, 0.5)])
    for other, clear in (([sphere(-0.5, 0.0), sphere(0.5, 0.0)], False), ([sphere(-1.5, 0.0)] * 2, True)):
        other = pooled(other)
        world = torch.stack([mover, other], dim=1)  # [2 ticks, then swept, N = 2, S, 4]
        ok = refiner._certify(world, mover, sample=torch.arange(2), robot=torch.zeros(2, dtype=torch.long),
                              slot=torch.arange(2), owner=torch.zeros(2, dtype=torch.long),
                              interior=torch.arange(2), count=1)
        assert bool(ok[0]) == clear
