# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Standalone TPG construction and earliest lockstep execution."""
import dataclasses

import pytest
import torch

from cuarms.overlap import overlap_pairs
from cuarms.config import CostConfig, RefineConfig
from cuarms.cost import CostModel
from cuarms.postprocess import postprocess_result
from cuarms.problem import Event, Problem, ManipPrimitive, Member, Stage
from cuarms.profiling import add_wall, phase_report, set_phase_detail
from cuarms.refine.geometry import frozen_path
from cuarms.retime import TickPlan, plan_seconds, retime
from cuarms.segments import Hold, ManipSeg, assemble_segments
from cuarms.solve import Result, SolveStats, solve
from cuarms.spheres import pad_to_width
from cuarms.tpg.graph import (
    TemporalPlanGraph,
    TPGScheduleError,
    _colliding_row_tensor,
    _collision_edges,
    _compact_path,
    _offsets,
)
from toy import (
    RADIUS,
    agent_spec,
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


def _separated_waits():
    roadmap, _ = line_with_siding()
    config = toy_config()
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([1]))], config),
        agent_spec(roadmap, 0, [Stage(goals=frozenset([1]))], config, agent=1),
    ]
    for tensor in (
        specs[1].spheres.node_spheres,
        specs[1].spheres.edge_spheres,
    ):
        tensor[..., 1] += 2.0
    problem = Problem(
        agents=specs, modes=trivial_modes(2, [1, 1]), config=config
    )
    edge = edge_seg(roadmap, 0, 1)
    edge_ticks = roadmap.ticks_per_edge
    total = 2 * edge_ticks + 3
    sequences = [
        [Hold(roadmap.nodes[0], 1, 0), edge,
         Hold(roadmap.nodes[1], total - edge_ticks - 1, 1)],
        [Hold(roadmap.nodes[0], edge_ticks + 2, 0), edge,
         Hold(roadmap.nodes[1], 1, 1)],
    ]
    return problem, sequences, assemble_segments(problem, sequences)


def _crossing_problem():
    roadmap, _ = line_with_siding()
    config = toy_config()
    problem = Problem(
        agents=[
            agent_spec(roadmap, 0, [Stage(goals=frozenset([5]))], config),
            agent_spec(roadmap, 5, [Stage(goals=frozenset([0]))], config, agent=1),
        ],
        modes=trivial_modes(2, [1, 1]),
        config=config,
    )
    return problem


def test_tpg_removes_independent_lockstep_waits():
    problem, sequences, incumbent = _separated_waits()
    tpg = TemporalPlanGraph.build(problem, sequences)
    output = tpg.execute()
    models = [spec.cost for spec in problem.agents]
    before = retime(incumbent, models, dt=0.1)
    after = retime(output, models, dt=0.1)

    assert after.makespan == pytest.approx(before.makespan / 2, abs=1e-6)
    assert after.sum_of_distances == pytest.approx(before.sum_of_distances)
    assert output.paths[0].shape[0] < incumbent.paths[0].shape[0]
    assert output.distance_paths is not None
    for path, distance_path in zip(tpg.paths, output.distance_paths):
        assert torch.equal(path, distance_path)
    assert tpg.stats.collision_edges == 0
    for robot in range(2):
        assert torch.equal(output.paths[robot][0], incumbent.paths[robot][0])
        assert torch.equal(output.paths[robot][-1], incumbent.paths[robot][-1])


def test_tpg_distance_ignores_synchronization_subdivision():
    canonical = torch.tensor([[0.0, 0.0], [1.0, 0.0]])
    synchronized = torch.tensor([[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]])

    def curved_distance(q_from, q_to):
        def embed(q):
            angle = torch.pi * q[:, 0]
            return torch.stack((torch.cos(angle), torch.sin(angle)), dim=1)

        return (embed(q_to) - embed(q_from)).norm(dim=1)

    model = CostModel(
        CostConfig(distance_metric="ee", weights=(0.1, 0.0, 1.0)),
        torch.ones(2),
        curved_distance,
    )
    subdivided = retime(TickPlan([synchronized]), [model], dt=0.1)
    unchanged = retime(
        TickPlan([synchronized], distance_paths=(canonical,)), [model], dt=0.1
    )

    assert subdivided.sum_of_distances > unchanged.sum_of_distances
    assert unchanged.sum_of_distances == pytest.approx(2.0)


def test_shared_postprocess_executes_tpg_and_records_exact_stages(capsys):
    phase_report()
    set_phase_detail(False)
    add_wall("test/sentinel", 0.1, 1)
    solved_problem, sequences, incumbent = _separated_waits()
    problem = dataclasses.replace(
        solved_problem,
        config=dataclasses.replace(
            solved_problem.config, tpg=True
        ),
    )
    result = Result(
        rounds=[],
        plan=incumbent,
        stats=SolveStats(solved=True),
        segments=sequences,
        # A solve-time problem may carry an older terminal policy. The
        # explicit postprocess problem must win.
        problem=solved_problem,
    )

    output, stats = postprocess_result(problem, result, verbose=True)

    assert stats.initial.makespan == pytest.approx(
        2 * stats.final.makespan, abs=1e-6
    )
    assert stats.refined == stats.initial
    assert stats.tpg["accepted"] is True
    assert stats.tpg["candidate_makespan"] == pytest.approx(stats.final.makespan)
    assert stats.final.cost < stats.initial.cost
    assert output.plan.paths[0].shape[0] < incumbent.paths[0].shape[0]
    log = capsys.readouterr().out
    assert "tpg) robots=2 nodes=" in log
    assert "edges=" in log
    assert "[sequence=" in log
    assert "build=" in log
    assert "makespan=" in log
    assert "accepted=yes" in log
    assert "test/sentinel" in phase_report(detailed=True)


def test_postprocess_keeps_refined_plan_when_tpg_has_no_schedule(monkeypatch):
    solved_problem, sequences, incumbent = _separated_waits()
    problem = dataclasses.replace(
        solved_problem,
        config=dataclasses.replace(solved_problem.config, tpg=True),
    )
    result = Result(
        rounds=[],
        plan=incumbent,
        stats=SolveStats(solved=True),
        segments=sequences,
        problem=problem,
    )

    def unschedulable(_graph):
        raise TPGScheduleError("TPG dependencies contain a cycle")

    monkeypatch.setattr(TemporalPlanGraph, "execute", unschedulable)
    output, stats = postprocess_result(problem, result, verbose=False)

    assert output.plan is incumbent
    assert stats.final == stats.refined
    assert stats.tpg == {"skipped": "TPG dependencies contain a cycle"}


def test_postprocess_rejects_static_invalid_tpg():
    solved_problem, sequences, incumbent = _separated_waits()
    problem = dataclasses.replace(
        solved_problem,
        config=dataclasses.replace(solved_problem.config, tpg=True),
    )
    result = Result(
        rounds=[],
        plan=incumbent,
        stats=SolveStats(solved=True),
        segments=sequences,
        problem=problem,
    )
    validity = [
        lambda path: torch.ones(path.shape[0], dtype=torch.bool),
        lambda path: torch.zeros(path.shape[0], dtype=torch.bool),
    ]

    output, stats = postprocess_result(
        problem, result, validity=validity, verbose=False
    )

    assert stats.tpg["static_valid"] is False
    assert stats.tpg["accepted"] is False
    assert stats.final == stats.initial
    for actual, expected in zip(output.plan.paths, incumbent.paths, strict=True):
        assert torch.equal(actual, expected)


def test_postprocess_builds_tpg_from_refined_segments(monkeypatch):
    solved_problem, sequences, incumbent = _separated_waits()
    problem = dataclasses.replace(
        solved_problem,
        config=dataclasses.replace(
            solved_problem.config,
            refine=RefineConfig(
                budget_iterations=4,

                num_samples=16,
                min_saving=1e-4,
            ),
            tpg=True,
        ),
    )
    result = Result(
        rounds=[],
        plan=incumbent,
        stats=SolveStats(solved=True),
        segments=sequences,
        problem=problem,
    )
    built_sequences = []
    build = TemporalPlanGraph.build

    def record_build(build_problem, build_sequences):
        built_sequences.append(build_sequences)
        return build(build_problem, build_sequences)

    monkeypatch.setattr(
        "cuarms.postprocess.TemporalPlanGraph.build", record_build
    )
    output, stats = postprocess_result(
        problem,
        result,
        fk=toy_fk,
        validity=static_validity(problem),
        verbose=False,
    )

    assert stats.refine is not None
    assert stats.refine["iterations"] > 0
    assert 0 <= stats.refine_start_seconds < stats.seconds
    assert stats.refine_start_seconds + stats.refine["seconds"] <= stats.seconds + 0.001
    assert stats.refine["makespan_curve"][-1][1] == pytest.approx(stats.refined.makespan)
    assert stats.refined.cost <= stats.initial.cost
    assert stats.tpg is not None
    assert built_sequences == [output.segments]


def test_tpg_preserves_collision_order_on_crossing():
    problem = _crossing_problem()
    result = solve(problem, fk_spheres=toy_fk, verbose=False)
    assert result.stats.solved
    output = TemporalPlanGraph.build(problem, result.segments).execute()

    assert min_separation(output.paths) >= 2 * RADIUS - 1e-6
    for robot in range(2):
        assert torch.equal(output.paths[robot][0], result.plan.paths[robot][0])
        assert torch.equal(output.paths[robot][-1], result.plan.paths[robot][-1])


def test_tpg_records_build_and_execution_phases():
    phase_report()
    problem, sequences, _ = _separated_waits()
    TemporalPlanGraph.build(problem, sequences).execute()

    report = phase_report(detailed=True)

    for name in (
        "tpg/build/geometry",
        "tpg/build/collision",
        "tpg/build/precedence",
        "tpg/build/assemble",
        "tpg/execute/transfer",
        "tpg/execute/schedule",
        "tpg/execute/sample",
    ):
        assert name in report


def test_tpg_preserves_manipulation_floor_event_and_completion():
    roadmap, _ = line_with_siding()
    config = toy_config()
    event = Event(tick=1, kind="weld", duration=0.1)
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=0,
        exit_node=0,
        q_trace=roadmap.nodes[0].unsqueeze(0).repeat(2, 1),
        min_duration=0.5,
        events=(event,),
        swept=config_spheres(roadmap.nodes[0]).reshape(-1, 4),
    )
    spec = agent_spec(
        roadmap,
        0,
        [Stage(goals=frozenset([0]), manip=prim), Stage(goals=frozenset([0]))],
        config,
    )
    problem = Problem(
        agents=[spec], modes=trivial_modes(1, [2]), config=config
    )
    sequences = [[
        Hold(roadmap.nodes[0], 1, 0),
        ManipSeg(prim, pad=8),
        Hold(roadmap.nodes[0], 1, 0),
    ]]
    incumbent = assemble_segments(problem, sequences)
    output = TemporalPlanGraph.build(problem, sequences).execute()

    assert output.paths[0].shape[0] == 3
    assert output.stage_completion_ticks == {(0, 0): 2}
    assert output.events == ((1, 0, event),)
    assert retime(output, [spec.cost], dt=0.1).makespan == pytest.approx(0.6)
    assert retime(incumbent, [spec.cost], dt=0.1).makespan == pytest.approx(0.6)


def test_tpg_timed_event_spans_other_robot_boundaries_without_double_counting():
    roadmap, _ = line_with_siding()
    config = toy_config()
    event = Event(tick=1, kind="close", duration=1.0)
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=0,
        exit_node=0,
        q_trace=roadmap.nodes[0].unsqueeze(0).repeat(2, 1),
        events=(event,),
        swept=config_spheres(roadmap.nodes[0]).reshape(-1, 4),
    )
    specs = [
        agent_spec(
            roadmap,
            0,
            [Stage(goals=frozenset([0]), manip=prim),
             Stage(goals=frozenset([0]))],
            config,
        ),
        agent_spec(
            roadmap, 0, [Stage(goals=frozenset([1]))], config, agent=1
        ),
    ]
    for tensor in (
        specs[1].spheres.node_spheres,
        specs[1].spheres.edge_spheres,
    ):
        tensor[..., 1] += 2.0
    problem = Problem(
        agents=specs, modes=trivial_modes(2, [2, 1]), config=config
    )
    sequences = [
        [Hold(roadmap.nodes[0], 1, 0), ManipSeg(prim, pad=4),
         Hold(roadmap.nodes[0], 1, 1)],
        [Hold(roadmap.nodes[0], 1, 0), edge_seg(roadmap, 0, 1),
         Hold(roadmap.nodes[1], 2, 1)],
    ]

    output = TemporalPlanGraph.build(problem, sequences).execute()
    event_first, event_last = output.event_spans[0]

    assert event_last - event_first > 1
    assert output.events == ((event_last, 0, event),)
    assert plan_seconds(output, [spec.cost for spec in specs])[0] == pytest.approx(1.0)


def test_sparse_collision_rows_match_exhaustive_oracle(monkeypatch):
    problem = _crossing_problem()
    result = solve(problem, fk_spheres=toy_fk, verbose=False)
    frozen = [
        frozen_path(problem, robot, sequence)
        for robot, sequence in enumerate(result.segments)
    ]
    rows = pad_to_width([path.rows for path in frozen])
    split = frozen[0].rows.shape[0]
    row_robot = torch.cat([
        torch.zeros(split, dtype=torch.long),
        torch.ones(rows.shape[0] - split, dtype=torch.long),
    ])
    left = torch.arange(split).repeat_interleave(rows.shape[0] - split)
    right = torch.arange(split, rows.shape[0]).repeat(split)
    verdict = overlap_pairs(
        rows, rows, left, right, problem.config.table.margin
    )
    expected = torch.stack((left[verdict], right[verdict]), dim=1)

    one_shot, gated_pairs = _colliding_row_tensor(
        rows, row_robot, problem.config.table.margin
    )
    monkeypatch.setattr("cuarms.tpg.graph._PAIR_CHUNK", 3)
    chunked, chunked_gated_pairs = _colliding_row_tensor(
        rows, row_robot, problem.config.table.margin
    )

    assert torch.equal(one_shot, expected)
    assert torch.equal(chunked, one_shot)
    assert chunked_gated_pairs == gated_pairs


def test_batched_collision_edges_match_exhaustive_oracle():
    problem = _crossing_problem()
    result = solve(problem, fk_spheres=toy_fk, verbose=False)
    frozen = [
        frozen_path(problem, robot, sequence)
        for robot, sequence in enumerate(result.segments)
    ]
    row_offsets = _offsets(tuple(path.rows.shape[0] for path in frozen))
    paths = [
        _compact_path(problem, robot, sequence, frozen[robot], row_offsets[robot])
        for robot, sequence in enumerate(result.segments)
    ]
    rows = pad_to_width([path.rows for path in frozen])
    row_robot = torch.repeat_interleave(
        torch.arange(problem.num_agents),
        torch.tensor([path.rows.shape[0] for path in frozen]),
    )
    colliding, _ = _colliding_row_tensor(
        rows, row_robot, problem.config.table.margin
    )
    path_offsets = _offsets(tuple(len(path.configs) for path in paths))

    by_row = {}
    for path in paths:
        for occupancy in path.occupancies:
            by_row.setdefault(occupancy.row, []).append(occupancy)
    latest = {}
    for left_row, right_row in colliding.tolist():
        for left in by_row[left_row]:
            for right in by_row[right_row]:
                if left.original_last <= right.original_first:
                    earlier, later = left, right
                elif right.original_last <= left.original_first:
                    earlier, later = right, left
                else:
                    raise AssertionError("oracle input has overlapping occupancies")
                source = path_offsets[earlier.robot] + earlier.last_node + 1
                target = path_offsets[later.robot] + later.first_node
                key = target * len(paths) + earlier.robot
                latest[key] = max(latest.get(key, -1), source)
    expected = torch.tensor(
        [(latest[key], key // len(paths)) for key in sorted(latest)],
        dtype=torch.long,
    ).reshape(-1, 2)
    actual = _collision_edges(
        paths, colliding, row_offsets[-1], path_offsets, rows.device
    )

    assert torch.equal(actual, expected)


def _member_scenario(member_kind: str, passer_waits: int):
    """Robot 0 manipulates at node 0 after a wait; robot 1 (shifted +2 in y)
    passes node 1 after `passer_waits` ticks, where one member rests."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = ManipPrimitive(
        agent=0, op=0, entry_node=0, exit_node=0,
        q_trace=roadmap.nodes[0].unsqueeze(0).repeat(2, 1),
        swept=config_spheres(roadmap.nodes[0]).reshape(-1, 4),
        member_hits=frozenset(),
    )
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([0]), manip=prim),
                                Stage(goals=frozenset([0]))], config),
        agent_spec(roadmap, 0, [Stage(goals=frozenset([2]))], config, agent=1),
    ]
    shift = torch.tensor([0.0, 2.0, 0.0, 0.0])
    for tensor in (specs[1].spheres.node_spheres, specs[1].spheres.edge_spheres):
        tensor[..., 1] += 2.0
    spheres = config_spheres(roadmap.nodes[1]).reshape(-1, 4) + shift
    member = (Member(spheres, produced_by=0) if member_kind == "placed"
              else Member(spheres, removed_by=0))
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 1]),
                        config=config, members=[member])
    ticks = roadmap.ticks_per_edge
    manip_at = 3 * ticks
    total = manip_at + 2 * ticks + passer_waits + 4
    sequences = [
        [Hold(roadmap.nodes[0], manip_at, 0), ManipSeg(prim),
         Hold(roadmap.nodes[0], total - manip_at - 2, 0)],
        [Hold(roadmap.nodes[0], passer_waits, 0), edge_seg(roadmap, 0, 1),
         edge_seg(roadmap, 1, 2),
         Hold(roadmap.nodes[2], total - passer_waits - 2 * ticks, 2)],
    ]
    return problem, sequences


def _cross_edges(tpg, source_robot, target_robot):
    first, last = tpg.path_offsets[target_robot], tpg.path_offsets[target_robot + 1]
    start = tpg.path_offsets[source_robot]
    return [
        (source - start, target - first)
        for source, target in tpg.edges.tolist()
        if first <= target < last
        and tpg.path_offsets[source_robot] <= source < tpg.path_offsets[source_robot + 1]
    ]


def test_tpg_orders_occupancy_before_a_placed_member():
    problem, sequences = _member_scenario("placed", passer_waits=1)
    tpg = TemporalPlanGraph.build(problem, sequences)

    action = tpg.actions[0]
    edges = _cross_edges(tpg, 1, 0)
    assert tpg.stats.member_edges == len(edges) >= 1
    assert {target for _, target in edges} == {action.last + 1}
    output = tpg.execute()
    assert output.paths[0].shape[0] > 0


def test_tpg_rejects_an_incumbent_inside_a_member_lifetime():
    problem, sequences = _member_scenario("placed", passer_waits=24)
    with pytest.raises(AssertionError, match="occupies resting member"):
        TemporalPlanGraph.build(problem, sequences)


def _swept_member_scenario(member_hits):
    """Robot 1 manipulates at node 2 while a member rests until robot 0's
    manipulation removes it. Robot 1's swept volume overlaps the member;
    `member_hits` says whether its exact trace does."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    far = torch.tensor([[100.0, 0.0, 0.0, 0.1]])
    remover = ManipPrimitive(
        agent=0, op=0, entry_node=0, exit_node=0,
        q_trace=roadmap.nodes[0].unsqueeze(0).repeat(2, 1),
        swept=config_spheres(roadmap.nodes[0]).reshape(-1, 4), member_hits=frozenset(),
    )
    passer = ManipPrimitive(
        agent=1, op=1, entry_node=2, exit_node=2,
        q_trace=roadmap.nodes[2].unsqueeze(0).repeat(2, 1),
        swept=far, member_hits=member_hits,
    )
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([0]), manip=remover),
                                Stage(goals=frozenset([0]))], config),
        agent_spec(roadmap, 2, [Stage(goals=frozenset([2]), manip=passer),
                                Stage(goals=frozenset([2]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 2]),
                        config=config, members=[Member(far, removed_by=0)])
    manip_at = 3 * roadmap.ticks_per_edge
    total = manip_at + 8
    sequences = [
        [Hold(roadmap.nodes[0], manip_at, 0), ManipSeg(remover),
         Hold(roadmap.nodes[0], total - manip_at - 2, 0)],
        [ManipSeg(passer), Hold(roadmap.nodes[2], total - 2, 2)],
    ]
    return problem, sequences


def test_tpg_ignores_a_member_only_the_swept_volume_overlaps():
    problem, sequences = _swept_member_scenario(member_hits=frozenset())
    tpg = TemporalPlanGraph.build(problem, sequences)

    assert tpg.stats.member_edges == 0


def test_tpg_rejects_an_exact_member_hit_inside_its_lifetime():
    problem, sequences = _swept_member_scenario(member_hits=frozenset([0]))
    with pytest.raises(AssertionError, match="occupies resting member"):
        TemporalPlanGraph.build(problem, sequences)


def test_tpg_orders_occupancy_after_a_removed_member():
    problem, sequences = _member_scenario("removed", passer_waits=24)
    tpg = TemporalPlanGraph.build(problem, sequences)

    action = tpg.actions[0]
    edges = _cross_edges(tpg, 0, 1)
    assert tpg.stats.member_edges == len(edges) >= 1
    assert {source for source, _ in edges} == {action.last + 1}
    passer = [config for config in tpg.paths[1]]
    first_target = min(target for _, target in edges)
    assert float(passer[first_target][0]) > float(passer[0][0])


def test_tpg_loudly_rejects_unimplemented_dynamic_semantics():
    problem, sequences, _ = _separated_waits()
    roadmap = problem.agents[0].roadmap
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=0,
        exit_node=0,
        q_trace=torch.cat([
            roadmap.nodes[0].unsqueeze(0).repeat(2, 1),
            roadmap.nodes[0].unsqueeze(0).repeat(2, 1),
        ], dim=1),
        participants=(0, 1),
        participant_dofs=(2, 2),
        participant_entries=(0, 0),
        participant_exits=(0, 0),
    )
    pair = pair_problem(config=problem.config, roadmap=roadmap, prims=prim,
                        starts=(0, 0), homes=(1, 1))
    pair_sequences = [
        [Hold(roadmap.nodes[robot * 0], 1, 0), ManipSeg(prim),
         Hold(roadmap.nodes[1], 1, 1)]
        for robot in range(2)
    ]
    with pytest.raises(NotImplementedError, match="coupled actions"):
        TemporalPlanGraph.build(pair, pair_sequences)
