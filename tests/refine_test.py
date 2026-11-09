# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Refinement behavioral tests on the toy planar world.

Covers: the head-on crossing (PIBT step-asides leave detours + waits the
shortcut/shift moves must reclaim without ever violating separation), the
member window rule (a travel edit that would slide a robot into a
still-resting placement is rejected), and determinism under
budget_iterations.
"""
import dataclasses

import torch

from cuarms.refine.geometry import (
    build_plan_geometry,
    certify_edits,
    replace_robot_geometry,
)
from cuarms.problem import Problem, Member, Stage
from cuarms.refine import plan_cost, refine
from cuarms.segments import Free, Hold, ManipSeg, assemble_segments
from cuarms.solve import Result, SolveStats, solve
from toy import (
    RADIUS,
    agent_spec,
    config_spheres,
    edge_seg,
    line_with_siding,
    min_separation,
    pick_primitive,
    static_validity,
    toy_fk,
    toy_config,
    trivial_modes,
)


def _refine_config():
    from cuarms.config import RefineConfig

    return RefineConfig(
        budget_iterations=24,
        seed=0,
        num_samples=32,
        min_saving=1e-4,
    )


def _crossing_problem(refine_config):
    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=refine_config)
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([5]))], config),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([0]))], config, agent=1),
    ]
    problem = Problem(
        agents=specs, modes=trivial_modes(2, [1, 1]), config=config
    )
    return problem, roadmap


def _callbacks(problem):
    return toy_fk, static_validity(problem)


def _arch_roadmap():
    """A line 0..5 plus an arch over its middle; validity blocks the middle
    line edges, so the solver must climb the arch — and refine's straight
    line under it (checked by the app validity callback, which allows it)
    is a guaranteed planted shortcut."""
    from cuarms.roadmap import build_roadmap
    from toy import toy_roadmap_config

    line = torch.stack(
        [torch.arange(6, dtype=torch.float32) * 0.3, torch.zeros(6)], dim=1
    )
    arch = torch.tensor([[0.45, 0.30], [0.75, 0.30], [1.05, 0.30]])
    roadmap = build_roadmap(
        torch.cat([line, arch]),
        torch.zeros((0, 2)),
        lambda q: torch.ones(q.shape[0], dtype=torch.bool),
        toy_roadmap_config(),
    )
    return roadmap


def _arch_problem(refine_config):
    """One robot from node 0 to 5 over the arch: the middle line edges (1..4) are blocked in
    the roadmap only, so the roadmap path takes the arch."""
    roadmap = _arch_roadmap()
    config = dataclasses.replace(toy_config(horizon=3), refine=refine_config)
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([5]))], config)
    # Block the middle line edges (1..4) so the roadmap path takes the arch.
    xs_from = roadmap.nodes[roadmap.edge_from][:, 1]
    xs_to = roadmap.nodes[roadmap.edge_to][:, 1]
    on_line = (xs_from == 0) & (xs_to == 0)
    inner = (
        (roadmap.nodes[roadmap.edge_from][:, 0] > 0.15)
        & (roadmap.nodes[roadmap.edge_to][:, 0] > 0.15)
        & (roadmap.nodes[roadmap.edge_from][:, 0] < 1.35)
        & (roadmap.nodes[roadmap.edge_to][:, 0] < 1.35)
    )
    spec.validity.edge[on_line & inner, 0] = False
    return Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config), roadmap


def test_shortcut_reclaims_planted_detour(monkeypatch):
    problem, roadmap = _arch_problem(_refine_config())
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    # The detour is real: the plan climbs to y > 0.2.
    assert float(result.plan.paths[0][:, 1].max()) > 0.2

    fk, validity = _callbacks(problem)
    checked = _oracle_replacements(monkeypatch)
    refined, stats = refine(problem, result, fk=fk, validity=validity)
    assert stats.moves["shortcut"].accepted >= 1, stats.summary()
    assert checked
    assert stats.final_cost < stats.initial_cost - 0.05
    # Endpoints pinned; the refined plan flies under the arch.
    assert torch.allclose(refined.plan.paths[0][0], roadmap.nodes[0])
    assert torch.allclose(refined.plan.paths[0][-1], roadmap.nodes[5])


def test_refine_crossing_never_regresses():
    problem, _ = _crossing_problem(_refine_config())
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    fk, validity = _callbacks(problem)
    refined, stats = refine(problem, result, fk=fk, validity=validity)

    assert stats.final_cost <= stats.initial_cost
    # Independent geometry check on the refined lockstep paths.
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6, (
        "refinement broke separation"
    )
    # Endpoints unchanged: starts and goals are pinned by construction.
    for robot, spec in enumerate(problem.agents):
        assert torch.allclose(
            refined.plan.paths[robot][0], spec.roadmap.nodes[spec.start_node]
        )
        assert torch.allclose(
            refined.plan.paths[robot][-1], result.plan.paths[robot][-1]
        )


def test_refine_is_deterministic_under_iteration_budget():
    costs = []
    for _ in range(2):
        problem, _ = _crossing_problem(_refine_config())
        result = solve(problem, fk_spheres=toy_fk)
        fk, validity = _callbacks(problem)
        _, stats = refine(problem, result, fk=fk, validity=validity)
        costs.append(stats.final_cost)
    assert costs[0] == costs[1]


def _score_scenario_states():
    """(problem, state) pairs covering floors, members, and chained ops —
    the scenarios other tests build, re-packaged for the scorer."""
    from cuarms.refine import make_state

    out = []
    for build in (_crossing_state, _member_state, _chained_state):
        problem, sequences = build()
        plan = assemble_segments(problem, sequences)
        fk, validity = _callbacks(problem)
        out.append((problem, make_state(problem, sequences, plan, fk, validity)))
    return out


def _crossing_state():
    """Two robots, pure travel with a planted detour + waits (no manips)."""
    roadmap, siding = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([4]))], config),
        agent_spec(
            roadmap, 5, [Stage(goals=frozenset([5]))], config, agent=1,
            num_modes=2,
        ),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    tpe = roadmap.ticks_per_edge
    # Robot 0 crawls with a mid-way wait and a siding detour (3 -> 6 -> 3);
    # robot 1 parks, so all of robot 0's time is the critical path.
    r0 = [
        edge(0, 1),
        edge(1, 2),
        Hold(roadmap.nodes[2], 6, 2),
        edge(2, 3),
        edge(3, siding),
        edge(siding, 3),
        edge(3, 4),
    ]
    total = 6 * tpe + 6
    r1 = [Hold(roadmap.nodes[5], total, 5)]
    return problem, [r0, r1]


def _member_state():
    """The pick + resting member scenario (floors via min_duration)."""
    from cuarms.preflight import run_preflight
    from toy import GRASP_DY, add_held_pool, carry_modes

    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    prim = pick_primitive(roadmap, anchor=1, op=0, agent=0)
    prim.ignore_members = frozenset([0])
    specs = [
        agent_spec(
            roadmap,
            1,
            [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([2]))],
            config,
            num_modes=2,
        ),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([5]))], config, num_modes=2, agent=1),
    ]
    add_held_pool(specs[0], 0)
    resting = (roadmap.nodes[1] + torch.tensor([0.0, GRASP_DY])).unsqueeze(0)
    problem = Problem(
        agents=specs,
        modes=carry_modes([2, 1], op=0, carrier=0),
        config=config,
        members=[
            Member(
                spheres=config_spheres(resting).reshape(-1, 4),
                produced_by=None,
                removed_by=0,
            )
        ],
    )
    run_preflight(problem, toy_fk)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    tpe = roadmap.ticks_per_edge
    manip = ManipSeg(prim, pad=4)
    total = 8 + manip.ticks + tpe + 4
    r0 = [
        Hold(roadmap.nodes[1], 8, 1),
        manip,
        edge(1, 2),
        Hold(roadmap.nodes[2], 4, 2),
    ]
    r1 = [Hold(roadmap.nodes[5], total, 5)]
    return problem, [r0, r1]


def test_plan_geometry_gathers_held_rows_without_copying_all_rows(monkeypatch):
    from cuarms.refine import geometry as geometry_module

    problem, sequences = _member_state()
    monkeypatch.setattr(
        geometry_module,
        "all_sphere_rows",
        lambda *_: pytest.fail("copied the whole roadmap"),
    )

    plan = assemble_segments(problem, sequences)
    geometry = build_plan_geometry(problem, sequences, plan)

    assert geometry.ticks == plan.paths[0].shape[0]


def _chained_state():
    """One robot, two chained manipulations (requires + two floors)."""
    from cuarms.preflight import run_preflight
    from toy import add_held_pool, carry_modes

    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    prim0 = pick_primitive(roadmap, anchor=1, op=0, agent=0)
    prim1 = pick_primitive(roadmap, anchor=3, op=1, agent=0)
    specs = [
        agent_spec(
            roadmap,
            1,
            [
                Stage(goals=frozenset([1]), manip=prim0),
                Stage(goals=frozenset([3]), manip=prim1, requires=frozenset([0])),
                Stage(goals=frozenset([3])),
            ],
            config,
            num_modes=2,
        ),
    ]
    add_held_pool(specs[0], 0)
    problem = Problem(
        agents=specs, modes=carry_modes([3], op=0, carrier=0), config=config
    )
    run_preflight(problem, toy_fk)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    r0 = [
        Hold(roadmap.nodes[1], 4, 1),
        ManipSeg(prim0, pad=8),
        edge(1, 2),
        edge(2, 3),
        ManipSeg(prim1, pad=0),
        Hold(roadmap.nodes[3], 4, 3),
    ]
    return problem, [r0]


def _assert_geometry_exact(actual, expected):
    assert actual._others == {}
    assert actual.sphere_widths == expected.sphere_widths
    assert torch.equal(actual.per_tick, expected.per_tick)
    assert len(actual.timed) == len(expected.timed)
    for got, want in zip(actual.timed, expected.timed):
        assert torch.equal(got.spheres, want.spheres)
        assert (
            got.first,
            got.last,
            got.robot,
            got.produced_by,
            got.removed_by,
            got.exempt_ops,
        ) == (
            want.first,
            want.last,
            want.robot,
            want.produced_by,
            want.removed_by,
            want.exempt_ops,
        )
    for robot in range(actual.per_tick.shape[1]):
        assert torch.equal(actual.others(robot), expected.others(robot))


def _assert_times_exact(actual, expected):
    for field in dataclasses.fields(actual):
        got, want = getattr(actual, field.name), getattr(expected, field.name)
        if isinstance(got, torch.Tensor):
            assert torch.equal(got, want), field.name
        else:
            assert got == want, field.name


def _oracle_replacements(monkeypatch):
    import cuarms.refine.loop as loop_mod

    real = loop_mod._replace_state
    checked = []

    def oracle(previous, problem, sequences, plan, robot):
        got = real(previous, problem, sequences, plan, robot)
        expected = loop_mod.make_state(
            problem, sequences, plan, previous.fk, previous.validity
        )
        _assert_geometry_exact(got.geometry, expected.geometry)
        _assert_times_exact(got.times, expected.times)
        checked.append(robot)
        return got

    monkeypatch.setattr(loop_mod, "_replace_state", oracle)
    return checked


def _check_geometry_replacement(problem, sequences, candidate, robot):
    old_plan = assemble_segments(problem, sequences)
    previous = build_plan_geometry(problem, sequences, old_plan)
    for peer in range(problem.num_agents):
        previous.others(peer)
    old_rows = previous.per_tick.clone()
    plan = assemble_segments(problem, candidate)
    got = replace_robot_geometry(
        problem, previous, robot, candidate[robot], plan
    )
    expected = build_plan_geometry(problem, candidate, plan)
    assert got._others == {}
    assert got.per_tick.data_ptr() != previous.per_tick.data_ptr()
    assert torch.equal(previous.per_tick, old_rows)
    assert all(new is not old for new in got.timed for old in previous.timed)
    _assert_geometry_exact(got, expected)


def test_replace_robot_geometry_matches_full_build():
    """One-robot rebuild is exact across width changes, member windows, and N=1."""
    from cuarms.spheres import pad_rows

    problem, sequences = _crossing_state()
    base_plan = assemble_segments(problem, sequences)

    def free(robot, width):
        path = base_plan.paths[robot]
        spheres = pad_rows(path.shape[0], width, path.device)
        spheres[:, :-1] = config_spheres(path).expand(-1, width - 1, -1)
        return [Free(path.clone(), spheres)]

    for peer_width, old_width, new_width in (
        (1, 2, 5), (1, 5, 2), (7, 2, 5), (7, 5, 2)
    ):
        peer = sequences[0] if peer_width == 1 else free(0, peer_width)
        old = [peer, free(1, old_width)]
        candidate = [old[0], free(1, new_width)]
        _check_geometry_replacement(problem, old, candidate, robot=1)

    problem, sequences = _member_state()
    changed = list(sequences[0])
    changed[0] = dataclasses.replace(changed[0], ticks=changed[0].ticks + 1)
    changed[-1] = dataclasses.replace(changed[-1], ticks=changed[-1].ticks - 1)
    _check_geometry_replacement(problem, sequences, [changed, sequences[1]], robot=0)
    _check_geometry_replacement(problem, sequences, [sequences[0], list(sequences[1])], robot=1)

    problem, sequences = _chained_state()
    changed = list(sequences[0])
    changed[0] = dataclasses.replace(changed[0], ticks=changed[0].ticks + 1)
    changed[-1] = dataclasses.replace(changed[-1], ticks=changed[-1].ticks - 1)
    _check_geometry_replacement(problem, sequences, [changed], robot=0)


def test_commit_uses_single_robot_replacement_only_when_proven(monkeypatch):
    import cuarms.refine.loop as loop_mod
    from cuarms.refine.loop import Incumbent, Step

    problem, sequences = _crossing_state()
    plan = assemble_segments(problem, sequences)
    fk, validity = _callbacks(problem)
    incumbent = Incumbent(
        problem, sequences, plan, [], SolveStats(solved=True),
        plan_cost(problem, plan), fk, validity,
    )
    calls = 0
    real = loop_mod.replace_robot_geometry

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(loop_mod, "replace_robot_geometry", counted)
    candidate = list(sequences)
    candidate[0] = list(sequences[0])
    incumbent.commit(Step(problem, candidate, plan, incumbent.cost, robot=0))
    assert calls == 1
    assert incumbent.state.fk is fk and incumbent.state.validity is validity
    expected = loop_mod.make_state(problem, candidate, plan, fk, validity)
    _assert_geometry_exact(incumbent.state.geometry, expected.geometry)
    _assert_times_exact(incumbent.state.times, expected.times)

    copied_peers = [list(sequence) for sequence in incumbent.sequences]
    incumbent.commit(
        Step(incumbent.problem, copied_peers, plan, incumbent.cost, robot=0)
    )
    swapped = dataclasses.replace(incumbent.problem)
    incumbent.commit(Step(swapped, copied_peers, plan, incumbent.cost, robot=0))
    incumbent.commit(Step(swapped, copied_peers, plan, incumbent.cost, robot=None))
    assert calls == 1
    expected = loop_mod.make_state(swapped, copied_peers, plan, fk, validity)
    _assert_geometry_exact(incumbent.state.geometry, expected.geometry)
    _assert_times_exact(incumbent.state.times, expected.times)


def test_accepted_edit_state_matches_full_build(monkeypatch):
    """Run the real edit funnel and check every accepted state against scratch."""
    from cuarms.config import RefineConfig
    from mixture_test import _edit_sipp_plant

    checked = _oracle_replacements(monkeypatch)
    config = RefineConfig(
        budget_iterations=10, algorithm="edit", seed=0,
        moves=("shortcut",),
    )
    problem, result = _edit_sipp_plant(config)
    fk, validity = _callbacks(problem)
    refined, stats = refine(problem, result, fk=fk, validity=validity, verbose=False)
    assert stats.moves["shortcut"].accepted >= 1
    # Single-robot accepts use the incremental geometry replace (oracle-checked
    # against a scratch build); multi-robot batch accepts rebuild in full.
    assert len(checked) <= stats.moves["shortcut"].accepted
    assert all(
        segment.spheres is None
        for sequence in refined.segments
        for segment in sequence
        if isinstance(segment, Hold) and segment.node is not None
    )


def test_accepted_sipp_state_matches_full_build(monkeypatch):
    """Run the real SIPP funnel and check every accepted state against scratch."""
    from cuarms.refine.sipp_refiner import refine_sipp
    from sipp_refiner_test import (
        _planted_wait_incumbent,
        _sipp_config,
    )

    checked = _oracle_replacements(monkeypatch)
    problem, result = _planted_wait_incumbent(_sipp_config())
    _, stats = refine_sipp(problem, result, verbose=False)
    assert stats.moves["sipp"].accepted >= 1
    assert len(checked) == stats.moves["sipp"].accepted


import pytest


@pytest.mark.parametrize(
    "weights",
    [
        (1.0, 0.0),
        (0.0, 1.0, 0.0),
        (1.0, 0.5),
        (1.0, 0.0, 0.25),
        (0.0, 1.0, 0.25),
        (1.0, 0.5, 0.25),
    ],
)
def test_score_gain_matches_full_plan_cost(weights):
    """THE scorer contract: for every proposal any move emits, the exact
    incremental gain equals the full assemble + plan_cost delta (within
    float drift) — for the makespan-only default AND a weighted
    sum-of-costs and distance objectives. If this drifts, the gain-first
    pipeline silently prunes or misranks real improvements."""
    from cuarms.refine.moves.base import splice
    from cuarms.refine.score import _replacement_costs, gain, plan_times

    from cuarms.cost import CostModel

    checked = 0
    for problem, state in _score_scenario_states():
        new_cost = dataclasses.replace(problem.config.cost, weights=weights)
        # Production sets weights BEFORE building the problem, so the agents'
        # cost models and config.cost share ONE CostConfig; mirror that here
        # (plan_cost reads the shared spec from cost_models[0].config).
        agents = [
            dataclasses.replace(
                spec, cost=CostModel(new_cost, spec.cost.velocity_limits, spec.cost.distance_fn)
            )
            for spec in problem.agents
        ]
        problem = dataclasses.replace(
            problem,
            agents=agents,
            config=dataclasses.replace(problem.config, cost=new_cost),
        )
        state.problem = problem
        # The timing cache is objective-dependent (distance rows exist only
        # when w_sod > 0) — rebuild it for the swapped weights, as
        # make_state would with the final config.
        state.times = plan_times(problem, state.sequences, state.plan)
        cost = plan_cost(problem, state.plan)
        generator = torch.Generator().manual_seed(0)
        from cuarms.refine.moves import shortcut as shortcut_move

        for move in (shortcut_move.propose,):
            for edit in move(problem, state, generator, {}):
                cached = tuple(
                    tensor.clone()
                    for tensor in (
                        state.times.per_robot,
                        state.times.base,
                        state.times.max_robot,
                        state.times.other_max,
                        state.times.floored,
                        state.times.floored_for_edit,
                    )
                )
                predicted = gain(
                    state.times, problem, state.plan, state.sequences[edit.robot], edit
                )
                assert all(
                    torch.equal(before, after)
                    for before, after in zip(
                        cached,
                        (
                            state.times.per_robot,
                            state.times.base,
                            state.times.max_robot,
                            state.times.other_max,
                            state.times.floored,
                            state.times.floored_for_edit,
                        ),
                    )
                )
                candidate = list(state.sequences)
                candidate[edit.robot] = splice(
                    problem, edit.robot, state.sequences[edit.robot], edit
                )
                actual = cost - plan_cost(
                    problem, assemble_segments(problem, candidate)
                )
                assert abs(predicted - actual) < 1e-4, (
                    f"{edit.meta.get('variant', 'path')}: predicted "
                    f"{predicted:.6f} vs actual "
                    f"{actual:.6f} (robot {edit.robot}, window "
                    f"[{edit.first}, {edit.last}))"
                )
                checked += 1
    assert checked >= 3, f"property test exercised only {checked} edits"


def test_gain_batch_matches_scalar_gain():
    """gain_batch is gain() re-batched: identical values for every proposal
    a move emits — both the [K, T-1] shared-replay fast path (window-local
    edits) and the scalar fallback (manip-relocating edits)."""
    from cuarms.cost import CostModel
    from cuarms.refine.moves import shortcut as shortcut_move
    from cuarms.refine.score import (
        gain,
        gain_batch,
        plan_times,
        price_edit_replacements,
    )

    checked = 0
    for weights in ((1.0, 0.0, 0.0), (1.0, 1.0, 0.1)):
        for problem, state in _score_scenario_states():
            new_cost = dataclasses.replace(problem.config.cost, weights=weights)
            agents = [
                dataclasses.replace(
                    spec,
                    cost=CostModel(
                        new_cost, spec.cost.velocity_limits, spec.cost.distance_fn
                    ),
                )
                for spec in problem.agents
            ]
            problem = dataclasses.replace(
                problem,
                agents=agents,
                config=dataclasses.replace(problem.config, cost=new_cost),
            )
            state.problem = problem
            state.times = plan_times(problem, state.sequences, state.plan)
            generator = torch.Generator().manual_seed(0)
            edits = []
            for move in (shortcut_move.propose,):
                edits.extend(move(problem, state, generator, {}))
            if not edits:
                continue
            price_edit_replacements(problem, state.plan, edits)
            batched = gain_batch(
                state.times, problem, state.plan, state.sequences, edits
            )
            for edit, value in zip(edits, batched):
                scalar = gain(
                    state.times, problem, state.plan,
                    state.sequences[edit.robot], edit,
                )
                assert abs(value - scalar) < 1e-5, (
                    f"{edit.meta.get('variant', 'path')}: batched {value:.6f}"
                    f" vs scalar {scalar:.6f} (robot {edit.robot},"
                    f" window [{edit.first}, {edit.last}))"
                )
                checked += 1
    assert checked >= 6, f"property test exercised only {checked} edits"


def test_replay_floors_rows_matches_scalar_replay():
    """The batched floor replay reproduces replay_floors row by row,
    including a paced floor over a zero-motion row (dwell fallback)."""
    from cuarms.retime import TimeFloor, replay_floors, replay_floors_rows

    generator = torch.Generator().manual_seed(0)
    rows = torch.rand(5, 12, generator=generator) * 0.05
    rows[3] = 0.0
    floors = [
        TimeFloor(2, 5, 0.4),
        TimeFloor(4, 8, 0.3, paced=True),
        TimeFloor(0, 11, 0.9),
    ]
    batched = replay_floors_rows(rows.clone(), floors)
    for k in range(rows.shape[0]):
        assert torch.allclose(
            batched[k], replay_floors(rows[k], floors), atol=1e-6
        ), f"row {k} diverges from the scalar replay"


def test_timed_events_retain_all_ranked_edits_for_exact_gate(monkeypatch):
    from types import SimpleNamespace

    from cuarms.problem import Event
    from cuarms.refine import engine
    from cuarms.retime import TickPlan

    edits = [SimpleNamespace(robot=0, score=-1.0, first=6, last=9, meta={}),
             SimpleNamespace(robot=0, score=2.0, first=0, last=5, meta={})]
    incumbent = SimpleNamespace(
        problem=object(),
        state=SimpleNamespace(times=object()),
        sequences=[[]],
        plan=TickPlan(
            [torch.zeros((2, 1))],
            events=((1, 0, Event(1, "close", duration=0.5)),),
        ),
    )
    monkeypatch.setattr(
        engine, "price_edit_replacements", lambda *_args: None
    )
    monkeypatch.setattr(engine.shortcut, "propose", lambda *_args, **_kwargs: edits)
    proposed = engine._propose_priced(
        incumbent, torch.Generator(), {}, {}
    )
    # Nothing may discard candidates before certification + selection:
    # every proposal reaches the accept stage.
    assert proposed == edits


def test_score_floor_prefix_reuse_is_bit_exact():
    """Reusing the incumbent prefix must equal replaying every floor."""
    from types import SimpleNamespace

    from cuarms.refine.moves.base import CertRows, Edit
    from cuarms.refine.score import (
        _candidate_floors,
        _floored_for_edits,
        _replacement_costs,
        _replay_candidate_floors,
        _window_base,
        plan_times,
    )
    from cuarms.retime import TimeFloor, replay_floors
    from cuarms.segments import sequence_boundaries

    # Equal-range floors retain input order. Moving the edited robot's floors
    # to the end can change a float32 result, so the cached prefix must use
    # that same candidate-specific order rather than PlanTimes.floored.
    base = torch.tensor([4.90663480758667, 1.25, 2.5])
    first_floor = TimeFloor(0, 0, 90.97462559682401)
    second_floor = TimeFloor(0, 0, 98.2785476037653)
    crossing_floor = TimeFloor(0, 1, 110.0)
    suffix_floor = TimeFloor(2, 2, 9.0)
    attributed = [
        (0, first_floor),
        (0, suffix_floor),
        (1, second_floor),
        (1, crossing_floor),
    ]
    ordered = _floored_for_edits(base, attributed, num_robots=2)
    ordinary = replay_floors(base, [floor for _, floor in attributed])
    assert not torch.equal(ordered[0, :1], ordinary[:1])

    candidate_base = base.clone()
    candidate_base[1:] = torch.tensor([3.0, 4.0])
    candidate_floors = [
        second_floor,
        crossing_floor,
        first_floor,
        TimeFloor(1, 2, 20.0),
    ]
    expected = replay_floors(candidate_base, candidate_floors)
    cached = SimpleNamespace(floored_for_edit=ordered)
    actual = _replay_candidate_floors(
        cached, 0, candidate_base.clone(), candidate_floors, first=1
    )
    assert torch.equal(actual, expected)

    problem, sequences = _chained_state()
    sequence = sequences[0]
    plan = assemble_segments(problem, sequences)
    times = plan_times(problem, sequences, plan)
    bounds = sequence_boundaries(problem, 0, sequence)
    identity = Edit(
        robot=0,
        first=bounds[2],
        last=bounds[5],
        replacement=sequence[2:5],
        cert=CertRows(
            ticks=torch.arange(bounds[2], bounds[5]),
            spheres=torch.empty(bounds[5] - bounds[2], 0, 4),
        ),
    )
    first, new_times, _ = _replacement_costs(problem, 0, plan, identity)
    window = slice(first, first + new_times.shape[0])
    base = _window_base(times, 0, window, new_times)
    floors = _candidate_floors(times, problem, 0, sequence, identity)
    assert any(floor.last < first for floor in floors)
    expected = replay_floors(base, floors)
    actual = _replay_candidate_floors(times, 0, base.clone(), floors, first)
    assert torch.equal(actual, expected)


def _hold_and_pad_state(seam_offset=0.0):
    from cuarms.refine import make_state

    problem, sequences = _chained_state()
    sequence = list(sequences[0])
    first_manip = sequence[1]
    assert isinstance(first_manip, ManipSeg)
    if seam_offset:
        trace = first_manip.prim.q_trace.clone()
        trace[-1, 0] += seam_offset
        first_manip.prim.q_trace = trace
    node = first_manip.prim.exit_node
    sequence.insert(2, Hold(problem.agents[0].roadmap.nodes[node], 6, node))
    plan = assemble_segments(problem, [sequence])
    fk, validity = _callbacks(problem)
    return problem, make_state(problem, [sequence], plan, fk, validity)


def test_non_joint_lower_bound_batches_all_stage_distances():
    from cuarms.cost import CostModel
    from cuarms.refine.score import (
        _relaxed_robot_time,
        _relaxed_walk,
        cost_lower_bound,
    )

    calls = []

    def distance(q_from, q_to):
        calls.append(q_from.shape[0])
        return ((q_to - q_from).abs() * torch.tensor([1.0, 2.0])).sum(-1)

    problem, state = _hold_and_pad_state()
    config = dataclasses.replace(
        problem.config.cost,
        distance_metric="sphere",
        weights=(1.0, 0.5, 0.25),
    )
    spec = dataclasses.replace(
        problem.agents[0],
        cost=CostModel(
            config, problem.agents[0].cost.velocity_limits, distance
        ),
    )
    problem = dataclasses.replace(
        problem,
        agents=[spec],
        config=dataclasses.replace(problem.config, cost=config),
    )
    path = state.plan.paths[0]
    expected_distance = _relaxed_walk(
        spec,
        path[0],
        hop=lambda q_from, q_to: float(
            spec.cost.segment_distance(q_from, q_to)
        ),
        trace=lambda prim: spec.cost.path_distance(
            prim.trace_of(spec.agent)
        ),
    )
    expected_time = _relaxed_robot_time(spec, path)
    expected = 1.5 * expected_time + 0.25 * expected_distance

    calls.clear()
    assert cost_lower_bound(problem, state.plan) == expected
    assert len(calls) == 1


@pytest.mark.parametrize("robots", [1, 2, 4])
def test_window_base_matches_full_reduction_with_ties(robots):
    from types import SimpleNamespace

    from cuarms.refine.score import time_maxima, _window_base

    generator = torch.Generator().manual_seed(17 + robots)
    rows = torch.randint(0, 5, (robots, 9), generator=generator).float()
    rows[:, 2] = 3.0  # deliberate all-robot tie; argmax must select robot zero
    if robots > 1:
        rows[:2, 6] = 4.0
    base, max_robot, other_max = time_maxima(rows)
    assert int(max_robot[2]) == 0
    times = SimpleNamespace(
        per_robot=rows, base=base, max_robot=max_robot, other_max=other_max
    )
    for robot in range(robots):
        for first, last in ((0, 3), (2, 7), (6, 9)):
            new = torch.randint(
                0, 5, (last - first,), generator=generator
            ).float()
            expected_rows = rows.clone()
            expected_rows[robot, first:last] = new
            got = _window_base(times, robot, slice(first, last), new)
            assert torch.equal(got, expected_rows.amax(dim=0))


def test_refine_funnel_and_exhaustion():
    """Lazy-evaluation semantics on the detour scenario: certified never exceeds
    improving (non-improving candidates are pruned BEFORE certification),
    and the loop terminates by exhaustion or the lower bound — never by
    treading water until the budget expires."""
    problem, sequences = _crossing_state()
    plan = assemble_segments(problem, sequences)
    result = Result(rounds=[], plan=plan, stats=SolveStats(solved=True), segments=sequences)
    fk, validity = _callbacks(problem)
    _, stats = refine(problem, result, fk=fk, validity=validity)
    for label, moves in stats.moves.items():
        assert moves.certified <= moves.improving <= moves.proposed
    assert stats.final_cost < stats.initial_cost  # the detour is reclaimable
    assert stats.final_cost >= stats.lower_bound - 1e-6
    assert stats.reason in ("exhausted", "optimal", "budget")


def test_score_gain_keeps_relocated_fallback_floor():
    """Review repro: assemble's 1-tick-segment fallback relocates a width-1
    manipulation's dwell floor to the PREVIOUS segment — inside an edit
    window ending at that manipulation. gain() must re-derive the edited
    robot's floors from the spliced sequence (an identity edit has gain
    exactly 0), or a phantom dwell-sized gain sorts first every sweep."""
    from cuarms.problem import ManipPrimitive
    from cuarms.refine.moves.base import CertRows, Edit, splice
    from cuarms.refine.score import gain, plan_times

    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    prim = ManipPrimitive(
        agent=0, op=0, entry_node=3, exit_node=3,
        q_trace=roadmap.nodes[3].unsqueeze(0),  # width-1 trace
        min_duration=5.0,
    )
    spec = agent_spec(
        roadmap, 1,
        [Stage(goals=frozenset([3]), manip=prim), Stage(goals=frozenset([3]))],
        config,
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    sequence = [
        Hold(roadmap.nodes[1], 4, 1),
        edge(1, 2),
        edge(2, 3),
        ManipSeg(prim, pad=0),
        Hold(roadmap.nodes[3], 6, 3),
    ]
    plan = assemble_segments(problem, [sequence])
    times = plan_times(problem, [sequence], plan)
    last = 4 + 2 * roadmap.ticks_per_edge  # window ends AT the 1-tick manip
    identity = Edit(
        robot=0,
        first=0,
        last=last,
        replacement=sequence[:3],
        cert=CertRows(ticks=torch.arange(0, last), spheres=torch.zeros(last, 1, 4)),
    )
    predicted = gain(times, problem, plan, sequence, identity)
    candidate = [splice(problem, 0, sequence, identity)]
    actual = plan_cost(problem, plan) - plan_cost(
        problem, assemble_segments(problem, candidate)
    )
    assert abs(predicted - actual) < 1e-4, (predicted, actual)


def test_member_interval_gates_travel_edits():
    """A travel edit that slides robot 1's placement-zone arrival BEFORE the
    pick that removes the object must fail certification (interval-gated
    member check); the same edit arriving after the removal passes."""
    from cuarms.candidates import Edge
    from cuarms.preflight import run_preflight
    from cuarms.refine.moves.base import CertRows, Edit
    from cuarms.spheres import node_pool_index
    from toy import reference_flat_pool
    from toy import add_held_pool, carry_modes, find_edge

    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    prim = pick_primitive(roadmap, anchor=1, op=0, agent=0)
    specs = [
        agent_spec(
            roadmap, 1,
            [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([1]))],
            config, num_modes=2,
        ),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([3]))], config, num_modes=2, agent=1),
    ]
    add_held_pool(specs[0], 0)
    member_spheres = config_spheres(roadmap.nodes[3].unsqueeze(0)).reshape(-1, 4)
    problem = Problem(
        agents=specs,
        modes=carry_modes([2, 1], op=0, carrier=0),
        config=config,
        members=[Member(spheres=member_spheres, produced_by=None, removed_by=0)],
    )
    run_preflight(problem, toy_fk)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    tpe = roadmap.ticks_per_edge
    manip = ManipSeg(prim, pad=8)
    r0_ticks = 1 + manip.ticks
    wait = r0_ticks + 6  # robot 1 arrives well after the pick completes
    total = wait + 2 * tpe
    r0 = [Hold(roadmap.nodes[1], 1, 1), manip, Hold(roadmap.nodes[1], total - r0_ticks, 1)]
    r1 = [Hold(roadmap.nodes[5], wait, 5), edge(5, 4), edge(4, 3)]
    plan = assemble_segments(problem, [r0, r1])
    geometry = build_plan_geometry(problem, [r0, r1], plan)
    completion = plan.stage_completion_ticks[(0, 0)]

    def arrival_edit(d):
        """Slide robot 1's whole travel d ticks earlier, parking d at node 3."""
        pool = reference_flat_pool(problem.agents[1].spheres, None)
        rows, ticks = [], []
        at = wait - d
        for e in (find_edge(roadmap, 5, 4), find_edge(roadmap, 4, 3)):
            rows.append(pool[e * tpe : (e + 1) * tpe]); ticks.extend(range(at, at + tpe)); at += tpe
        rows.append(pool[node_pool_index(roadmap, 3)].unsqueeze(0).expand(d, -1, -1))
        ticks.extend(range(at, at + d))
        return Edit(
            robot=1, first=0, last=total,
            replacement=[Hold(roadmap.nodes[5], wait - d, 5), edge(5, 4), edge(4, 3),
                         Hold(roadmap.nodes[3], d, 3)],
            cert=CertRows(ticks=torch.tensor(ticks), spheres=torch.cat(rows, dim=0)),
        )

    for d, expected in ((16, False), (2, True)):  # before vs after removal
        edit = arrival_edit(d)
        arrival = total - 1 - d
        assert (arrival <= completion) == (not expected)
        ok = certify_edits(
            geometry, 1, edit.cert.spheres,
            torch.zeros(edit.cert.ticks.numel(), dtype=torch.long),
            edit.cert.ticks, 1, problem.config.table.margin,
            member_margin=problem.config.preflight.member_margin,
        )
        assert bool(ok[0]) == expected, f"d={d}: expected {expected}"


def test_certify_sees_a_thin_member_between_ticks():
    """A 5 mm sphere steps 10 cm per tick across a 5 mm rod resting there: no tick touches the
    rod, the travel between two does, so the edit fails certification; 3 cm beside, it passes."""
    from cuarms.refine.geometry import PlanGeometry, TimedSet
    from cuarms.spheres import pad_rows

    rod = torch.tensor([[0.0, 0.0, z, 0.005] for z in (-0.02, 0.0, 0.02)])
    geometry = PlanGeometry(pad_rows(3, 2, "cpu").reshape(3, 2, 1, 4), [TimedSet(rod, 0, 3)], [1, 1])

    def certified(y: float) -> bool:
        rows = torch.tensor([[[x, y, 0.0, 0.005]] for x in (-0.15, -0.05, 0.05)])
        return bool(certify_edits(geometry, 0, rows, torch.zeros(3, dtype=torch.long), torch.arange(3), 1,
                                  0.0, member_margin=-0.001)[0])

    assert not certified(0.0)
    assert certified(0.03)


def test_subroadmap_builder_chains_through_waypoints():
    """Regression (rebuild._small_roadmap wiring): the shortcut chain must
    connect THROUGH each harvested waypoint — degree 2 when a hop subdivides
    — not through a trailing subdivision point that leaves the waypoint a
    degree-1 leaf and shifts the next hop one subdivision short of it."""
    import math as _math

    from cuarms.refine.rebuild import _SubroadmapBuilder

    source = torch.tensor([[0.0, 0.0], [3.0, 0.0]])  # from_node, to_node
    waypoints = [torch.tensor([1.0, 0.0]), torch.tensor([2.0, 0.0])]
    hops = lambda qa, qb: max(1, int(_math.ceil(float((qb - qa).norm()) / 0.5)))
    builder = _SubroadmapBuilder(source, hops)  # 0.5 < hop length
    prev = builder.node(0)
    w_indices = []
    for w in waypoints:
        w_idx = builder.add_waypoint(w)
        builder.add_subdivided_edge(prev, w_idx)
        prev = w_idx
        w_indices.append(w_idx)
    builder.add_subdivided_edge(prev, builder.node(1))

    def degree(idx):
        return sum(1 for a, b in builder.pairs if idx in (a, b))

    for w_idx in w_indices:
        assert degree(w_idx) == 2, f"waypoint {w_idx} has degree {degree(w_idx)}"


def test_rebuild_hops_fn_time_uniform_subdivision():
    """slot > 0 subdivides edges into equal-TIME hops of <= slot seconds
    under the agent's velocity-limited segment time (the seconds currency),
    not equal-distance pieces; 0 keeps the distance rule. max_hop tracks
    the longest hop in radians for ticks_per_edge."""
    from cuarms.config import CostConfig
    from cuarms.cost import CostModel
    from cuarms.refine.rebuild import _SubroadmapBuilder, _hops_fn

    class Spec:
        cost = CostModel(CostConfig(), torch.tensor([1.0, 2.0]))

    qa, qb = torch.tensor([0.0, 0.0]), torch.tensor([3.0, 0.0])
    # segment_time = max(3/1, 0/2) = 3 s; slot 0.5 s -> 6 hops of 0.5 rad.
    hops = _hops_fn(0.5, 10.0, Spec())
    assert hops(qa, qb) == 6
    builder = _SubroadmapBuilder(torch.stack([qa, qb]), hops)
    builder.add_subdivided_edge(builder.node(0), builder.node(1))
    assert len(builder.configs) == 7  # 2 endpoints + 5 interior points
    assert abs(builder.max_hop - 0.5) < 1e-6
    # Distance mode (slot = 0) is untouched: 3 rad / 10 -> 1 hop.
    assert _hops_fn(0.0, 10.0, Spec())(qa, qb) == 1


def test_rebuild_mode_members_reconstruction():
    """Member-domain rebuild support: mode membership is reconstructed from
    the problem alone (completed ops per representative stage tuple) — the
    pick's member rests in mode 0 and is gone in mode 1."""
    problem, _ = _member_state()
    members = problem.mode_members()
    assert members[0] == [0], members  # before the pick: resting
    assert members[1] == [], members  # after: carried away


def test_rebuild_member_flip_window_exemption_is_mode_scoped():
    """The member analogue of the static exempt-hop rule (mrmg: certified=0
    every pass): a fixture member whose clearance to a committed edge sits
    inside the FLIP WINDOW — every parent probe clears it, but the rebuild
    subproblem's resubdivided probe at (0.7, 0) hits it. Without the
    exemption the subproblem drops the committed hop in the very mode the
    incumbent traverses it (the plan becomes unreachable); with it, the
    traversal mode (1, carrying) is forced TRUE while mode 0 keeps the fresh
    rejection — soundness for every motion the plan does not perform."""
    from cuarms.refine.rebuild import _fill_small_pools, _rebuild_problem
    from cuarms.validity import build_validity
    from toy import add_held_pool, carry_modes, find_edge

    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    prim = pick_primitive(roadmap, anchor=1, op=0, agent=0)
    spec = agent_spec(
        roadmap, 1,
        [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))],
        config, num_modes=2,
    )
    add_held_pool(spec, 0)
    # Hit iff distance < 0.1 + 0.1 - allowed penetration (0.001) = 0.199. The
    # nearest parent probe (0.675, 0) sits at 0.1996; the subproblem probe
    # (0.7, 0) at 0.198 — inside the window. The carried object rides 0.2
    # ABOVE the robot, so the held rows stay clear in mode 1.
    fixture = torch.tensor([[0.7, -0.198, 0.0, RADIUS]])
    problem = Problem(
        agents=[spec], modes=carry_modes([2], op=0, carrier=0), config=config,
        members=[Member(spheres=fixture)],
    )
    # The plant is honest: the PARENT verdicts keep edge 2 -> 3 valid.
    parent = build_validity(
        spec.spheres, [fixture], problem.mode_members(), {1: 0},
        allowed_object_penetration=config.preflight.allowed_object_penetration,
    )
    assert bool(parent.edge[find_edge(roadmap, 2, 3)].all())

    # Committed plan: pick at 1, carry 1 -> 2 -> 3 entirely in mode 1.
    r0 = [Hold(roadmap.nodes[1], 1, 1), ManipSeg(prim, pad=1),
          edge_seg(roadmap, 1, 2), edge_seg(roadmap, 2, 3)]
    fk, validity = _callbacks(problem)
    built = _rebuild_problem(problem, [r0], [(r0, [])], validity,
                             slot_seconds=0.0, max_edge=0.11)
    assert built is not None
    small, remaps, exemptions = built
    sub = small.agents[0]
    interior = next(i for i, q in enumerate(sub.roadmap.nodes)
                    if torch.allclose(q, torch.tensor([0.7, 0.0]), atol=1e-4))
    e_in = find_edge(sub.roadmap, remaps[0][2], interior)

    # Pre-fix demonstration: fresh verdicts flip the committed hop invalid
    # in the traversal mode — the incumbent loses its own path.
    _fill_small_pools(small, problem, toy_fk, validity)
    assert not bool(sub.validity.node[interior, 1])
    assert not bool(sub.validity.edge[e_in, 1])

    # Post-fix: 3 forced flips (interior node + the 0.6 -> 0.7 hop forward
    # + the 0.8 -> 0.7 reverse), mode 1 ONLY; mode 0 still rejects.
    exempted = _fill_small_pools(
        small, problem, toy_fk, validity, exempt=exemptions
    )
    assert exempted == 3, exempted
    assert bool(sub.validity.node[interior, 1])
    assert not bool(sub.validity.node[interior, 0])
    assert bool(sub.validity.edge[e_in, 1])
    assert not bool(sub.validity.edge[e_in, 0])

    # Occupied endpoints are exempt in the modes the plan STANDS at them:
    # the pick anchor spans both (arrive mode 0, leave carrying in mode 1) —
    # parent anchor verdicts can carry app-side contact exemptions (mrmg)
    # that a bare re-derivation loses.
    anchor = {(remaps[0][1], 0), (remaps[0][1], 1)}
    assert anchor <= set(map(tuple, exemptions[0].node.tolist()))


def test_rebuild_exemption_modes_follow_peer_schedule():
    """A PEER's manip flips the world mode mid-plan: the joint search mode is
    the joint stage tuple's, not the robot's own. Robot 1 traverses its only
    hop AFTER robot 0's pick completes, so its exemption must carry the
    traversed mode (1) and NOT the peers-at-stage-0 mode (0) — soundness (no
    certificate for a mode the plan never uses) and recovery (the flip window
    lives in the mode it does use) both hang on the plan's own schedule."""
    from cuarms.refine.rebuild import _rebuild_problem
    from toy import carry_modes

    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    prim = pick_primitive(roadmap, anchor=1, op=0, agent=0)
    spec0 = agent_spec(
        roadmap, 1,
        [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))],
        config, num_modes=2,
    )
    spec1 = agent_spec(
        roadmap, 4, [Stage(goals=frozenset([5]))], config, num_modes=2, agent=1
    )
    problem = Problem(
        agents=[spec0, spec1], modes=carry_modes([2, 1], op=0, carrier=0),
        config=config,
    )
    # Lockstep 13 ticks: robot 0's pick completes at tick 4 (flip at 5);
    # robot 1 holds at 4 through the flip, hops 4 -> 5 on ticks [5, 8].
    r0 = [Hold(roadmap.nodes[1], 1, 1), ManipSeg(prim, pad=1),
          edge_seg(roadmap, 1, 2), edge_seg(roadmap, 2, 3)]
    r1 = [Hold(roadmap.nodes[4], 5, 4), edge_seg(roadmap, 4, 5),
          Hold(roadmap.nodes[5], 4, 5)]
    _, validity = _callbacks(problem)
    built = _rebuild_problem(problem, [r0, r1], [(r0, []), (r1, [])], validity,
                             slot_seconds=0.0, max_edge=0.11)
    assert built is not None
    _, remaps, exemptions = built

    # Own-manip attribution unchanged: robot 0 carries its hops in mode 1.
    assert {m for _, m in exemptions[0].edge.tolist()} == {1}
    # Robot 1 has no manips, yet its hop is exempt ONLY in mode 1.
    assert {m for _, m in exemptions[1].edge.tolist()} == {1}
    nodes1 = set(map(tuple, exemptions[1].node.tolist()))
    assert (remaps[1][4], 0) in nodes1 and (remaps[1][4], 1) not in nodes1
    assert (remaps[1][5], 1) in nodes1 and (remaps[1][5], 0) not in nodes1


def test_rebuild_rank_selects_subproblem_policy():
    """rebuild_rank overrides the SUBPROBLEM's beam ranking policy only;
    the empty default inherits the problem's."""
    from cuarms.refine.rebuild import _subproblem_search_config

    problem, _ = _crossing_problem(_refine_config())
    ranked = _subproblem_search_config(
        problem,
        dataclasses.replace(problem.config.refine, rebuild_rank="f"),
        seed=1,
        time_limit=None,
    )
    assert ranked.config.search.rank.policy == "f"
    inherited = _subproblem_search_config(
        problem, problem.config.refine, seed=1, time_limit=None
    )
    assert inherited.config.search.rank.policy == problem.config.search.rank.policy


def test_rebuild_optimize_reaches_subproblem_config():
    """rebuild_optimize (default ON) turns on SearchConfig.optimize for the
    SUBPROBLEM re-solve only; opting out restores the satisficing dive."""
    from cuarms.refine.rebuild import _subproblem_search_config

    problem, _ = _crossing_problem(_refine_config())
    on = _subproblem_search_config(
        problem, problem.config.refine, seed=1, time_limit=None
    )
    assert on.config.search.optimize is True
    assert on.config.search.optimize_weight == 1.0  # default: exact
    off = _subproblem_search_config(
        problem,
        dataclasses.replace(problem.config.refine, rebuild_optimize=False),
        seed=1,
        time_limit=None,
    )
    assert off.config.search.optimize is False
    weighted = _subproblem_search_config(
        problem,
        dataclasses.replace(
            problem.config.refine,
            rebuild_optimize=True, rebuild_optimize_weight=1.5,
        ),
        seed=1,
        time_limit=None,
    )
    assert weighted.config.search.optimize_weight == 1.5


def test_rebuild_optimize_keeps_the_golden_accept():
    """The golden member-rebuild scenario: robot 1 wiggles 5 -> 4 -> 5 for
    no reason, absorbing robot 0's pick dwell under its own motion — the
    hand-built incumbent costs 0.6; the optimal coordination parks robot 1
    (0.2 dwell + 0.3 travel = 0.5). rebuild_optimize runs the subproblem
    DFBnB in its own integer rounds currency (no warm bound — the committed
    plan's seconds are not comparable across tick framings); the accept
    gate is the unchanged exact plan_cost comparison, so the accepting
    case must still land: 0.6 -> 0.5, with the refine-level proven-optimal
    certificate."""
    from cuarms.refine.rebuild import refine_rebuild

    problem, _ = _member_state()
    roadmap = problem.agents[0].roadmap
    prim = problem.agents[0].stages[0].manips[0]
    # 1-tick leading holds align both robots' first motion intervals, so
    # robot 1's full 0.6 s detour is the makespan (the pick floor's window
    # sits under 0.225 s of that motion and adds nothing).
    r0 = [Hold(roadmap.nodes[1], 1, 1), ManipSeg(prim, pad=1), edge_seg(roadmap, 1, 2)]
    r1 = [Hold(roadmap.nodes[5], 1, 5), edge_seg(roadmap, 5, 4), edge_seg(roadmap, 4, 5)]
    refine_cfg = dataclasses.replace(
        problem.config.refine, budget_iterations=4, rebuild_optimize=True
    )
    problem = dataclasses.replace(
        problem, config=dataclasses.replace(problem.config, refine=refine_cfg)
    )
    plan = assemble_segments(problem, [r0, r1])
    result = Result(
        rounds=[], plan=plan, stats=SolveStats(solved=True), segments=[r0, r1]
    )
    fk, validity = _callbacks(problem)
    refined, stats = refine_rebuild(
        problem, result, fk=fk, validity=validity, verbose=False
    )
    assert abs(stats.initial_cost - 0.6) < 1e-6
    assert abs(stats.final_cost - 0.5) < 1e-6
    assert stats.moves["rebuild"].accepted >= 1
    assert stats.reason == "optimal"
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6


def test_rebuild_runs_on_member_domain():
    """End to end on the toy member scenario: refine_rebuild must build the
    small problem with per-mode validity + carry pools (not blanket-True
    rows), run, and never worsen the incumbent."""
    from cuarms.refine.rebuild import refine_rebuild

    problem, sequences = _member_state()
    refine_cfg = dataclasses.replace(problem.config.refine, budget_iterations=4)
    problem = dataclasses.replace(
        problem, config=dataclasses.replace(problem.config, refine=refine_cfg)
    )
    plan = assemble_segments(problem, sequences)
    result = Result(
        rounds=[], plan=plan, stats=SolveStats(solved=True), segments=sequences
    )
    fk, validity = _callbacks(problem)
    refined, stats = refine_rebuild(
        problem, result, fk=fk, validity=validity, verbose=False
    )
    assert stats.final_cost <= stats.initial_cost + 1e-9
    assert refined.plan.paths  # a usable plan came back


def test_rebuild_preflight_failure_is_a_miss_not_a_crash(monkeypatch):
    """Regression (v0.5 grand eval, rb ep6/ep7 + panda_four_bins rows):
    _small_roadmap's uniform-density edge validation can drop a
    committed-path edge and disconnect the subgraph; the subproblem
    re-solve then fails preflight reachability (h=inf). Per the
    _small_roadmap docstring that is "a miss, never a bad plan" —
    refine_rebuild must return the incumbent, not propagate
    PreflightError up through the eval row."""
    import cuarms.refine.rebuild as rebuild_mod
    from cuarms.preflight import PreflightError
    from cuarms.refine.rebuild import refine_rebuild

    problem, _ = _member_state()
    roadmap = problem.agents[0].roadmap
    prim = problem.agents[0].stages[0].manips[0]
    # The golden scenario's slack-carrying incumbent (robot 1 wiggles
    # 5 -> 4 -> 5): cost sits above the lower bound, so the rebuild loop
    # actually builds a subproblem and reaches solve().
    r0 = [Hold(roadmap.nodes[1], 1, 1), ManipSeg(prim, pad=1), edge_seg(roadmap, 1, 2)]
    r1 = [Hold(roadmap.nodes[5], 1, 5), edge_seg(roadmap, 5, 4), edge_seg(roadmap, 4, 5)]
    sequences = [r0, r1]
    refine_cfg = dataclasses.replace(problem.config.refine, budget_iterations=4)
    problem = dataclasses.replace(
        problem, config=dataclasses.replace(problem.config, refine=refine_cfg)
    )
    plan = assemble_segments(problem, sequences)
    result = Result(
        rounds=[], plan=plan, stats=SolveStats(solved=True), segments=sequences
    )
    fk, validity = _callbacks(problem)

    def failing_solve(small, **kwargs):
        raise PreflightError("agent 0 stage chain unreachable from start (h=inf)")

    monkeypatch.setattr(rebuild_mod, "solve", failing_solve)
    refined, stats = refine_rebuild(
        problem, result, fk=fk, validity=validity, verbose=False
    )
    assert refined.plan is result.plan  # incumbent unchanged
    assert stats.reason == "exhausted"
    assert stats.final_cost == stats.initial_cost
    assert stats.moves["rebuild"].accepted == 0


def test_rebuild_committed_edge_survives_thin_collision_window():
    """Regression (rb_40t ep2 s2 / ep8 s3 + rb_10t ep6 s0 pass-1 dead-stop):
    sampled validation admits genuine collision windows narrower than its
    sample spacing, so a committed-path edge can pass the PARENT roadmap's
    validation yet FAIL the subproblem's re-validation at different sample
    offsets. Dropping it disconnects the stage chain, solve() fails
    preflight (h=inf), and the whole refinement used to give up at pass 1.
    Committed-plan hops are validation-exempt (the incumbent must stay
    representable in the solution-restricted subproblem), so the golden
    accept must still land under a poisoned validity that rejects a thin
    window at the middle of robot 0's committed edge 1 -> 2."""
    from cuarms.refine.rebuild import refine_rebuild

    problem, _ = _member_state()
    roadmap = problem.agents[0].roadmap
    prim = problem.agents[0].stages[0].manips[0]
    r0 = [Hold(roadmap.nodes[1], 1, 1), ManipSeg(prim, pad=1), edge_seg(roadmap, 1, 2)]
    r1 = [Hold(roadmap.nodes[5], 1, 5), edge_seg(roadmap, 5, 4), edge_seg(roadmap, 4, 5)]
    refine_cfg = dataclasses.replace(
        problem.config.refine, budget_iterations=4, rebuild_optimize=True
    )
    problem = dataclasses.replace(
        problem, config=dataclasses.replace(problem.config, refine=refine_cfg)
    )
    plan = assemble_segments(problem, [r0, r1])
    result = Result(
        rounds=[], plan=plan, stats=SolveStats(solved=True), segments=[r0, r1]
    )
    fk, validity = _callbacks(problem)
    # Thin genuine collision window at the chord midpoint of edge 1 -> 2:
    # nodes (0.15 away) and the manip trace stay valid; the subproblem's
    # 6-tick sampling lands a sample exactly at the midpoint, so without
    # the exemption the committed edge is deterministically dropped.
    mid = (roadmap.nodes[1] + roadmap.nodes[2]) / 2
    configs_valid = lambda q: (q - mid).norm(dim=1) >= 0.04
    configs_valid.held = validity[0].held
    configs_valid.held_obstacles = validity[0].held_obstacles
    validity[0] = configs_valid
    refined, stats = refine_rebuild(
        problem, result, fk=fk, validity=validity, verbose=False
    )
    assert stats.moves["rebuild"].certified >= 1  # a re-solve actually ran
    assert stats.moves["rebuild"].accepted >= 1, stats.summary()
    assert abs(stats.initial_cost - 0.6) < 1e-6
    assert abs(stats.final_cost - 0.5) < 1e-6
    assert min_separation(refined.plan.paths) >= 2 * RADIUS - 1e-6


def test_sample_ticks_zero_motion_window_yields_nothing():
    """Regression home (v0.5 grand eval, panda_two_rod edit rows): a travel
    window that starts and ends at the SAME config has zero retime-law
    length — the sampler must decline it (None) so no chords are built,
    instead of emitting degenerate rows."""
    from cuarms.config import CostConfig
    from cuarms.cost import CostModel
    from cuarms.refine.moves.shortcut import _sample_ticks

    cost = CostModel(CostConfig(), torch.ones(7))
    assert _sample_ticks(torch.zeros(2, 7), 161, cost) is None
    assert _sample_ticks(torch.zeros(8, 7), 161, cost) is None


def test_rebuild_hold_only_robot_builds_single_node_roadmap():
    """The golden member scenario with robot 1 hold-only (sequence = one
    Hold at its start node): its committed path visits a SINGLE roadmap
    node, so the rebuilt subproblem gives it a one-node roadmap with no
    edges — the only candidate there is Wait at the parked config, which
    is exactly right. Rebuild must not crash (torch.stack on empty configs
    was the failure), and the parked robot must end where it started;
    accept or miss are both acceptable outcomes."""
    from cuarms.refine.rebuild import refine_rebuild

    problem, _ = _member_state()
    roadmap = problem.agents[0].roadmap
    prim = problem.agents[0].stages[0].manips[0]
    manip = ManipSeg(prim, pad=1)
    # Robot 0 detours 1 -> 0 -> 1 -> 2: real travel slack (retiming cannot
    # squeeze it), so cost sits above the lower bound and the rebuild loop
    # actually builds and solves the subproblem.
    r0 = [
        Hold(roadmap.nodes[1], 1, 1),
        manip,
        edge_seg(roadmap, 1, 0),
        edge_seg(roadmap, 0, 1),
        edge_seg(roadmap, 1, 2),
    ]
    total = 1 + manip.ticks + 3 * roadmap.ticks_per_edge
    r1 = [Hold(roadmap.nodes[5], total, 5)]
    refine_cfg = dataclasses.replace(
        problem.config.refine, budget_iterations=4, rebuild_optimize=True
    )
    problem = dataclasses.replace(
        problem, config=dataclasses.replace(problem.config, refine=refine_cfg)
    )
    plan = assemble_segments(problem, [r0, r1])
    result = Result(
        rounds=[], plan=plan, stats=SolveStats(solved=True), segments=[r0, r1]
    )
    fk, validity = _callbacks(problem)
    refined, stats = refine_rebuild(
        problem, result, fk=fk, validity=validity, verbose=False
    )
    assert stats.final_cost <= stats.initial_cost + 1e-9
    assert torch.allclose(refined.plan.paths[1][0], roadmap.nodes[5])
    assert torch.allclose(refined.plan.paths[1][-1], roadmap.nodes[5])


def test_sample_ticks_pins_endpoints_and_dedupes():
    """_sample_ticks returns sorted unique tick indices with both window
    endpoints pinned, spaced by retime-law time."""
    from cuarms.config import CostConfig
    from cuarms.cost import CostModel
    from cuarms.refine.moves.shortcut import _sample_ticks

    cost = CostModel(CostConfig(), torch.ones(2))
    path = torch.tensor([[0.0, 0.0], [1.0, 0.0], [1.5, 0.0], [3.0, 0.0]])
    idx, cum = _sample_ticks(path, 161, cost)
    assert int(idx[0]) == 0 and int(idx[-1]) == path.shape[0] - 1
    assert torch.equal(idx, torch.unique(idx))
    assert abs(float(cum[-1]) - 3.0) < 1e-6


def test_edit_lane_bails_on_interior_travel_stage():
    """Consecutive travel-only stages (the lacam test_multi_goal_stage
    shape — visit a waypoint, then return home): shortcut windows split
    only at ManipSegs, so a home-to-home splice could delete the interior
    goal visit and pass every accept gate (continuity, schedule_ok,
    plan_cost). The edit refiner must refuse loudly at construction."""
    from cuarms.refine.engine import EditRefiner

    roadmap, _ = line_with_siding()
    config = dataclasses.replace(toy_config(), refine=_refine_config())
    assert "shortcut" in config.refine.moves
    specs = [
        agent_spec(
            roadmap, 0,
            [Stage(goals=frozenset([3, 4])), Stage(goals=frozenset([0]))],
            config,
        )
    ]
    problem = Problem(agents=specs, modes=trivial_modes(1, [2]), config=config)
    with pytest.raises(NotImplementedError, match="TRAVEL stage"):
        EditRefiner(problem, toy_fk)


def test_edit_lane_allows_final_travel_stage():
    """A FINAL travel stage (every shipped domain's return-home / target
    visit) stays refinable: window endpoints are pinned by _resample, so
    the final goal visit survives every splice — and a manip stage
    followed by the final travel stage pins its own entry."""
    from cuarms.refine.engine import EditRefiner

    problem, _ = _crossing_problem(_refine_config())
    EditRefiner(problem, toy_fk)  # must not raise
    member_problem, _ = _member_state()  # manip stage + final travel stage
    EditRefiner(member_problem, toy_fk)


def test_rebuild_accept_ships_subproblem_solve_stats(monkeypatch):
    """A rebuild accept swaps the working problem AND the provenance: the
    refined Result's stats must be the accepting subproblem re-solve's,
    not the seed solve's (the golden-accept scenario, sentinel-stamped)."""
    from cuarms.refine.rebuild import refine_rebuild
    import cuarms.refine.rebuild as rebuild_mod

    real = rebuild_mod.solve

    def stamped(small, **kwargs):
        fresh = real(small, **kwargs)
        if fresh.stats.solved:
            fresh.stats.stretched_rounds = 7  # sentinel
        return fresh

    monkeypatch.setattr(rebuild_mod, "solve", stamped)
    problem, _ = _member_state()
    roadmap = problem.agents[0].roadmap
    prim = problem.agents[0].stages[0].manips[0]
    r0 = [Hold(roadmap.nodes[1], 1, 1), ManipSeg(prim, pad=1), edge_seg(roadmap, 1, 2)]
    r1 = [Hold(roadmap.nodes[5], 1, 5), edge_seg(roadmap, 5, 4), edge_seg(roadmap, 4, 5)]
    refine_cfg = dataclasses.replace(problem.config.refine, budget_iterations=4)
    problem = dataclasses.replace(
        problem, config=dataclasses.replace(problem.config, refine=refine_cfg)
    )
    plan = assemble_segments(problem, [r0, r1])
    seed_stats = SolveStats(solved=True)
    result = Result(rounds=[], plan=plan, stats=seed_stats, segments=[r0, r1])
    fk, validity = _callbacks(problem)
    refined, stats = refine_rebuild(
        problem, result, fk=fk, validity=validity, verbose=False
    )
    assert stats.moves["rebuild"].accepted >= 1
    assert refined.stats is not seed_stats
    assert refined.stats.stretched_rounds == 7


def test_setup_seconds_stamped_outside_the_budget_clock(monkeypatch, tmp_path):
    """The seed incumbent's cache build (make_state) runs BEFORE the budget
    clock — stats.setup_seconds carries it separately, the loop clock still
    excludes it, and the final JSONL record ships the new column."""
    import json
    import time

    import cuarms.refine.loop as loop_mod

    real = loop_mod.make_state

    def slow_make_state(*args, **kwargs):
        time.sleep(0.05)
        return real(*args, **kwargs)

    monkeypatch.setattr(loop_mod, "make_state", slow_make_state)
    refine_cfg = dataclasses.replace(
        _refine_config(), budget_iterations=0, log_dir=str(tmp_path)
    )
    problem, _ = _crossing_problem(refine_cfg)
    result = solve(problem, fk_spheres=toy_fk, verbose=False)
    fk, validity = _callbacks(problem)
    _, stats = refine(problem, result, fk=fk, validity=validity,
                      run_id="setup", verbose=False)
    assert stats.setup_seconds >= 0.05
    assert stats.seconds < 0.05  # the loop clock still excludes the build
    records = [json.loads(line)
               for line in (tmp_path / "setup.jsonl").read_text().splitlines()]
    final = next(r for r in records if r.get("type") == "final")
    assert final["setup_seconds"] == round(stats.setup_seconds, 3)


def test_rebuild_anneal_halves_to_the_floor():
    """The annealing knob: converged-but-rejected passes halve the active
    granularity (slot seconds in time mode, edge distance otherwise) and
    never cross the floor; misses reset on a real halving so the give-up
    counter restarts at the finer resolution."""
    import dataclasses

    from cuarms.config import RefineConfig
    from cuarms.refine.rebuild import RebuildRefiner
    from cuarms.problem import Problem, Stage
    from toy import (
        agent_spec, line_with_siding, static_validity as _static_validity,
        toy_fk, toy_config, trivial_modes,
    )

    roadmap, _ = line_with_siding()
    refine = RefineConfig(rebuild_slot_seconds=0.4, rebuild_anneal=0.1)
    config = dataclasses.replace(toy_config(), refine=refine)
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([3]))], config)
    problem = Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config)
    refiner = RebuildRefiner(problem, toy_fk, _static_validity(problem))

    assert refiner.slot_seconds == 0.4 and refiner._can_anneal()
    refiner.misses = 2
    refiner._prepared = object()
    refiner._anneal()
    assert refiner.slot_seconds == 0.2 and refiner.misses == 0
    assert refiner._prepared is None
    refiner.misses = 1
    refiner._anneal()
    assert refiner.slot_seconds == 0.1 and refiner.misses == 0
    refiner.misses = 1
    sentinel = object()
    refiner._prepared = sentinel
    refiner._anneal()  # at the floor: no change, misses keep counting
    assert refiner.slot_seconds == 0.1 and refiner.misses == 1
    assert refiner._prepared is sentinel
    assert not refiner._can_anneal()


def test_rebuild_harvest_cache_is_incumbent_scoped(monkeypatch):
    """Repeated passes reuse exact, immutable harvests until a state swap."""
    import cuarms.refine.rebuild as rebuild_mod

    from cuarms.refine.rebuild import RebuildRefiner, _rebuild_problem
    from cuarms.refine.state import RefineState

    problem, sequences = _crossing_state()
    plan = assemble_segments(problem, sequences)
    fk, validity = _callbacks(problem)
    state = RefineState(
        problem, sequences, plan, fk=fk, validity=validity
    )
    real_harvest = rebuild_mod._harvest_shortcuts
    calls = []

    def record(problem_arg, state_arg, robot):
        assert problem_arg is state_arg.problem
        calls.append((state_arg, robot))
        return real_harvest(problem_arg, state_arg, robot)

    def assert_shortcuts_equal(actual, expected):
        assert len(actual) == len(expected)
        for (actual_sequence, actual_shortcuts), (
            expected_sequence, expected_shortcuts
        ) in zip(actual, expected):
            assert actual_sequence is expected_sequence
            assert len(actual_shortcuts) == len(expected_shortcuts)
            for (actual_from, actual_waypoints, actual_to), (
                expected_from, expected_waypoints, expected_to
            ) in zip(actual_shortcuts, expected_shortcuts):
                assert (actual_from, actual_to) == (expected_from, expected_to)
                assert torch.equal(actual_waypoints, expected_waypoints)

    monkeypatch.setattr(rebuild_mod, "_harvest_shortcuts", record)
    refiner = RebuildRefiner(problem, fk, validity)

    first = refiner._harvest(state)
    second = refiner._harvest(state)
    assert second[0] is first[0]
    assert first[1] > 0  # the planted detour exercises waypoint tensors
    assert first[1] == sum(len(shortcuts) for _, shortcuts in first[0])
    assert len(calls) == problem.num_agents

    fresh = [
        (sequences[robot], real_harvest(problem, state, robot))
        for robot in range(problem.num_agents)
    ]
    assert_shortcuts_equal(first[0], fresh)
    snapshot = [
        (
            sequence,
            [(start, waypoints.clone(), end) for start, waypoints, end in shortcuts],
        )
        for sequence, shortcuts in first[0]
    ]
    assert _rebuild_problem(problem, sequences, first[0], validity) is not None
    assert_shortcuts_equal(first[0], snapshot)

    next_state = RefineState(
        problem, sequences, plan, fk=fk, validity=validity
    )
    refiner._harvest(next_state)
    assert len(calls) == 2 * problem.num_agents


def test_rebuild_batches_shortcut_validity_per_robot():
    from cuarms.refine.rebuild import _harvest_shortcuts
    from cuarms.refine.state import RefineState

    problem, sequences = _crossing_state()
    plan = assemble_segments(problem, sequences)
    fk, validity = _callbacks(problem)
    state = RefineState(problem, sequences, plan, fk=fk, validity=validity)

    batch_calls = 0
    for robot in range(problem.num_agents):
        calls = []
        original = state.validity[robot]

        def counted(configs):
            calls.append(configs.shape[0])
            return original(configs)

        state.validity[robot] = counted
        _harvest_shortcuts(problem, state, robot)
        state.validity[robot] = original
        assert len(calls) <= 1
        batch_calls += len(calls)
    assert batch_calls > 0


def test_shortcut_checks_swept_static_geometry():
    from types import SimpleNamespace

    from cuarms.refine.moves.shortcut import _requests_for_draw, _RobotPool

    problem, roadmap = _crossing_problem(_refine_config())
    prim = pick_primitive(roadmap, anchor=0, op=7)
    calls = []

    class Validity:
        def __call__(self, q):
            return torch.ones(q.shape[0], dtype=torch.bool)

        def held(self, op, spheres):
            assert op == 7
            extra = spheres[:, 0, 3] - prim.held_spheres[0, 3]
            return (spheres[:, 0, 0] - 0.01).abs() > extra + 0.0025

    pool = _RobotPool(
        a=torch.tensor([0]), b=torch.tensor([2]), saving=torch.tensor([1.0]),
        kind=torch.tensor([0]), held=[prim], window_of=torch.tensor([0]), windows=[],
    )
    state = SimpleNamespace(
        problem=problem,
        plan=SimpleNamespace(paths=[torch.tensor([
            [0.0, 0.0], [0.02, 0.0], [0.08, 0.0],
        ])]),
        times=None,
        validity=[Validity()],
        fk=lambda robot, q: calls.append(q.clone()) or toy_fk(robot, q),
    )

    batch, _ = _requests_for_draw(state, 0, pool, [0], {})
    assert batch is None
    assert len(calls) == 1

    class InvalidArm(Validity):
        def arm_valid(self, spheres):
            extra = spheres[:, 0, 3] - RADIUS
            return (spheres[:, 0, 0] - 0.01).abs() > extra + 0.0025

        def held(self, _op, spheres):
            return torch.ones(spheres.shape[0], dtype=torch.bool)

    state.validity = [InvalidArm()]
    calls.clear()
    batch, _ = _requests_for_draw(state, 0, pool, [0], {})
    assert batch is None
    assert len(calls) == 1


def test_shortcut_reuses_checked_fk_rows():
    from types import SimpleNamespace

    from cuarms.refine.moves.shortcut import _requests_for_draw, _RobotPool

    problem, _ = _crossing_problem(_refine_config())
    calls = []
    checked_spheres = []
    arm_calls = []

    class Validity:
        def check_configs(self, q):
            calls.append(q.clone())
            spheres, tools = toy_fk(0, q)
            checked_spheres.append(spheres)
            return SimpleNamespace(
                valid=torch.ones(q.shape[0], dtype=torch.bool),
                spheres=spheres,
                tools=tools,
            )

        def check(self, _q):
            raise AssertionError("shortcut should defer the fixed-scene check")

        def arm_valid(self, spheres):
            arm_calls.append(spheres)
            return torch.ones(spheres.shape[0], dtype=torch.bool)

        def __call__(self, _q):
            raise AssertionError("checked FK should supply validity")

    pool = _RobotPool(
        a=torch.tensor([0]), b=torch.tensor([2]), saving=torch.tensor([1.0]),
        kind=torch.tensor([0]), held=[None], window_of=torch.tensor([0]), windows=[],
    )
    state = SimpleNamespace(
        problem=problem,
        plan=SimpleNamespace(paths=[torch.tensor([
            [0.0, 0.0], [0.02, 0.0], [0.08, 0.0],
        ])]),
        times=None,
        validity=[Validity()],
        fk=lambda *_args: (_ for _ in ()).throw(
            AssertionError("checked FK should supply geometry")
        ),
    )

    batch, _ = _requests_for_draw(state, 0, pool, [0], {})

    assert batch is not None
    assert len(calls) == 1
    assert len(arm_calls) == 1
    assert batch.spheres[0].untyped_storage().data_ptr() == (
        checked_spheres[0].untyped_storage().data_ptr()
    )


def test_rebuild_slot_store_has_one_explicit_granularity_lifetime(monkeypatch):
    from types import SimpleNamespace

    import cuarms.refine.rebuild as rebuild_mod
    from cuarms.refine.rebuild import RebuildRefiner
    from cuarms.refine.state import RefineState

    problem, sequences = _crossing_state()
    plan = assemble_segments(problem, sequences)
    fk, validity = _callbacks(problem)
    state = RefineState(problem, sequences, plan, fk=fk, validity=validity)
    loop = SimpleNamespace(
        incumbent=SimpleNamespace(
            problem=problem, sequences=sequences, state=state
        ),
        started=0.0,
        iteration=1,
        log=SimpleNamespace(write=lambda row: None),
    )
    refiner = RebuildRefiner(problem, fk, validity)
    plans_shortcuts = [(sequence, []) for sequence in sequences]
    monkeypatch.setattr(refiner, "_harvest", lambda actual: (plans_shortcuts, 1))
    builds, fills, solves = [], [], []

    def rebuild(*args, **kwargs):
        builds.append((args, kwargs))
        return problem, [], [None] * problem.num_agents

    def fill(*args, **kwargs):
        fills.append((args, kwargs))
        return 7

    limits = iter((9.0, 4.0, 2.0))

    def fake_solve(small, **kwargs):
        solves.append((small, kwargs["prebuilt_slots"]))
        return Result(
            rounds=[],
            plan=plan,
            stats=SolveStats(solved=False, termination="exhausted"),
        )

    monkeypatch.setattr(rebuild_mod, "_rebuild_problem", rebuild)
    monkeypatch.setattr(rebuild_mod, "_fill_small_pools", fill)
    monkeypatch.setattr(rebuild_mod, "solve_time_limit", lambda *args: next(limits))
    monkeypatch.setattr(rebuild_mod, "solve", fake_solve)

    first = refiner.step(loop)
    second = refiner.step(loop)
    assert len(builds) == len(fills) == 1
    assert first.meta["member_exempt"] == second.meta["member_exempt"] == 7
    assert [call[0].config.search.seed for call in solves[:2]] == [1, 2]
    assert [call[0].config.search.time_limit for call in solves[:2]] == [9.0, 4.0]
    assert solves[0][0] is not solves[1][0]
    assert solves[0][1] is solves[1][1]

    refiner.on_accept(loop, SimpleNamespace(), own=False)
    assert refiner._prepared is None
    third = refiner.step(loop)
    assert third.meta["member_exempt"] == 7
    assert len(builds) == len(fills) == 2
    assert solves[2][0].config.search.seed == 3
    assert solves[2][0].config.search.time_limit == 2.0
    assert solves[2][1] is not solves[1][1]


def _speedup_plant():
    """Robot 0: manip, a travel window with a planted siding detour, a second
    manip (requires + floor), and a trailing hold. Robot 1 shuttles the far
    end of the line for the whole horizon, so robot 0's mid-plan holds stay
    expensive — only sliding the suffix earlier (speedup) reduces the exact
    cost; park and rescale cannot."""
    from cuarms.preflight import run_preflight
    from cuarms.refine import make_state
    from toy import add_held_pool, carry_modes

    roadmap, siding = line_with_siding()
    base = toy_config()
    config = dataclasses.replace(
        base,
        # Sum-of-costs weight matches the benches: the speedup gain IS the
        # earlier completion, which a makespan-only currency cannot see.
        cost=dataclasses.replace(base.cost, weights=(1.0, 1.0, 0.1)),
        refine=dataclasses.replace(_refine_config(), moves=("shortcut",)),
    )
    prim0 = pick_primitive(roadmap, anchor=1, op=0, agent=0)
    prim1 = pick_primitive(roadmap, anchor=3, op=1, agent=0)
    specs = [
        agent_spec(
            roadmap,
            1,
            [
                Stage(goals=frozenset([1]), manip=prim0),
                Stage(goals=frozenset([3]), manip=prim1, requires=frozenset([0])),
                Stage(goals=frozenset([1])),  # return home, as the benches do
            ],
            config,
            num_modes=2,
        ),
        agent_spec(
            roadmap, 5, [Stage(goals=frozenset([5]))], config, agent=1,
            num_modes=2,
        ),
    ]
    add_held_pool(specs[0], 0)
    problem = Problem(
        agents=specs, modes=carry_modes([3, 1], op=0, carrier=0), config=config
    )
    run_preflight(problem, toy_fk)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    tpe = roadmap.ticks_per_edge
    r0 = [
        Hold(roadmap.nodes[1], 4, 1),
        ManipSeg(prim0, pad=2),
        edge(1, 2),
        edge(2, 3),
        edge(3, siding),
        edge(siding, 3),
        ManipSeg(prim1, pad=0),
        edge(3, 2),
        edge(2, 1),
        Hold(roadmap.nodes[1], 4, 1),
    ]
    total = 4 + (prim0.ticks + 2) + 4 * tpe + prim1.ticks + 2 * tpe + 4
    pairs = total // (2 * tpe)
    r1 = [edge(5, 4), edge(4, 5)] * pairs
    if total - pairs * 2 * tpe:
        r1.append(Hold(roadmap.nodes[5], total - pairs * 2 * tpe, 5))
    plan = assemble_segments(problem, [r0, r1])
    fk, validity = _callbacks(problem)
    return problem, make_state(
        problem, [r0, r1], fk=fk, validity=validity, plan=plan
    )


def test_speedup_compresses_window_and_slides_suffix():
    """The speedup variant replaces the detour window with the shortest chain
    AND moves the suffix d ticks earlier: the second manip completes d ticks
    sooner, the spliced sequence is tick-preserving, and the certification
    rows match a brute-force reconstruction bit for bit."""
    from cuarms.refine.moves import shortcut as shortcut_move
    from cuarms.refine.moves.base import (
        materialize_cert_rows,
        op_completion_ticks_of_sequence,
        splice,
    )
    from cuarms.spheres import pad_rows

    problem, state = _speedup_plant()
    edits = shortcut_move.propose(
        problem, state, torch.Generator().manual_seed(0), {}
    )
    prioritized = [
        e for e in edits
        if e.meta.get("variant") == "prioritized" and e.robot == 0
    ]
    assert prioritized, "the planted detour must yield a prioritized edit"
    edit = prioritized[0]
    first, last = edit.meta["chord"]
    length = edit.replacement[0].q_ticks.shape[0]
    d = (last - first) - length
    assert d >= 1
    total = state.geometry.ticks
    assert edit.first == first and edit.last == total

    spliced = splice(problem, 0, state.sequences[0], edit)
    old = op_completion_ticks_of_sequence(problem, 0, state.sequences[0])
    new = op_completion_ticks_of_sequence(problem, 0, spliced)
    assert new[0] == old[0]  # the manip before the window does not move
    assert new[1] == old[1] - d  # the suffix manip completes d ticks earlier

    # Brute-force expected rows: compressed window, then the incumbent's own
    # suffix rows (manip sweeps re-blocked) slid d earlier, then the park.
    rows = materialize_cert_rows(edit)
    own = state.geometry.per_tick[:, 0]
    final_spheres = edit.replacement[-1].spheres
    if final_spheres is None:
        node = edit.replacement[-1].node
        held = None
        from cuarms.refine.geometry import held_after_manips
        from cuarms.spheres import pool_node_row

        held = held_after_manips(problem, 0)[-1]
        final_spheres = pool_node_row(problem.agents[0].spheres, held, node)
    from cuarms.segments import sequence_boundaries

    window_spheres = edit.replacement[0].spheres
    bounds = sequence_boundaries(problem, 0, state.sequences[0])
    spans = [
        (at, seg_last, segment.prim)
        for segment, at, seg_last in zip(state.sequences[0], bounds, bounds[1:])
        if isinstance(segment, ManipSeg) and at >= last
    ]
    width = int(rows.spheres.shape[1])
    expected = pad_rows(total - first, width, own.device)
    expected_ops = torch.full((total - first,), -1, dtype=torch.long)
    expected[:length, : window_spheres.shape[1]] = window_spheres
    suffix = slice(length, length + total - last)
    expected[suffix, : own.shape[1]] = own[last:total]
    for span_first, span_last, prim in spans:
        swept = prim.swept.to(own.device)
        block = slice(length + span_first - last, length + span_last - last)
        expected[block] = pad_rows(span_last - span_first, width, own.device)
        expected[block, : swept.shape[0]] = swept
        expected_ops[block] = prim.op
    expected[length + total - last :, : final_spheres.shape[0]] = final_spheres.to(
        own.device
    )
    assert torch.equal(rows.ticks, torch.arange(first, total))
    assert torch.equal(rows.spheres, expected)
    assert torch.equal(rows.manip_op, expected_ops)


def _speedup_incumbent():
    from cuarms.refine.loop import Incumbent

    problem, state = _speedup_plant()
    return problem, state, Incumbent(
        problem=problem,
        sequences=[list(s) for s in state.sequences],
        plan=state.plan,
        rounds=[],
        solve_stats=SolveStats(solved=True),
        cost=plan_cost(problem, state.plan),
        fk=state.fk,
        validity=state.validity,
    )


def _certify_separately(incumbent, edits):
    """Reference path: certify one robot group at a time."""
    from cuarms.refine import engine
    from cuarms.refine.geometry import batch_cert_rows, certify_edits

    problem = incumbent.problem
    verdicts = [False] * len(edits)
    by_robot = {}
    for index, edit in enumerate(edits):
        by_robot.setdefault(edit.robot, []).append(index)
    for robot, indices in by_robot.items():
        group = [edits[index] for index in indices]
        spheres, edit_of, tick_of, manip_op = batch_cert_rows(group)
        shifts = [
            engine._edit_shifts(
                problem, robot, incumbent.sequences[robot], edits[index]
            )
            for index in indices
        ]
        ok = certify_edits(
            incumbent.state.geometry,
            robot,
            spheres,
            edit_of,
            tick_of,
            len(group),
            problem.config.table.margin,
            member_margin=problem.config.preflight.member_margin,
            manip_op=manip_op,
            completion_shifts=shifts,
        ).cpu().tolist()
        for index, good in zip(indices, ok):
            verdicts[index] = bool(good)
    return verdicts


def _cross_ok(member, partner, margin):
    """Reference path: check two edits directly at neighboring ticks."""
    from cuarms.overlap import overlap_per_tick
    from cuarms.refine.moves.base import materialize_cert_rows
    from cuarms.spheres import pad_rows

    member_rows = materialize_cert_rows(member)
    partner_rows = materialize_cert_rows(partner)
    member_first = int(member_rows.ticks[0])
    partner_first = int(partner_rows.ticks[0])
    for shift in (-1, 0, 1):
        first = max(member_first, partner_first + shift)
        last = min(
            int(member_rows.ticks[-1]), int(partner_rows.ticks[-1]) + shift
        ) + 1
        if last <= first:
            continue
        left = member_rows.spheres[
            first - member_first : last - member_first
        ]
        right = partner_rows.spheres[
            first - shift - partner_first : last - shift - partner_first
        ].to(left.device)
        width = max(left.shape[1], right.shape[1])
        left_padded = pad_rows(left.shape[0], width, left.device)
        right_padded = pad_rows(right.shape[0], width, right.device)
        left_padded[:, : left.shape[1]] = left
        right_padded[:, : right.shape[1]] = right
        if bool(
            overlap_per_tick(
                left_padded.unsqueeze(0), right_padded.unsqueeze(0), margin
            ).any()
        ):
            return False
    return True


def test_speedup_edit_passes_exact_gate_against_busy_peer():
    """The speedup edit certifies against the shuttling peer, survives
    continuity and schedule checks, and strictly improves the exact cost —
    the gain a mid-window park cannot realize while the peer keeps moving."""
    from cuarms.refine import engine as engine_mod
    from cuarms.refine.moves import shortcut as shortcut_move

    problem, state, incumbent = _speedup_incumbent()
    edits = shortcut_move.propose(
        problem, incumbent.state, torch.Generator().manual_seed(0), {}
    )
    prioritized = [e for e in edits if e.meta.get("variant") == "prioritized"
                   and e.robot == 0]
    assert prioritized
    edit = prioritized[0]
    proposed_storage = edit.replacement[0].spheres.untyped_storage().data_ptr()
    ok_mask = _certify_separately(incumbent, [edit])
    assert ok_mask == [True]
    winner, mispredicted = engine_mod._accept_sets(
        incumbent, [edit], ok_mask, torch.Generator().manual_seed(0), {}
    )
    assert mispredicted == 0
    assert winner is not None, "the prioritized edit must beat the incumbent"
    robot, _, sequences, _, new_cost, _ = winner
    assert robot == 0 and new_cost < incumbent.cost
    assert any(segment is edit.replacement[0] for segment in sequences[robot])
    assert edit.replacement[0].spheres.untyped_storage().data_ptr() != proposed_storage


def test_batch_accept_combines_cross_robot_edits():
    """One iteration accepts several certified edits at once — robot 1's
    shuttle collapses to a park while robot 0's window edits land in the
    same exact-gated candidate."""
    from cuarms.refine import engine as engine_mod
    problem, state, incumbent = _speedup_incumbent()
    edits = engine_mod._propose_priced(
        incumbent, torch.Generator().manual_seed(0), {}, {}
    )
    ok_mask = _certify_separately(incumbent, edits)
    assert any(ok_mask)
    meta = {}
    winner, _ = engine_mod._accept_sets(
        incumbent, edits, ok_mask, torch.Generator().manual_seed(0), meta
    )
    assert winner is not None
    assert winner[4] < incumbent.cost
    assert meta.get("batch_accepted", 0) >= 1


def test_draw_sets_disjoint_and_greedy_maximal():
    """Selection's ONE validity rule: every drawn set's spans are pairwise
    disjoint on the global tick axis. At p=1.0 the scan reproduces the
    classic end-greedy maximal interval schedule exactly."""
    import numpy as np

    from cuarms.refine.select import draw_sets

    rng = torch.Generator().manual_seed(3)
    starts = torch.randint(0, 150, (80,), generator=rng).numpy()
    ends = starts + torch.randint(2, 60, (80,), generator=rng).numpy()
    kept = draw_sets(starts, ends, 16, 0.7, rng)
    for row in kept:
        spans = sorted(
            (int(starts[k]), int(ends[k])) for k in np.nonzero(row)[0]
        )
        assert all(a_end <= b_start for (_, a_end), (b_start, _)
                   in zip(spans, spans[1:]))
    greedy, frontier = [], 0
    for k in np.argsort(ends, kind="stable"):
        if starts[k] >= frontier:
            greedy.append(k)
            frontier = ends[k]
    maximal = draw_sets(starts, ends, 1, 1.0, rng)
    assert sorted(np.nonzero(maximal[0])[0].tolist()) == sorted(greedy)


def _overlapping_cross_pairs(edits, cap: int = 24) -> list[list[int]]:
    """Deterministic cross-robot pairs with overlapping tick spans — the
    oracle's own candidate source (production only certifies the sampler's
    member lists)."""
    pairs = []
    for k1 in range(len(edits)):
        for k2 in range(k1 + 1, len(edits)):
            a, b = edits[k1], edits[k2]
            if a.robot == b.robot:
                continue
            if a.first < b.last and b.first < a.last:
                pairs.append([k1, k2])
            if len(pairs) >= cap:
                return pairs
    return pairs


def test_select_sets_pricing_matches_exact_plan_cost():
    """Oracle: every ranked set's predicted cost equals the exact
    splice+assemble plan_cost within the gate's drift budget (adjacent
    same-robot chords share a zero-motion seam, priced exactly)."""
    from cuarms.refine import engine as engine_mod
    from cuarms.refine.score import price_edit_replacements
    from cuarms.refine.select import select_sets
    from cuarms.refine.moves import shortcut as shortcut_move
    from cuarms.refine.moves.base import splice
    from cuarms.refine.stats import plan_cost as exact_plan_cost

    problem, state, incumbent = _speedup_incumbent()
    edits = shortcut_move.propose(
        problem, incumbent.state, torch.Generator().manual_seed(0), {}
    )
    price_edit_replacements(problem, incumbent.plan, edits)
    all_candidates = [[k] for k in range(len(edits))]
    all_candidates += _overlapping_cross_pairs(edits)
    ok = engine_mod.certify_candidates(incumbent, edits, all_candidates)
    candidates = [c for c, good in zip(all_candidates, ok) if good]
    ranked = select_sets(
        problem, incumbent.state.times, incumbent.plan, incumbent.sequences,
        edits, candidates, torch.Generator().manual_seed(1), {},
    )
    assert ranked, "certified candidates must yield sets"
    checked = 0
    for members, predicted, _ in ranked[:6]:
        candidate = list(incumbent.sequences)
        for j in members:
            candidate[edits[j].robot] = splice(
                problem, edits[j].robot, candidate[edits[j].robot], edits[j]
            )
        exact = exact_plan_cost(problem, assemble_segments(problem, candidate))
        assert predicted >= exact - 1e-5, (predicted, exact)
        assert abs(predicted - exact) < 1e-3 * max(1.0, exact), (
            predicted, exact, [edits[j].meta for j in members],
        )
        checked += 1
    assert checked >= 2


def test_prioritized_accept_moves_suffix_manip_earlier():
    """End-to-end refine on the busy-peer plant with geometric chords
    screened out (min_saving): the prioritized slide is then the only way
    to realize the gain, so the second manip must complete earlier. (With
    chords enabled the refiner instead collapses the peer's shuttle, which
    empties the in-between ticks and makes the slide worthless — a strictly
    better outcome covered by the pricing/accept tests above.)"""
    from cuarms.refine.moves.base import op_completion_ticks_of_sequence

    problem, state = _speedup_plant()
    problem = dataclasses.replace(
        problem,
        config=dataclasses.replace(
            problem.config,
            refine=dataclasses.replace(problem.config.refine, min_saving=1e9),
        ),
    )
    sequences = state.sequences
    plan = state.plan
    result = Result(
        rounds=[], plan=plan, stats=SolveStats(solved=True), segments=sequences
    )
    fk, validity = _callbacks(problem)
    refined, stats = refine(problem, result, fk=fk, validity=validity)
    assert stats.final_cost < stats.initial_cost
    old = op_completion_ticks_of_sequence(problem, 0, sequences[0])
    new = op_completion_ticks_of_sequence(problem, 0, refined.segments[0])
    assert new[1] < old[1], "suffix manip must complete earlier"


def test_curve_metric_samples_application_cost_at_every_accept(monkeypatch, tmp_path):
    from cuarms.refine import run_refinement
    from cuarms.refine.loop import Incumbent
    from cuarms.retime import plan_seconds
    import json

    problem, state = _speedup_plant()
    result = Result(
        rounds=[], plan=state.plan, stats=SolveStats(solved=True),
        segments=state.sequences,
    )
    fk, validity = _callbacks(problem)

    def path_length(paths):
        return sum(
            float((path[1:] - path[:-1]).norm(dim=-1).sum())
            for path in paths
        )

    problem = dataclasses.replace(
        problem, config=dataclasses.replace(
            problem.config, refine=dataclasses.replace(
                problem.config.refine, log_dir=str(tmp_path)
            )
        )
    )
    actual_makespans = [plan_seconds(state.plan, [s.cost for s in problem.agents])[0]]
    commit = Incumbent.commit

    def check_commit(incumbent, step):
        commit(incumbent, step)
        actual_makespans.append(plan_seconds(
            incumbent.plan, [s.cost for s in incumbent.problem.agents]
        )[0])

    monkeypatch.setattr(Incumbent, "commit", check_commit)

    refined, stats = run_refinement(
        problem, result, fk=fk, validity=validity,
        curve_metric=path_length,
    )

    assert stats.final_cost < stats.initial_cost
    assert len(stats.metric_curve) == len(stats.curve) + 1
    times = [time for time, _ in stats.metric_curve]
    assert times[0] == 0.0 and times == sorted(times)
    assert stats.metric_curve[-1][1] == pytest.approx(
        path_length(refined.plan.paths)
    )
    assert "metric_curve" in stats.as_row()
    assert len(stats.makespan_curve) == len(stats.curve) + 1
    assert [m for _, m in stats.makespan_curve] == pytest.approx(actual_makespans)
    plan_curve = stats.as_row()["plan_curve"]
    assert [p["cost"] for p in plan_curve] == [stats.initial_cost, *[c for _, c in stats.curve]]
    assert [p["makespan"] for p in plan_curve] == pytest.approx(actual_makespans)
    assert [p["seconds"] for p in plan_curve] == [t for t, _ in stats.makespan_curve]
    assert stats.started_at > 0
    makespan_times = [t for t, _ in stats.makespan_curve]
    assert makespan_times[0] == 0 and makespan_times == sorted(makespan_times)
    log_path = next(tmp_path.glob("*.jsonl"))
    records = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert records[-1]["makespan_curve"] == [list(p) for p in stats.as_row()["makespan_curve"]]
    assert all("incumbent_makespan" in r for r in records if r["type"] == "iter")


def test_every_built_row_is_incumbent_or_statically_screened():
    """Regression: the closed-form SLOW pacing and identity resamples emit
    phases BETWEEN the enumeration screen's samples; shipping them without
    a validity check put real obstacle penetration into refined roboballet
    plans (up to 2.3 cm vs the 6 mm rail). Contract: every row of every
    proposed edit is an incumbent path row or was approved by a static
    validity call."""
    from cuarms.refine.moves import shortcut as shortcut_move

    problem, state = _speedup_plant()
    approved: list[torch.Tensor] = []

    def spy(fn):
        def wrapped(q):
            out = fn(q)
            approved.append(q[out.cpu()])
            return out
        wrapped.held = fn.held
        return wrapped

    for robot in range(len(state.validity)):
        state.validity[robot] = spy(state.validity[robot])
    edits = shortcut_move.propose(
        problem, state, torch.Generator().manual_seed(0), {}
    )
    assert edits
    screened = torch.cat(approved)
    checked = 0
    for edit in edits:
        free = edit.replacement[0]
        if not isinstance(free, Free):
            continue
        rows = free.q_ticks
        allowed = torch.cat([state.plan.paths[edit.robot], screened])
        # Exact chebyshev min-distance: cdist's mm-mode cancellation noise
        # (~3e-4 at these magnitudes) would drown the contract.
        nearest = (
            (rows.unsqueeze(1) - allowed.unsqueeze(0)).abs().amax(-1).amin(1)
        )
        assert float(nearest.max()) < 1e-6, (
            edit.meta, float(nearest.max()),
        )
        checked += 1
    assert checked >= 8


def test_closed_form_pacing_obeys_step_and_endpoint_bounds():
    """Both pacings are closed-form: FULL never exceeds
    tick_step per tick and lands exactly on the endpoints; SLOW
    spreads the chord uniformly over its whole span."""
    from cuarms.refine.moves import shortcut as shortcut_move

    problem, state = _speedup_plant()
    tick_step = problem.config.roadmap.tick_step
    edits = shortcut_move.propose(
        problem, state, torch.Generator().manual_seed(0), {}
    )
    assert edits
    checked = 0
    for edit in edits:
        free = edit.replacement[0]
        if not isinstance(free, Free) or free.q_ticks.shape[0] < 2:
            continue
        steps = (free.q_ticks[1:] - free.q_ticks[:-1]).abs().amax(-1)
        assert float(steps.max()) <= tick_step + 1e-5, edit.meta
        span = edit.last - edit.first
        if free.q_ticks.shape[0] == span and steps.numel() > 1:
            # SLOW: uniform spread (equal steps along the line).
            assert float((steps - steps.mean()).abs().max()) <= tick_step
        checked += 1
    assert checked >= 4


def test_ride_pacing_moves_with_the_other_robots():
    """RIDE paces a polyline within the time the other robots already spend per tick, converting
    their seconds to radians at the polyline's slowest pace: no tick takes longer than the
    others' when their time covers the motion, steps stay within tick_step, the endpoints are
    exact, and its ticks cost no more than SLOW or FULL pacing. Where the others' time never
    slows it (still or saturating peers), its pacing is FULL's and it is not proposed."""
    from cuarms.config import CostConfig
    from cuarms.cost import CostModel
    from cuarms.refine.moves.shortcut import _ride_rows

    # Joint 0 at 2 rad/s, joint 1 at 0.5 rad/s: the polyline's legs cost 0.5 and 2 s per radian.
    cost = CostModel(CostConfig(retime_law="max_joint_time"), torch.tensor([2.0, 0.5]))
    tick_step = 0.05
    polyline = torch.tensor([[0.0, 0.0], [0.1, 0.0], [0.1, 0.1]])
    free = torch.tensor([0.02] * 20 + [0.0] * 4)  # the others' seconds per tick: 0.4 s = 0.2 rad

    def ride(free):
        rides, _, rows = _ride_rows(polyline[None], torch.tensor([len(polyline)]), free[None],
                                    torch.tensor([len(free)]), tick_step, cost)
        return rows if bool(rides[0]) else None

    rows = ride(free)
    own = cost.segment_time(rows[:-1], rows[1:])
    assert torch.equal(rows[0], polyline[0]) and torch.equal(rows[-1], polyline[-1])
    assert float((rows[1:] - rows[:-1]).abs().amax(-1).max()) <= tick_step + 1e-6
    assert bool((own <= free[:len(own)] + 1e-6).all())  # no tick outlasts the others'

    def tick_cost(q):  # each tick costs its slowest robot; the polyline holds after arriving
        own = cost.segment_time(q[:-1], q[1:])
        return float(torch.maximum(torch.cat([own, torch.zeros(len(free) - len(own))]), free).sum())

    def along(count):
        return torch.stack([torch.tensor([min(x, 0.1), max(x - 0.1, 0.0)])
                            for x in torch.linspace(0.0, 0.2, count).tolist()])

    full, slow = along(5), along(len(free) + 1)
    assert tick_cost(rows) <= min(tick_cost(full), tick_cost(slow)) + 1e-6
    assert tick_cost(rows) < tick_cost(full) - 1e-3
    assert ride(torch.zeros(len(free))) is None  # still peers
    assert ride(torch.ones(len(free))) is None  # saturating peers


def test_ride_edits_hold_their_span_and_never_slide():
    """RIDE requests become path edits tagged with their pacing: the motion, then a hold to the
    span's end. Only FULL and collapse requests slide the robot's later plan (prioritized)."""
    from cuarms.refine.moves import shortcut

    problem, state = _speedup_plant()
    edits = shortcut.propose(problem, state, torch.Generator().manual_seed(0), {})
    ride = [edit for edit in edits if edit.meta["pacing"] == "ride"]
    assert ride and all(edit.meta["variant"] == "path" for edit in ride)
    for edit in ride:
        motion, *hold = edit.replacement
        assert motion.q_ticks.shape[0] + sum(h.ticks for h in hold) == edit.last - edit.first
    slides = {edit.meta["pacing"] for edit in edits if edit.meta["variant"] == "prioritized"}
    assert slides <= {"full", "collapse"}


def test_paced_variant_frees_arrival_under_a_busy_peer():
    """The plant's robot 0 window compresses under robot 1's clock: a paced
    edit must be proposed, certify, and pass the exact gate; the shuttling
    peer's ticks pay for the motion, so cost strictly improves."""
    from cuarms.refine import engine as engine_mod
    from cuarms.refine.moves import shortcut as shortcut_move

    problem, state, incumbent = _speedup_incumbent()
    edits = shortcut_move.propose(
        problem, incumbent.state, torch.Generator().manual_seed(0), {}
    )
    from cuarms.refine.score import price_edit_replacements

    paced = [e for e in edits if e.meta.get("variant") == "path" and e.robot == 0]
    assert paced, "the window must yield path edits"
    price_edit_replacements(problem, incumbent.plan, paced)
    ok_mask = _certify_separately(incumbent, paced)
    assert any(ok_mask)
    winner, _ = engine_mod._accept_sets(
        incumbent, paced, ok_mask, torch.Generator().manual_seed(0), {}
    )
    assert winner is not None and winner[4] < incumbent.cost


def test_candidate_floors_fast_path_matches_splice_for_window_local_edits():
    """A window-local edit (no ManipSeg in the replacement) cannot move any
    floor: the fast path must return the same floors the spliced recompute
    would — verified against the brute-force path on real paced edits."""
    from cuarms.refine.moves import shortcut as shortcut_move
    from cuarms.refine.moves.base import splice
    from cuarms.refine.score import _candidate_floors, robot_floors
    from cuarms.segments import ManipSeg as _ManipSeg

    problem, state, incumbent = _speedup_incumbent()
    edits = shortcut_move.propose(
        problem, incumbent.state, torch.Generator().manual_seed(0), {}
    )
    times = incumbent.state.times
    checked = 0
    for edit in edits:
        if any(isinstance(s, _ManipSeg) for s in edit.replacement):
            continue
        fast = _candidate_floors(times, problem, edit.robot,
                                 incumbent.sequences[edit.robot], edit)
        brute = [f for owner, f in times.floors if owner != edit.robot]
        brute += robot_floors(
            problem, edit.robot,
            splice(problem, edit.robot, incumbent.sequences[edit.robot], edit),
        )
        assert [(f.first, f.last, f.seconds, f.paced) for f in fast] == \
               [(f.first, f.last, f.seconds, f.paced) for f in brute]
        checked += 1
    assert checked, "no window-local edits to verify"


def test_mid_edge_splice_is_identity_on_path_and_geometry():
    """Oracle for the Edge mid-slice: an identity edit whose span cuts an
    Edge segment mid-way (while CARRYING a held object) must reproduce the
    incumbent bit-for-bit — configs from roadmap.edge_ticks, sphere rows
    from the held-composed pool — in both the assembled path and the plan
    geometry."""
    from cuarms.refine.geometry import held_after_manips, held_at
    from cuarms.refine.moves.base import CertRows, Edit, splice
    from cuarms.segments import sequence_boundaries
    from cuarms.spheres import pool_edge_rows

    problem, sequences = _member_state()
    plan = assemble_segments(problem, sequences)
    geometry = build_plan_geometry(problem, sequences, plan)

    bounds = sequence_boundaries(problem, 0, sequences[0])
    edge_index = next(
        i for i, seg in enumerate(sequences[0]) if hasattr(seg, "edge")
    )
    edge_first, edge_last = bounds[edge_index], bounds[edge_index + 1]
    assert edge_last - edge_first >= 4, "toy edge must allow interior cuts"
    first, last = edge_first + 1, edge_last - 1

    held_of = held_after_manips(problem, 0)
    held = held_at(held_of, 1)  # one manip (the pick) precedes the edge
    assert held is not None, "the fixture must slice a held-carrying edge"
    edge_id = sequences[0][edge_index].edge
    pool = pool_edge_rows(problem.agents[0].spheres, held, edge_id)
    replacement = Free(
        q_ticks=plan.paths[0][first:last].clone(),
        spheres=pool[first - edge_first : last - edge_first].clone(),
    )
    edit = Edit(robot=0, first=first, last=last, replacement=[replacement],
                cert=CertRows(ticks=torch.arange(first, last),
                              spheres=replacement.spheres))

    spliced = splice(problem, 0, sequences[0], edit)
    head, tail = spliced[edge_index], spliced[edge_index + 2]
    assert isinstance(head, Free) and isinstance(tail, Free)
    assert torch.equal(head.q_ticks, problem.agents[0].roadmap.edge_ticks[edge_id][:1])
    assert torch.equal(head.spheres, pool[:1])
    assert torch.equal(tail.spheres, pool[-1:])

    new_plan = assemble_segments(problem, [spliced, sequences[1]])
    assert torch.equal(new_plan.paths[0], plan.paths[0])
    assert new_plan.time_floors == plan.time_floors
    new_geometry = build_plan_geometry(problem, [spliced, sequences[1]], plan)
    assert torch.equal(new_geometry.per_tick, geometry.per_tick)


def test_proposed_motion_is_statically_validated_with_sparse_samples():
    """Reviewer finding (shipped-collision class): with sparse sampling the
    identity re-pace cuts corners between samples; every candidate family
    must pass the static screen. Arch fixture: the route arcs over a
    blocked region, the straight cut runs through it — no proposal may
    ship configs inside."""
    from cuarms.config import RoadmapConfig
    from cuarms.refine import make_state
    from cuarms.refine.moves import shortcut as shortcut_move
    from cuarms.roadmap import build_roadmap
    from toy import agent_spec, toy_fk, toy_config

    arch = torch.tensor([[0.0, 0.0], [0.3, 0.35], [0.6, 0.0]])
    roadmap = build_roadmap(
        arch, torch.zeros((0, 2)),
        lambda q: torch.ones(q.shape[0], dtype=torch.bool),
        RoadmapConfig(num_nodes=0, knn=2, max_edge_distance=0.5,
                      tick_step=0.09),
    )
    config = dataclasses.replace(
        toy_config(),
        refine=dataclasses.replace(_refine_config(), num_samples=2),
    )
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([2]))], config)
    problem = Problem(
        agents=[spec], modes=trivial_modes(1, [1]), config=config
    )

    def edge(u, v):
        return edge_seg(roadmap, u, v)

    sequences = [[Hold(roadmap.nodes[0], 1, 0), edge(0, 1), edge(1, 2),
                  Hold(roadmap.nodes[2], 4, 2)]]
    plan = assemble_segments(problem, sequences)

    blocked_at = torch.tensor([0.3, 0.05])

    def validity(configs: torch.Tensor) -> torch.Tensor:
        return (configs - blocked_at).abs().amax(-1) >= 0.12

    state = make_state(problem, sequences, plan, toy_fk, [validity])
    state.problem = problem
    meta: dict = {}
    edits = shortcut_move.propose(
        problem, state, torch.Generator().manual_seed(0), meta
    )
    assert meta.get("polyline_static_invalid", 0) >= 1, meta
    for edit in edits:
        for seg in edit.replacement:
            if isinstance(seg, Free):
                # Screens sample at tick_step spacing: boundary grazing
                # within one step is convention-legal; DEEP penetration is
                # the shipped-collision class the guard must prevent.
                depth = 0.12 - (seg.q_ticks - blocked_at).abs().amax(-1)
                assert float(depth.max()) < 0.09 + 1e-6, (
                    edit.meta, "proposal ships deeply-blocked motion"
                )


def test_one_launch_certification_matches_split_composition():
    """Oracle: certify_candidates (every candidate in ONE launch, member
    frozen rows composed span-limited) reproduces the split pipeline —
    per-robot singleton certification plus the per-pair cross check —
    verdict for verdict."""
    from cuarms.refine import engine as engine_mod
    from cuarms.refine.score import price_edit_replacements
    from cuarms.refine.moves import shortcut as shortcut_move

    problem, state, incumbent = _speedup_incumbent()
    edits = shortcut_move.propose(
        problem, incumbent.state, torch.Generator().manual_seed(0), {}
    )
    price_edit_replacements(problem, incumbent.plan, edits)
    singles_ok = _certify_separately(incumbent, edits)
    pairs = _overlapping_cross_pairs(
        edits
    )
    margin = problem.config.table.margin
    expected = list(singles_ok) + [
        singles_ok[k1] and singles_ok[k2]
        and _cross_ok(edits[k1], edits[k2], margin)
        for k1, k2 in pairs
    ]
    candidates = [[k] for k in range(len(edits))] + pairs
    actual = engine_mod.certify_candidates(incumbent, edits, candidates)
    assert actual == expected, [
        (c, a, e) for c, (a, e) in enumerate(zip(actual, expected)) if a != e
    ]
    assert any(len(c) > 1 and ok for c, ok in zip(candidates, actual)), (
        "fixture must exercise at least one passing pair"
    )


def test_batched_certification_matches_one_launch():
    from cuarms.refine import engine as engine_mod
    from cuarms.refine.moves import shortcut as shortcut_move

    problem, state, incumbent = _speedup_incumbent()
    edits = shortcut_move.propose(
        problem, state, torch.Generator().manual_seed(0), {}
    )
    candidates = [[k] for k in range(len(edits))]
    candidates += _overlapping_cross_pairs(edits)
    expected = engine_mod._certify_candidate_batch(
        incumbent, edits, candidates
    )
    incumbent.problem.config = dataclasses.replace(
        incumbent.problem.config,
        refine=dataclasses.replace(
            incumbent.problem.config.refine, proposals_per_batch=2
        ),
    )
    assert engine_mod.certify_candidates(incumbent, edits, candidates) == expected


def test_certify_candidates_sees_comember_incumbent_outside_its_span():
    """Regression: a co-member's incumbent
    rows must still oppose a member at ticks OUTSIDE the co-member's edit
    span — after acceptance the co-member's robot still occupies them
    there. The hole shape: A spans [20,30) and sits exactly on robot 1's
    incumbent rows at [20,25); B (robot 1, identity) spans only [25,35)."""
    from cuarms.refine import engine as engine_mod
    from cuarms.refine.moves.base import CertRows, Edit

    problem, state, incumbent = _speedup_incumbent()
    per_tick = incumbent.state.geometry.per_tick
    edit_a = Edit(
        robot=0, first=20, last=30, replacement=[],
        cert=CertRows(
            ticks=torch.arange(20, 30),
            spheres=torch.cat(
                [per_tick[20:25, 1].clone(), per_tick[25:30, 0].clone()]
            ),
        ),
    )
    edit_b = Edit(
        robot=1, first=25, last=35, replacement=[],
        cert=CertRows(
            ticks=torch.arange(25, 35), spheres=per_tick[25:35, 1].clone()
        ),
    )
    ok = engine_mod.certify_candidates(
        incumbent, [edit_a, edit_b], [[0], [1], [0, 1]]
    )
    assert not ok[0], "A sits on robot 1's incumbent rows"
    assert ok[1], "identity B must certify"
    assert not ok[2], (
        "the pair must NOT certify: robot 1 still occupies its incumbent "
        "rows at ticks [20,25) after accepting {A, B}"
    )


def test_time_stratified_sampler_covers_robots_and_composes_multis():
    """Distribution smoke: across a few fresh draws every robot with a
    pool gets sampled, multi-robot member lists appear where overlapping
    candidates exist, and every emitted member list maps to built
    edits with disjoint per-robot membership."""
    from cuarms.refine.moves import shortcut as shortcut_move

    problem, state = _speedup_plant()
    robots_seen: set[int] = set()
    multis = 0
    rng = torch.Generator().manual_seed(0)
    for _ in range(6):
        meta: dict = {}
        edits = shortcut_move.propose(problem, state, rng, meta)
        candidates = meta["candidates"]
        for cand in candidates:
            robots = [edits[k].robot for k in cand]
            assert len(set(robots)) == len(robots), "one chord per robot"
            robots_seen.update(robots)
            if len(cand) > 1:
                multis += 1
                spans = [(edits[k].first, edits[k].last) for k in cand]
                hull = (min(s for s, _ in spans), max(e for _, e in spans))
                assert all(s < hull[1] and hull[0] < e for s, e in spans)
    assert robots_seen == {0, 1}
    assert multis > 0, "overlapping pools must yield multi-robot candidates"
