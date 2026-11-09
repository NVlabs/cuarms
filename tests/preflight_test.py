# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Preflight contracts: held-object trace checks, witness ordering, the
FK-free half (cycles, boundary-mode validity, continuity) that must run
even when swept volumes are precomputed, and the multi-participant
primitive cert (pair trace composition + shared-identity/mirroring rules)."""
import pytest
import torch

from cuarms.preflight import PreflightError, run_preflight, run_preflight_static
from cuarms.problem import Event, Problem, ManipPrimitive, Member, ModeMap, Stage
from cuarms.solve import solve
from cuarms.spheres import compose_pose, reduce_swept, transform_spheres
from toy import (
    agent_spec,
    config_spheres,
    held_grasp,
    identity_tool_poses,
    line_with_siding,
    toy_fk,
    toy_config,
    trivial_modes,
)


def _carrying_primitive(roadmap, anchor):
    """Manip whose HELD object (hung 0.3 below the tool) sweeps sideways
    while the arm itself stays clear of everything."""
    anchor_q = roadmap.nodes[anchor]
    lift = anchor_q + torch.tensor([0.3, 0.0])
    trace = torch.stack([anchor_q, lift, anchor_q])
    return ManipPrimitive(
        agent=0,
        op=0,
        entry_node=anchor,
        exit_node=anchor,
        q_trace=trace,
        held_spheres=torch.tensor([[0.0, -0.3, 0.0, 0.05]]),  # local, below tool
        grasp_pose=torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        held_range=(0, 3),
    )


def test_held_object_trace_hits_are_detected():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _carrying_primitive(roadmap, anchor=2)
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([0]))], config
    )
    # Member sits on the HELD object's sweep (0.3 below the lift tick), where
    # the arm (radius 0.1, at y=0) never reaches. Permanent member -> fail.
    member = Member(spheres=torch.tensor([[roadmap.nodes[2][0] + 0.3, -0.3, 0.0, 0.05]]))
    problem = Problem(
        agents=[spec], modes=trivial_modes(1, [2]), config=config, members=[member]
    )
    with pytest.raises(PreflightError, match="permanent member"):
        run_preflight(problem, toy_fk)


def test_witness_order_prefers_before_producer():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _carrying_primitive(roadmap, anchor=2)
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([0]))], config
    )
    # Same hit, but the member is PRODUCED by a later op (id 5): the task
    # schedule witnesses "this op before the producer", so preflight must
    # derive producer-requires-op instead of failing or inverting.
    member = Member(
        spheres=torch.tensor([[roadmap.nodes[2][0] + 0.3, -0.3, 0.0, 0.05]]),
        produced_by=5,
    )
    problem = Problem(
        agents=[spec], modes=trivial_modes(1, [2]), config=config, members=[member]
    )
    run_preflight(problem, toy_fk)
    assert problem.extra_requires.get(5) == frozenset([0])


def _still_primitive(roadmap, agent, anchor, op):
    return ManipPrimitive(
        agent=agent,
        op=op,
        entry_node=anchor,
        exit_node=anchor,
        q_trace=roadmap.nodes[anchor].unsqueeze(0).repeat(2, 1),
        min_duration=0.5,  # still trace: cost comes from the dwell
        swept=torch.tensor([[roadmap.nodes[anchor][0], 0.0, 0.0, 0.1]]),
    )


def test_solve_without_fk_still_runs_fk_free_checks():
    # precomputed swept volumes must skip only the FK half. A cyclic
    # cross-agent requirement is FK-free and must fail fast, not surface
    # as a search timeout.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim0 = _still_primitive(roadmap, agent=0, anchor=1, op=0)
    prim1 = _still_primitive(roadmap, agent=1, anchor=4, op=1)
    specs = [
        agent_spec(
            roadmap, 1,
            [
                Stage(goals=frozenset([1]), manip=prim0, requires=frozenset([1])),
                Stage(goals=frozenset([1])),
            ],
            config,
        ),
        agent_spec(
            roadmap, 4,
            [
                Stage(goals=frozenset([4]), manip=prim1, requires=frozenset([0])),
                Stage(goals=frozenset([4])),
            ],
            config,
        agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [2, 2]), config=config)
    with pytest.raises(PreflightError, match="cyclic"):
        solve(problem)


def test_solve_without_fk_requires_precomputed_swept():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _still_primitive(roadmap, agent=0, anchor=1, op=0)
    prim.swept = None
    spec = agent_spec(
        roadmap, 1,
        [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([1]))], config,
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    with pytest.raises(PreflightError, match="swept"):
        solve(problem)


def test_start_node_validated_in_initial_mode():
    # the search's config-valid property is inductive from the start;
    # an agent starting inside a mode-0 member must fail preflight.
    roadmap, _ = line_with_siding()
    config = toy_config()
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([3]))], config)
    spec.validity.node[0, 0] = False
    problem = Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config)
    with pytest.raises(PreflightError, match="invalid in initial mode"):
        solve(problem)


def _still_problem(roadmap, config, prim):
    """Non-final manip stage + travel-final stage around one still prim."""
    spec = agent_spec(
        roadmap, 1,
        [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([1]))], config,
    )
    return Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)


def test_manip_final_stage_rejected():
    # a manip completion advances the stage index past the end; a mode
    # map that (correctly) maps only reachable tuples up to len-1 would
    # KeyError mid-search. Preflight must reject it typed instead.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _still_primitive(roadmap, agent=0, anchor=1, op=0)
    spec = agent_spec(roadmap, 1, [Stage(goals=frozenset([1]), manip=prim)], config)
    modes = ModeMap(num_modes=1, mode_of_stages={(0,): 0}, held={})
    problem = Problem(agents=[spec], modes=modes, config=config)
    with pytest.raises(PreflightError, match="end every agent with a travel stage"):
        solve(problem)


def test_zero_duration_manipulation_rejected_without_objective_distance():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _still_primitive(roadmap, agent=0, anchor=1, op=0)
    prim.min_duration = 0.0
    problem = _still_problem(roadmap, config, prim)
    problem.agents[0].cost.trace_cost = lambda *_: pytest.fail(
        "static preflight should not evaluate objective cost"
    )
    with pytest.raises(PreflightError, match="positive cost"):
        run_preflight_static(problem)


def test_final_stage_needs_only_one_valid_goal():
    # agent_done is ANY-goal, so a final stage with one valid and one
    # invalid goal is a legal problem — preflight must not over-reject.
    roadmap, _ = line_with_siding()
    config = toy_config()
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([3, 4]))], config)
    spec.validity.node[4, 0] = False
    problem = Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config)
    run_preflight(problem, toy_fk)


def test_final_stage_with_all_goals_invalid_fails():
    roadmap, _ = line_with_siding()
    config = toy_config()
    spec = agent_spec(roadmap, 0, [Stage(goals=frozenset([3, 4]))], config)
    spec.validity.node[3, 0] = False
    spec.validity.node[4, 0] = False
    problem = Problem(agents=[spec], modes=trivial_modes(1, [1]), config=config)
    with pytest.raises(PreflightError, match="2 of 2 invalid"):
        run_preflight(problem, toy_fk)


def test_event_ticks_must_land_on_the_trace():
    # realize() anchors `at + event.tick` unchecked; a tick outside
    # [0, prim.ticks] silently lands the event in hold padding or off the
    # slot. tick == prim.ticks is legal (anchored at the trace end).
    roadmap, _ = line_with_siding()
    config = toy_config()
    for tick in (-1, 3):  # prim.ticks == 2
        prim = _still_primitive(roadmap, agent=0, anchor=1, op=0)
        prim.events = (Event(tick=tick, kind="close"),)
        with pytest.raises(PreflightError, match="event tick"):
            run_preflight_static(_still_problem(roadmap, config, prim))


def test_held_range_bounds_checked():
    # held_range must be a nonempty span inside the trace, else the
    # swept certificate covers the wrong (or no) held ticks.
    roadmap, _ = line_with_siding()
    config = toy_config()
    for held_range in ((2, 2), (0, 3), (-1, 2)):  # prim.ticks == 2
        prim = _still_primitive(roadmap, agent=0, anchor=1, op=0)
        prim.held_range = held_range
        with pytest.raises(PreflightError, match="held_range"):
            run_preflight_static(_still_problem(roadmap, config, prim))


def test_held_range_must_cover_the_detach():
    # the same-round placement-safety argument needs the payload in the
    # swept certificate through the detach.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _still_primitive(roadmap, agent=0, anchor=1, op=0)
    prim.events = (Event(tick=2, kind="detach"),)
    prim.held_range = (0, 1)
    with pytest.raises(PreflightError, match="through the detach"):
        run_preflight_static(_still_problem(roadmap, config, prim))


def _pair_fixture(entry1=4, follower_goals=None, extra_agents=0):
    """Two agents around ONE well-formed 2-participant primitive (both arms
    still at their own anchors, object through the leader's tool), plus
    travel-only extras. Returns (problem, prim, roadmap, config); tests
    author multi-participant bugs by mutating the prim/problem afterwards — mutation is
    exactly what the dataclass construction asserts cannot see."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    entries = (1, entry1)
    pose, spheres = held_grasp()
    prim = ManipPrimitive(
        agent=0, op=0, entry_node=1, exit_node=1,
        q_trace=torch.cat(
            [roadmap.nodes[e].unsqueeze(0).repeat(3, 1) for e in entries], dim=1),
        min_duration=0.2,
        participants=(0, 1), participant_dofs=(2, 2),
        participant_entries=entries, participant_exits=entries,
        held_spheres=spheres, grasp_pose=pose, held_range=(1, 3),
        swept=torch.tensor([[0.3, 0.0, 0.0, 0.1]]),  # placeholder for the static half
    )
    goals = [frozenset([entries[0]]), follower_goals or frozenset([entries[1]])]
    specs = [
        agent_spec(roadmap, entries[a],
                   [Stage(goals=goals[a], manip=prim), Stage(goals=goals[a])],
                   config, agent=a)
        for a in (0, 1)
    ]
    for extra in range(2, 2 + extra_agents):
        specs.append(
            agent_spec(roadmap, 5, [Stage(goals=frozenset([5]))], config, agent=extra))
    problem = Problem(
        agents=specs,
        modes=trivial_modes(2 + extra_agents, [2, 2] + [1] * extra_agents),
        config=config,
    )
    return problem, prim, roadmap, config


def _c16_error(problem) -> str:
    """Multi-participant authoring issues fail preflight."""
    with pytest.raises(PreflightError) as excinfo:
        run_preflight_static(problem)
    return str(excinfo.value)


def test_pair_swept_composes_both_arms_and_leader_held_object():
    # Acceptance: a well-formed 2-participant prim passes preflight and
    # its swept set is BOTH arms' trace spheres + the object through the
    # LEADER's tool; _manips dedupes the shared prim (one FK per participant).
    problem, prim, _, config = _pair_fixture()
    calls = []

    def counting_fk(agent, q):
        calls.append(agent)
        return toy_fk(agent, q)

    run_preflight(problem, counting_fk)
    assert sorted(calls) == [0, 1]
    pose, spheres = held_grasp()
    tool = identity_tool_poses(prim.trace_of(0))[1:3]
    oracle = reduce_swept(
        torch.cat([
            config_spheres(prim.trace_of(0)).reshape(-1, 4),
            config_spheres(prim.trace_of(1)).reshape(-1, 4),
            transform_spheres(compose_pose(tool, pose), spheres).reshape(-1, 4),
        ]),
        config.table.swept_voxel, config.table.swept_max_spheres)
    assert torch.equal(prim.swept, oracle)


def test_preflight_batches_all_primitive_traces_per_agent():
    roadmap, _ = line_with_siding()
    config = toy_config()
    first = _still_primitive(roadmap, agent=0, anchor=1, op=0)
    second = _still_primitive(roadmap, agent=0, anchor=4, op=1)
    second.q_trace = second.q_trace[:1].repeat(3, 1)
    spec = agent_spec(
        roadmap,
        1,
        [
            Stage(goals=frozenset([1]), manip=first),
            Stage(goals=frozenset([4]), manip=second),
            Stage(goals=frozenset([1])),
        ],
        config,
    )
    problem = Problem(
        agents=[spec], modes=trivial_modes(1, [3]), config=config
    )
    rows = []

    def counting_fk(agent, q):
        assert agent == 0
        rows.append(q.shape[0])
        return toy_fk(agent, q)

    run_preflight(problem, counting_fk)

    assert rows == [5]


def test_pair_sharing_one_entry_node_id_passes():
    # Node ids are per-roadmap ints: mirrored fixtures may give both
    # participants the same raw entry id — Stage's at-least-one-participant
    # assert and the owner-goals rule both accept it.
    problem, *_ = _pair_fixture(entry1=1)
    run_preflight_static(problem)


def test_pair_stage_goals_must_be_the_owning_agents_entries():
    # Stage's any-participant assert admits goals matching the LEADER's
    # entries; the owner-goals rule pins each chain's goals to its OWN entry nodes.
    problem, *_ = _pair_fixture(follower_goals=frozenset([1]))
    assert "goals on agent 1" in _c16_error(problem)


@pytest.mark.parametrize("participant", [0, 1])
def test_pair_c7_fails_per_participant(participant):
    # Continuity checks each participant's trace block against its own roadmap.
    problem, prim, *_ = _pair_fixture()
    trace = prim.q_trace.clone()
    trace[0, 2 * participant: 2 * participant + 2] += 0.01
    prim.q_trace = trace
    with pytest.raises(PreflightError) as excinfo:
        run_preflight_static(problem)
    assert f"(agent {participant}) q_trace[0]" in str(excinfo.value)
    assert f"(agent {1 - participant}) q_trace[0]" not in str(excinfo.value)


def test_c16_unsorted_participants():
    problem, prim, *_ = _pair_fixture()
    prim.participants = (1, 0)
    assert "not ascending" in _c16_error(problem)


def test_c16_leader_must_be_min_participant():
    problem, prim, *_ = _pair_fixture()
    prim.agent = 1
    assert "attribution leader" in _c16_error(problem)


def test_c16_dof_sum_mismatch():
    problem, prim, *_ = _pair_fixture()
    prim.participant_dofs = (2, 1)
    assert "participant_dofs sum" in _c16_error(problem)


def test_c16_participant_dof_must_match_roadmap():
    problem, prim, *_ = _pair_fixture()
    prim.participant_dofs = (1, 3)
    assert "roadmap dof" in _c16_error(problem)


def test_c16_participant_nodes_must_exist():
    problem, prim, *_ = _pair_fixture()
    prim.participant_exits = (prim.participant_exits[0], 99)
    assert "entry/exit outside roadmap" in _c16_error(problem)


def test_c16_prim_on_a_non_participant_chain():
    problem, prim, roadmap, config = _pair_fixture(extra_agents=1)
    problem.agents[2] = agent_spec(
        roadmap, 5,
        [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([5]))],
        config, agent=2)
    problem.modes = trivial_modes(3, [2, 2, 2])
    assert "non-participant agent 2" in _c16_error(problem)


def test_c16_prim_missing_from_a_participant_chain():
    # The clone hazard: the pair prim must sit on BOTH chains by identity.
    problem, prim, roadmap, config = _pair_fixture()
    problem.agents[1] = agent_spec(
        roadmap, 4, [Stage(goals=frozenset([4]))], config, agent=1)
    problem.modes = trivial_modes(2, [2, 1])
    assert "appears 0x on participant 1" in _c16_error(problem)


@pytest.mark.parametrize("field, value", [
    ("requires", frozenset([1])), ("deadline", 5.0), ("chained", True)])
def test_c16_mirrored_stage_fields_must_agree(field, value):
    # Blocked flags, EDF keys, and pinning stay synchronized across
    # participants only when the mirrored stages agree.
    problem, prim, roadmap, config = _pair_fixture()
    problem.agents[1] = agent_spec(
        roadmap, 4,
        [Stage(goals=frozenset([4]), manip=prim, **{field: value}),
         Stage(goals=frozenset([4]))],
        config, agent=1)
    assert f"disagree on {field}" in _c16_error(problem)


def test_c16_stage_after_same_participants_coupled_op_must_be_chained():
    # A pushable participant between coupled ops would tear the closed chain.
    problem, prim, roadmap, config = _pair_fixture()
    second = ManipPrimitive(
        agent=0, op=1, entry_node=1, exit_node=1, q_trace=prim.q_trace,
        min_duration=0.2, participants=(0, 1), participant_dofs=(2, 2),
        participant_entries=(1, 4), participant_exits=(1, 4),
        swept=torch.tensor([[0.3, 0.0, 0.0, 0.1]]))
    for a, entry in enumerate((1, 4)):
        problem.agents[a] = agent_spec(
            roadmap, entry,
            [Stage(goals=frozenset([entry]), manip=prim),
             Stage(goals=frozenset([entry]), manip=second),
             Stage(goals=frozenset([entry]))],
            config, agent=a)
    problem.modes = trivial_modes(2, [3, 3])
    assert "must be chained" in _c16_error(problem)


def test_c16_follower_held_entry_rejected():
    # A follower-keyed held entry would compose the object through the
    # wrong tool in build_held_pools.
    problem, prim, *_ = _pair_fixture()
    problem.modes.held[(1, 0)] = prim.op
    assert "through the leader (agent 0) tool" in _c16_error(problem)


def test_c16_pair_exchange_ops_unsupported():
    problem, prim, *_ = _pair_fixture()
    prim.exchange_ops = frozenset([9])
    assert "unsupported" in _c16_error(problem)


def test_c16_three_participants_bail():
    problem, prim, roadmap, config = _pair_fixture(extra_agents=1)
    prim.participants = (0, 1, 2)
    prim.participant_dofs = (2, 1, 1)
    prim.participant_entries = (1, 4, 5)
    prim.participant_exits = (1, 4, 5)
    assert "extend the toy first" in _c16_error(problem)


def test_inconsistent_cross_chain_placement_is_a_cycle():
    # Documented safety net: sequence edges come from BOTH chains, so op 0
    # before op 1 on the leader's chain but after it on the follower's is
    # a requirement cycle, never a silent desync.
    roadmap, _ = line_with_siding()
    config = toy_config()

    def pair_prim(op):
        return ManipPrimitive(
            agent=0, op=op, entry_node=1, exit_node=1,
            q_trace=torch.cat(
                [roadmap.nodes[e].unsqueeze(0).repeat(3, 1) for e in (1, 4)], dim=1),
            min_duration=0.2, participants=(0, 1), participant_dofs=(2, 2),
            participant_entries=(1, 4), participant_exits=(1, 4),
            swept=torch.tensor([[0.3, 0.0, 0.0, 0.1]]))

    first, second = pair_prim(0), pair_prim(1)

    def chain(agent, entry, ordered):
        return agent_spec(
            roadmap, entry,
            [Stage(goals=frozenset([entry]), manip=p, chained=True) for p in ordered]
            + [Stage(goals=frozenset([entry]))],
            config, agent=agent)

    problem = Problem(
        agents=[chain(0, 1, (first, second)), chain(1, 4, (second, first))],
        modes=trivial_modes(2, [3, 3]), config=config)
    with pytest.raises(PreflightError, match="cyclic"):
        run_preflight_static(problem)


def test_q_trace_endpoints_must_match_node_configs():
    # path assembly chains node configs to trace endpoints without
    # collision-checking the seam; a mismatched endpoint is a teleport.
    roadmap, _ = line_with_siding()
    config = toy_config()
    anchor_q = roadmap.nodes[2]
    trace = torch.stack([anchor_q + torch.tensor([0.01, 0.0]), anchor_q])
    prim = ManipPrimitive(agent=0, op=0, entry_node=2, exit_node=2, q_trace=trace)
    spec = agent_spec(
        roadmap, 0,
        [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([0]))], config,
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    with pytest.raises(PreflightError, match=r"q_trace\[0\]"):
        run_preflight(problem, toy_fk)
