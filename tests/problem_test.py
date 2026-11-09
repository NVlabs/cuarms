# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Shape contracts of problem.py's participant structure: ManipPrimitive's
participant-major trace split behind trace_of/entry_of/exit_of (identity for
single ops), the construction asserts that keep the two-case contract keyed
on participant_dofs, Stage's participant-aware goals assert, and the
AgentSpec.agent == position assert on Problem."""
import pytest
import torch

from cuarms.problem import Problem, ManipPrimitive, SingleModeMap, Stage
from toy import agent_spec, line_with_siding, toy_config, trivial_modes


def _pair_primitive(ticks: int = 3) -> ManipPrimitive:
    """Two 2-dof participants: leader columns 0:2 count up, follower 2:4 down."""
    leader = torch.arange(ticks * 2, dtype=torch.float32).reshape(ticks, 2)
    follower = -leader
    return ManipPrimitive(
        agent=0, op=7, entry_node=2, exit_node=3,
        q_trace=torch.cat([leader, follower], dim=1),
        participants=(0, 1),
        participant_dofs=(2, 2),
        participant_entries=(2, 4),
        participant_exits=(3, 5),
    )


def test_pair_primitive_accessors_split_by_participant():
    prim = _pair_primitive()
    assert torch.equal(prim.trace_of(0), prim.q_trace[:, :2])
    assert torch.equal(prim.trace_of(1), prim.q_trace[:, 2:])
    assert (prim.entry_of(0), prim.exit_of(0)) == (2, 3)
    assert (prim.entry_of(1), prim.exit_of(1)) == (4, 5)
    # The leader's view IS the plain-field reader contract.
    assert prim.entry_of(0) == prim.entry_node and prim.exit_of(0) == prim.exit_node
    with pytest.raises(ValueError):
        prim.trace_of(2)  # not a participant


def test_single_op_accessors_fall_through_to_plain_fields():
    trace = torch.zeros((2, 2))
    prim = ManipPrimitive(agent=3, op=0, entry_node=1, exit_node=2, q_trace=trace)
    assert prim.participants == (3,)
    assert prim.trace_of(3) is trace
    assert prim.entry_of(3) == 1 and prim.exit_of(3) == 2


@pytest.mark.parametrize("corruption", [
    dict(participants=(0, 0)),                           # duplicate participant
    dict(participants=(1, 0), participant_entries=(4, 2), participant_exits=(5, 3),
         agent=1, entry_node=4, exit_node=5),          # unsorted participants
    dict(agent=1, entry_node=4, exit_node=5),          # agent != participants[0]
    dict(participant_dofs=(2, 3)),                     # dof sum != trace width
    dict(participant_dofs=(0, 4)),                     # non-positive participant dof
    dict(participant_entries=(2,)),                    # misaligned lengths
    dict(participant_entries=(4, 2)),                  # entry_node != entries[0]
    dict(participant_exits=(5, 3)),                    # exit_node != exits[0]
    dict(participant_dofs=()),                         # entries/exits without dofs
])
def test_malformed_participant_structure_asserts(corruption):
    fields = dict(
        agent=0, op=7, entry_node=2, exit_node=3,
        q_trace=torch.zeros((3, 4)),
        participants=(0, 1), participant_dofs=(2, 2),
        participant_entries=(2, 4), participant_exits=(3, 5),
    )
    fields.update(corruption)
    with pytest.raises(AssertionError):
        ManipPrimitive(**fields)


def test_stage_goals_accept_any_one_participants_entries():
    prim = _pair_primitive()
    Stage(goals=frozenset([2]), manip=prim)  # the leader's entry
    Stage(goals=frozenset([4]), manip=prim)  # the follower's entry (its own chain)
    with pytest.raises(AssertionError):
        Stage(goals=frozenset([3]), manip=prim)  # nobody's entry


def test_stage_goals_assert_unchanged_for_single_ops():
    prim = ManipPrimitive(agent=0, op=0, entry_node=1, exit_node=2,
                          q_trace=torch.zeros((2, 2)))
    Stage(goals=frozenset([1]), manip=prim)
    with pytest.raises(AssertionError):
        Stage(goals=frozenset([2]), manip=prim)


def test_problem_asserts_agent_matches_position():
    roadmap, _ = line_with_siding()
    config = toy_config()
    stages = [Stage(goals=frozenset([0]))]
    specs = [agent_spec(roadmap, 0, stages, config),
             agent_spec(roadmap, 5, stages, config, agent=1)]
    Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)
    with pytest.raises(AssertionError):
        Problem(agents=list(reversed(specs)), modes=trivial_modes(2, [1, 1]),
                  config=config)


def test_single_mode_map_accepts_any_stage_tuple():
    modes = SingleModeMap()
    assert modes.mode_of((0, 3, 11)) == 0
    assert modes.mode_of(()) == 0
