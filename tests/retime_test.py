# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Retime: synchronized max-per-joint rule, waits compress."""
import pytest
import torch

from cuarms.config import CostConfig
from cuarms.cost import CostModel
from cuarms.problem import Event
from cuarms.retime import (
    TickPlan,
    TimeFloor,
    floored_tick_times,
    plan_cost,
    replay_floors,
    replay_floors_,
    retime,
)


def test_makespan_is_slowest_agent_and_waits_compress():
    fast = CostModel(CostConfig(), torch.tensor([1.0]))
    # Agent 0 moves 1.0 rad over 2 ticks; agent 1 holds still throughout.
    paths = [
        torch.tensor([[0.0], [0.5], [1.0], [1.0]]),
        torch.tensor([[3.0], [3.0], [3.0], [3.0]]),
    ]
    plan = retime(TickPlan(paths), [fast, fast], dt=0.1)
    assert abs(plan.makespan - 1.0) < 1e-6  # vel limit 1.0 -> 1 second
    assert plan.sum_of_costs <= plan.makespan + 1e-6  # still agent contributes 0
    for path in plan.paths:
        assert path.shape[0] == plan.paths[0].shape[0]  # lockstep preserved


def test_pure_hold_costs_nothing():
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    paths = [torch.tensor([[0.0], [0.0], [0.0]])]
    plan = retime(TickPlan(paths), [model], dt=0.1)
    assert plan.makespan == 0.0


def test_sum_of_distances_and_weighted_plan_cost():
    config = CostConfig(weights=(1.0, 0.0, 2.0))
    model = CostModel(config, torch.tensor([1.0]))
    tick_plan = TickPlan([torch.tensor([[0.0], [1.0], [3.0]])])
    result = retime(tick_plan, [model], dt=0.1)
    assert abs(result.makespan - 3.0) < 1e-6
    assert abs(result.sum_of_distances - 3.0) < 1e-6
    assert abs(plan_cost(tick_plan, [model]) - 9.0) < 1e-6


def test_application_distance_callback_is_batched():
    calls = []

    def distance(q_from, q_to):
        calls.append(q_from.shape[0])
        return 10.0 * (q_to - q_from).norm(dim=-1)

    model = CostModel(
        CostConfig(distance_metric="ee-position"),
        torch.tensor([1.0]),
        distance_fn=distance,
    )
    path = torch.tensor([[0.0], [1.0], [3.0]])
    assert abs(model.path_distance(path) - 30.0) < 1e-6
    assert calls == [2]


def test_overlapping_floors_top_up_the_last_segment():
    # Two floors sharing segment 1 over an all-still path: the first
    # floor's deficit must land on its LAST segment (1), which the second
    # floor's range already contains — the second adds nothing and the
    # makespan is 1.0, not 2.0. Both floors stay satisfied.
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    paths = [torch.zeros((4, 1))]
    floors = [TimeFloor(1, 2, 1.0), TimeFloor(0, 1, 1.0)]  # given unsorted
    plan = retime(TickPlan(paths, time_floors=tuple(floors)), [model], dt=0.1)
    assert abs(plan.makespan - 1.0) < 1e-6
    assert float(plan.tick_time[2] - plan.tick_time[0]) >= 1.0 - 1e-6
    assert float(plan.tick_time[3] - plan.tick_time[1]) >= 1.0 - 1e-6


@pytest.mark.parametrize(
    "floors, expected",
    [
        (
            [TimeFloor(2, 4, 4.0), TimeFloor(0, 2, 3.0)],
            [1.0, 0.5, 2.0, 0.25, 1.75],
        ),
        (
            [TimeFloor(0, 3, 2.0), TimeFloor(2, 3, 5.0)],
            [1.0, 0.5, 2.0, 3.0, 1.5],
        ),
        (
            [TimeFloor(0, 1, 4.0), TimeFloor(1, 4, 7.0)],
            [1.0, 3.0, 2.0, 0.25, 1.75],
        ),
        (
            [TimeFloor(1, 2, 0.1), TimeFloor(0, 4, 8.0)],
            [1.0, 0.5, 2.0, 0.25, 4.25],
        ),
    ],
)
def test_replay_floors_in_place_matches_non_mutating(floors, expected):
    base = torch.tensor([1.0, 0.5, 2.0, 0.25, 1.5])
    original = base.clone()
    ticks = base.clone()
    result = replay_floors_(ticks, floors)
    assert result.data_ptr() == ticks.data_ptr()
    assert torch.equal(result, torch.tensor(expected))
    assert torch.equal(result, replay_floors(base, floors))
    assert torch.equal(base, original)


def test_trailing_dwell_excluded_from_sum_of_costs():
    # Pins the documented SoC-vs-dwell semantics (retime.sum_of_costs_seconds):
    # an agent that moves 1 rad (1 s) then welds under a TimeFloor is priced
    # complete at the weld START (soc = 1.0), while makespan reflects the full
    # floored wall time. A regression to "dwell = work" would flip soc to 6.0.
    model = CostModel(CostConfig(weights=(0.0, 1.0, 0.0)), torch.tensor([1.0]))
    # 3 segments: motion (0->1), then two still segments held open by the floor.
    paths = [torch.tensor([[0.0], [1.0], [1.0], [1.0]])]
    plan = retime(
        TickPlan(paths, time_floors=(TimeFloor(1, 2, 5.0),)), [model], dt=0.1
    )
    assert abs(plan.makespan - 6.0) < 1e-6  # 1 s motion + 5 s floored dwell
    assert abs(plan.sum_of_costs - 1.0) < 1e-6  # dwell excluded: last MOTION tick
    assert abs(plan.cost - 1.0) < 1e-6  # weights (0,1,0): cost == soc


def test_paced_floor_scales_motion_and_counts_as_work():
    # One floored range, both distributions: a paced floor scales the range's
    # own motion uniformly (no dead stop), a dwell floor parks the deficit on
    # the range's last (still) segment. Makespan is invariant to the choice;
    # sum_of_costs is NOT — paced slow-down is work, a dwell is waiting.
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    # Segments: motion 0.5 s, motion 0.5 s, still — floored to 5 s total.
    paths = [torch.tensor([[0.0], [0.5], [1.0], [1.0]])]
    paced = retime(TickPlan(paths, time_floors=(TimeFloor(0, 2, 5.0, paced=True),)),
                   [model], dt=0.1)
    dwell = retime(TickPlan(paths, time_floors=(TimeFloor(0, 2, 5.0),)), [model], dt=0.1)
    assert abs(paced.makespan - 5.0) < 1e-6 and abs(dwell.makespan - 5.0) < 1e-6
    assert abs(float(paced.tick_time[1]) - 2.5) < 1e-6  # uniform 5x scale
    assert abs(float(dwell.tick_time[1]) - 0.5) < 1e-6  # deficit parked at the end
    assert abs(paced.sum_of_costs - 5.0) < 1e-6  # slow-executed motion is work
    assert abs(dwell.sum_of_costs - 1.0) < 1e-6  # dwell excluded past last motion


def test_paced_floor_over_still_range_falls_back_to_dwell():
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    paths = [torch.zeros((3, 1))]
    plan = retime(TickPlan(paths, time_floors=(TimeFloor(0, 1, 1.0, paced=True),)),
                  [model], dt=0.1)
    assert abs(plan.makespan - 1.0) < 1e-6  # nothing to scale: deficit dwells


def test_paced_floor_nested_in_dwell_floor():
    # A paced floor inside a longer dwell floor: pacing pays first (ascending
    # by end), the outer floor tops up only the remaining deficit at its end,
    # and both stay satisfied.
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    paths = [torch.tensor([[0.0], [0.5], [1.0], [1.0], [1.0]])]
    floors = (TimeFloor(0, 3, 6.0), TimeFloor(0, 1, 4.0, paced=True))
    plan = retime(TickPlan(paths, time_floors=floors), [model], dt=0.1)
    assert torch.allclose(plan.tick_time, torch.tensor([0.0, 2.0, 4.0, 4.0, 6.0]))
    assert abs(plan.makespan - 6.0) < 1e-6


def test_time_floor_absorbed_by_concurrent_motion():
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    # Agent 0 moves 1.0 rad (1 s) over the floored segments; agent 1 holds.
    paths = [
        torch.tensor([[0.0], [0.5], [1.0]]),
        torch.tensor([[3.0], [3.0], [3.0]]),
    ]
    absorbed = retime(TickPlan(paths, time_floors=(TimeFloor(0, 1, 0.5),)), [model, model], dt=0.1)
    assert abs(absorbed.makespan - 1.0) < 1e-6  # motion fully absorbs the hold
    topped = retime(TickPlan(paths, time_floors=(TimeFloor(0, 1, 1.5),)), [model, model], dt=0.1)
    assert abs(topped.makespan - 1.5) < 1e-6  # only the deficit is added


def test_default_weights_blend_makespan_soc_and_distance():
    """CostConfig.weights defaults to (1, 1, 0.1): plan_cost is the blended
    mk + soc + 0.1*sod derivation, consistent with retime's own columns."""
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    paths = [
        torch.tensor([[0.0], [2.0], [4.0], [6.0], [8.0]]),
        torch.tensor([[0.0], [0.5], [0.0], [0.0], [0.0]]),
    ]
    plan, models = TickPlan(paths), [model, model]
    assert CostConfig().weights == (1.0, 1.0, 0.1)
    retimed = retime(plan, models, dt=0.1)
    expected = retimed.makespan + retimed.sum_of_costs + 0.1 * retimed.sum_of_distances
    assert retimed.makespan == 8.0
    assert abs(plan_cost(plan, models) - expected) < 1e-6


def test_timed_event_is_applied_after_arm_motion_floor():
    model = CostModel(CostConfig(weights=(1.0, 0.0, 0.0)), torch.tensor([1.0]))
    path = torch.tensor([[0.0], [0.2], [0.2], [0.2]])
    event = Event(tick=2, kind="close", duration=0.5)
    plan = TickPlan(
        [path],
        time_floors=(TimeFloor(0, 2, 1.0, paced=True),),
        events=((2, 0, event),),
    )
    assert torch.allclose(
        floored_tick_times(plan, [model]), torch.tensor([1.0, 0.5, 0.0])
    )


def test_fixed_rate_retime_keeps_exact_cost_separate_from_replay_grid():
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    source = torch.linspace(0.0, 0.11, 11).unsqueeze(1)
    plan = TickPlan([source])
    result = retime(plan, [model], dt=0.1)
    assert result.makespan == pytest.approx(0.11)
    assert result.cost == pytest.approx(plan_cost(plan, [model]))
    assert torch.equal(result.paths[0][result.tick_index], source)


def test_physical_replay_uses_tick_time_not_padded_waypoint_rows():
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    source = torch.tensor([[0.0], [0.01], [0.02]])
    result = retime(TickPlan([source]), [model], dt=0.1)
    assert result.paths[0].shape[0] == 3
    assert result.physical_paths()[0].squeeze(-1).tolist() == pytest.approx(
        [0.0, 0.02]
    )


def test_event_tick_cannot_overwrite_the_final_replay_state():
    model = CostModel(CostConfig(), torch.tensor([1.0]))
    source = torch.tensor([[0.0], [1.0], [2.0]])
    plan = TickPlan(
        [source], events=((1, 0, Event(1, "attach")),)
    )
    result = retime(plan, [model], dt=3.0)
    assert torch.equal(result.paths[0][-1], source[-1])
