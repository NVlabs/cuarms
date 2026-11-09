# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Behavioral tests of the SIPP-refiner search (refine/sipp.py) against an
exhaustive space-time reference.

The search minimizes the robot's OWN plan-cost contribution in the ONE
CostModel currency — moves at edge_costs/trace_cost, plus the frozen
team's floored clock at arrival times (w_mk + w_soc), i.e. waits are
charged and own/frozen concurrency is never credited; exact TEAM-cost
soundness lives in the REFINER's acceptance (plan_cost strict decrease),
not here.
The reference optimum is a forward min-cost DP over every (stage, node,
tick) that re-derives the transition rules literally from the same
SafeIntervalTable masks — python loops, no import of the search's label/
heap machinery; the cost spec itself (CostModel, frozen_timeline) is
shared because it IS the currency under test — so a float-exact match on
g (tolerance covers summation order only) is the no-surrogate guarantee
ON THESE SCENARIOS. It is scenario-scoped, not universal: single-label
(g, tick) dominance (sipp.push) can drop the DP optimum where free
frozen-idle waits decouple g from own cost, which is why completion is
stamped reason="completed", never an optimality claim.
A frozen robot that only HOLDS makes waiting free (those ticks retime to
zero), so scenarios where waiting must cost time carry a "metronome":
a frozen robot shuttling a short far-away edge, ticking the clock at a
constant 0.0375 s/tick.
Each search state carries a single label (its own arrival), priced by the
problem's weighted cost.

Scripted incumbents only, no RNG (the sipp seed is exercised for
determinism, not variety). Toy cheat sheet (toy.py / sit_test.py): robots
are 0.1-radius spheres hitting under 0.205 (table margin); nodes sit 0.3
apart; edges carry 4 source-exclusive samples; unit joint velocity makes
one edge cost 0.3 s (0.075 s per tick segment).
"""
import pytest
import torch

from cuarms.candidates import Edge
from cuarms.config import with_cost_spec
from cuarms.preflight import run_preflight
from cuarms.problem import Problem, ManipPrimitive, ModeMap, Stage
from cuarms.refine.score import frozen_timeline
from cuarms.refine.sipp import SippPath, sipp
from cuarms.refine.sit import build_sit
from cuarms.retime import cumulative_times
from cuarms.roadmap import build_roadmap
from cuarms.segments import (
    Hold,
    ManipSeg,
    Segment,
    assemble_segments,
    sequence_boundaries,
)
from toy import (
    add_held_pool,
    agent_spec,
    edge_seg,
    line_with_siding,
    min_separation,
    pick_primitive,
    toy_roadmap_config,
    toy_fk,
    toy_config,
    trivial_modes,
)


# --------------------------------------------------------------------------
# Reference optimum: exhaustive min-cost DP over (stage, node, tick).


def _tick_set(intervals, horizon):
    out = [False] * horizon
    for first, last in intervals:
        for t in range(first, last):
            out[t] = True
    return out


def _dp_min_cost(problem, robot, sequences, plan, table):
    """The unified-currency optimum by brute force: forward min-cost DP
    over every (stage, node, tick), transitions re-derived with python
    loops — wait one safe tick, traverse an edge from a safe start into a
    safe arrival (charged CostModel.edge_costs), start a realization at
    the next tick when the table allows (charged trace_cost); EVERY
    transition also pays (w_mk + w_soc) times the frozen clock over its
    span (sipp.py's uncredited-concurrency rule). Returns the cheapest
    terminal cost (goal node of the final stage, holdable through the
    horizon; trailing holds uncharged) or None."""
    spec = problem.agents[robot]
    stages, num_stages = spec.stages, len(spec.stages)
    roadmap, n, horizon = spec.roadmap, spec.roadmap.ticks_per_edge, table.horizon
    w_time = spec.cost.w_mk + spec.cost.w_soc
    edge_cost = spec.cost.edge_costs(
        roadmap.nodes, roadmap.edge_from, roadmap.edge_to
    ).tolist()
    clock = cumulative_times(frozen_timeline(problem, robot, sequences, plan)).tolist()

    group_of, manips_done = [], 0
    for stage in stages:
        group_of.append(min(manips_done, len(table.held_of) - 1))  # leg index
        if stage.manips:
            manips_done += 1

    def advance(stage, node):
        while (
            stage < num_stages - 1
            and not stages[stage].manips
            and node in stages[stage].goals
        ):
            stage += 1
        return stage

    node_safe = [
        [_tick_set(ivls, horizon) for ivls in leg] for leg in table.node_intervals
    ]
    edge_safe = [
        [_tick_set(ivls, horizon) for ivls in leg] for leg in table.edge_start_intervals
    ]
    manip_safe = [
        [_tick_set(ivls, horizon) for ivls in per_stage]
        for per_stage in table.manip_start_intervals
    ]

    inf = float("inf")
    dp = [
        [[inf] * horizon for _ in range(roadmap.num_nodes)] for _ in range(num_stages)
    ]
    start_node = sequences[robot][0].node
    dp[advance(0, start_node)][start_node][0] = 0.0
    best = inf

    def relax(stage, node, tick, value):
        if value < dp[stage][node][tick]:
            dp[stage][node][tick] = value

    for t in range(horizon):
        for stage in range(num_stages):
            group = group_of[stage]
            for node in range(roadmap.num_nodes):
                g = dp[stage][node][t]
                if g == inf:
                    continue
                if (
                    stage == num_stages - 1
                    and node in stages[stage].goals
                    and t >= table.goal_holding[group][node]
                ):
                    best = min(best, g)  # terminal: hold to the end, uncharged
                if t + 1 < horizon and node_safe[group][node][t + 1]:
                    relax(stage, node, t + 1, g + w_time * (clock[t + 1] - clock[t]))
                for edge in roadmap.out_edges[node]:
                    if t + n < horizon and edge_safe[group][edge][t]:
                        target = int(roadmap.edge_to[edge])
                        if node_safe[group][target][t + n]:
                            relax(advance(stage, target), target, t + n,
                                  g + edge_cost[edge]
                                  + w_time * (clock[t + n] - clock[t]))
                for r, prim in enumerate(stages[stage].manips):
                    start, width = t + 1, prim.ticks
                    if prim.entry_node != node or start < table.earliest_start[stage]:
                        continue
                    if start > horizon - width or not manip_safe[stage][r][start]:
                        continue
                    new_group = group_of[stage + 1]
                    if not node_safe[new_group][prim.exit_node][start + width - 1]:
                        continue
                    relax(advance(stage + 1, prim.exit_node), prim.exit_node,
                          start + width - 1,
                          g + spec.cost.trace_cost(prim.q_trace, prim.min_duration)
                          + w_time * (clock[start + width - 1] - clock[t]))
    return None if best == inf else best


# --------------------------------------------------------------------------
# Shared checks.


def _assert_exact(problem, robot, sequences, plan, table, path: SippPath):
    """The no-surrogate guarantee: the search's g equals the exhaustive
    DP's minimum in the unified currency (float tolerance covers
    summation order only), and the emitted segments span exactly the
    horizon and assemble against the frozen rest."""
    reference = _dp_min_cost(problem, robot, sequences, plan, table)
    assert reference is not None
    assert path.g == pytest.approx(reference, abs=1e-5)
    candidate = [
        path.segments if i == robot else sequences[i]
        for i in range(problem.num_agents)
    ]
    candidate_plan = assemble_segments(problem, candidate)
    bounds = sequence_boundaries(problem, robot, path.segments)
    assert bounds[-1] == table.horizon
    return candidate_plan


def _solve(problem, sequences, robot=0, **kwargs):
    plan = assemble_segments(problem, sequences)
    table = build_sit(problem, robot, sequences, plan)
    path, stats = sipp(problem, robot, sequences, plan, table, **kwargs)
    return plan, table, path, stats


def _visited_nodes(segments: list[Segment]) -> set:
    out = set()
    for segment in segments:
        if isinstance(segment, Edge):
            out.add(segment.node)
        elif isinstance(segment, Hold) and segment.node is not None:
            out.add(segment.node)
    return out


def _signature(segments: list[Segment]) -> list:
    out = []
    for segment in segments:
        if isinstance(segment, Edge):
            out.append(("edge", segment.edge))
        elif isinstance(segment, Hold):
            out.append(("hold", segment.ticks, segment.node))
        else:
            assert isinstance(segment, ManipSeg)
            out.append(("manip", segment.prim.op, segment.prim.entry_node, segment.pad))
    return out


# --------------------------------------------------------------------------
# Scenarios (scripted incumbents; robot 0 is always the replanned one).


def _travel_incumbent(dwell, goal, stages_extra=()):
    """line_with_siding: frozen robot 1 walks 5 -> 3, dwells, walks back;
    robot 0 (idle incumbent at node 0) is replanned toward `goal`."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    stages = [Stage(goals=frozenset([g])) for g in (*stages_extra, goal)]
    specs = [
        agent_spec(roadmap, 0, stages, config),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([5]))], config, agent=1),
    ]
    counts = [len(spec.stages) for spec in specs]
    problem = Problem(agents=specs, modes=trivial_modes(2, counts), config=config)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    first, mid, last = dwell
    r1 = [
        Hold(roadmap.nodes[5], first, 5),
        edge(5, 4), edge(4, 3),
        Hold(roadmap.nodes[3], mid, 3),
        edge(3, 4), edge(4, 5),
        Hold(roadmap.nodes[5], last, 5),
    ]
    total = first + mid + last + 4 * roadmap.ticks_per_edge
    r0 = [Hold(roadmap.nodes[0], total, 0)]
    return problem, [r0, r1], roadmap


def _metronome(roadmap, a: int, b: int, ticks: int) -> list[Segment]:
    """Frozen clock source: shuttle a <-> b until `ticks` is filled
    (trailing hold once a cycle no longer fits). Over a 0.15-long edge the
    clock advances a constant 0.0375 s/tick while shuttling."""
    n, sequence = roadmap.ticks_per_edge, []
    while ticks >= 2 * n:
        sequence += [edge_seg(roadmap, a, b), edge_seg(roadmap, b, a)]
        ticks -= 2 * n
    if ticks:
        sequence.append(Hold(roadmap.nodes[a], ticks, a))
    return sequence


def _grid_roadmap():
    """2 x 4 grid (bottom corridor nodes 0..3, top corridor 4..7), one
    parking spot 8 above node 6 (off both corridors), and a metronome
    refiner 9-10 below the bottom corridor (0.3 clear of it)."""
    xs = torch.arange(4, dtype=torch.float32) * 0.3
    bottom = torch.stack([xs, torch.zeros(4)], dim=1)
    top = torch.stack([xs, torch.full((4,), 0.3)], dim=1)
    parking = torch.tensor([[0.6, 0.6]])
    refiner = torch.tensor([[0.0, -0.3], [0.15, -0.3]])
    forced = torch.cat([bottom, top, parking, refiner], dim=0)
    return build_roadmap(
        forced,
        torch.zeros((0, 2)),
        lambda q: torch.ones(q.shape[0], dtype=torch.bool),
        toy_roadmap_config(),
    )


def _grid_incumbent(blocker_hold: int, horizon: int, weights=(1.0, 0.0, 0.0)):
    """Grid world: robot 0 is replanned 0 -> 3 along the bottom corridor;
    frozen robot 1 parks ON node 2 for `blocker_hold` ticks before
    retreating through node 6 to the parking spot 8 for good; frozen
    robot 2 is the metronome — waiting the blocker out costs charged
    clock, the 5-edge top-corridor detour costs 2 extra edges of own
    time and distance."""
    roadmap = _grid_roadmap()
    config = with_cost_spec(toy_config(), weights=weights)
    n = roadmap.ticks_per_edge
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([3]))], config),
        agent_spec(roadmap, 2, [Stage(goals=frozenset([8]))], config, agent=1),
        agent_spec(roadmap, 9, [Stage(goals=frozenset([9]))], config, agent=2),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(3, [1, 1, 1]), config=config)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    r0 = [Hold(roadmap.nodes[0], horizon, 0)]
    r1 = [
        Hold(roadmap.nodes[2], blocker_hold, 2),
        edge(2, 6), edge(6, 8),
        Hold(roadmap.nodes[8], horizon - blocker_hold - 2 * n, 8),
    ]
    r2 = _metronome(roadmap, 9, 10, horizon)
    return problem, [r0, r1, r2], roadmap


def _pick_incumbent():
    """The sit_test pick scenario minus members: robot 0 (replanned)
    picks op 1 at node 1 REQUIRING frozen op 0, which robot 1 completes
    at node 4 (completion tick 7) before walking 4 -> 3 -> 2 -> 1 and
    parking AT node 1 from tick 20. 26-tick axis; op ids schedule-ordered."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim0 = pick_primitive(roadmap, anchor=1, op=1, agent=0)
    prim1 = pick_primitive(roadmap, anchor=4, op=0, agent=1)
    specs = [
        agent_spec(
            roadmap, 1,
            [
                Stage(goals=frozenset([1]), manip=prim0, requires=frozenset([0])),
                Stage(goals=frozenset([0])),
            ],
            config, num_modes=4,
        ),
        agent_spec(
            roadmap, 4,
            [Stage(goals=frozenset([4]), manip=prim1), Stage(goals=frozenset([1]))],
            config, num_modes=4,
        agent=1),
    ]
    add_held_pool(specs[0], 1)
    add_held_pool(specs[1], 0)
    combos = {
        (c0, c1): (1 if c0 >= 1 else 0) + (2 if c1 >= 1 else 0)
        for c0 in range(3)
        for c1 in range(3)
    }
    held = {(0, m): 1 for m in (1, 3)} | {(1, m): 0 for m in (2, 3)}
    modes = ModeMap(num_modes=4, mode_of_stages=combos, held=held)
    problem = Problem(agents=specs, modes=modes, config=config)
    run_preflight(problem, toy_fk)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    r0 = [
        Hold(roadmap.nodes[1], 9, 1),
        ManipSeg(prim0, pad=2),
        edge(1, 0),
        Hold(roadmap.nodes[0], 8, 0),
    ]
    r1 = [
        Hold(roadmap.nodes[4], 2, 4),
        ManipSeg(prim1, pad=3),
        edge(4, 3), edge(3, 2), edge(2, 1),
        Hold(roadmap.nodes[1], 6, 1),
    ]
    return problem, [r0, r1], roadmap


def _multi_goal_incumbent(blocker_hold: int):
    """One op, two realizations: pA at node 1 (one edge from the start)
    vs pB at node 4 (two edges away). Robot 0 starts at node 2 and must
    return there; the frozen robot squats ON node 1 for `blocker_hold`
    ticks before retreating to node 0, and a metronome (nodes 6-7, below
    the line) keeps the clock running, so the choice is charged waiting
    vs the far realization's 2 extra edges: a short squat keeps the near
    realization cheaper, a long one makes the far one cheaper."""
    xs = torch.arange(6, dtype=torch.float32) * 0.3
    line = torch.stack([xs, torch.zeros(6)], dim=1)
    refiner = torch.tensor([[0.0, -0.3], [0.15, -0.3]])
    roadmap = build_roadmap(
        torch.cat([line, refiner], dim=0),
        torch.zeros((0, 2)),
        lambda q: torch.ones(q.shape[0], dtype=torch.bool),
        toy_roadmap_config(),
    )
    config = toy_config()
    n = roadmap.ticks_per_edge
    pa = _still_primitive(roadmap, 1, op=0)
    pb = _still_primitive(roadmap, 4, op=0)
    specs = [
        agent_spec(
            roadmap, 2,
            [Stage(goals=frozenset([1, 4]), manips=(pa, pb)), Stage(goals=frozenset([2]))],
            config,
        ),
        agent_spec(roadmap, 1, [Stage(goals=frozenset([0]))], config, agent=1),
        agent_spec(roadmap, 6, [Stage(goals=frozenset([6]))], config, agent=2),
    ]
    problem = Problem(
        agents=specs, modes=trivial_modes(3, [2, 1, 1]), config=config
    )
    run_preflight(problem, toy_fk)
    horizon = 40
    r0 = [Hold(roadmap.nodes[2], horizon, 2)]
    r1 = [
        Hold(roadmap.nodes[1], blocker_hold, 1),
        edge_seg(roadmap, 1, 0),
        Hold(roadmap.nodes[0], horizon - blocker_hold - n, 0),
    ]
    r2 = _metronome(roadmap, 6, 7, horizon)
    return problem, [r0, r1, r2], (pa, pb)


# --------------------------------------------------------------------------
# Tests.


@pytest.mark.parametrize(
    "dwell,goal,extra",
    [
        ((3, 5, 4), 3, ()),
        ((1, 9, 2), 4, ()),
        ((6, 2, 8), 3, (4,)),  # two travel stages: node 4, then node 3
        ((3, 5, 4), 6, ()),  # the siding node
    ],
)
def test_optimality_matches_space_time_dp(dwell, goal, extra):
    """The no-surrogate guarantee: the search's g equals the exhaustive
    (stage, node, tick) min-cost optimum in the unified currency."""
    problem, sequences, _ = _travel_incumbent(dwell, goal, extra)
    plan, table, path, stats = _solve(problem, sequences)
    assert path is not None and stats.completed and stats.reason == "completed"
    candidate_plan = _assert_exact(problem, 0, sequences, plan, table, path)
    assert min_separation(candidate_plan.paths) >= 0.205 - 1e-6
    for seed in (1, 2):
        _, _, again, _ = _solve(problem, sequences, seed=seed)
        assert again.g == path.g and again.arrival == path.arrival


def test_reroute_vs_wait_flips_with_block_length():
    """A frozen robot squats on the bottom corridor's node 2 before
    retreating for good, with the metronome charging every waited tick.
    Short squat: waiting it out is cheaper than the 5-edge top-corridor
    detour (0.6 s of extra own time). Long squat: the charged wait
    exceeds the detour."""
    top = {4, 5, 6, 7}
    quick, sequences, _ = _grid_incumbent(blocker_hold=4, horizon=44)
    plan, table, path, stats = _solve(quick, sequences)
    assert path is not None and stats.reason == "completed"
    assert not (_visited_nodes(path.segments) & top)  # waiting won
    _assert_exact(quick, 0, sequences, plan, table, path)

    slow, sequences, _ = _grid_incumbent(blocker_hold=28, horizon=44)
    plan, table, path, stats = _solve(slow, sequences)
    assert path is not None and stats.reason == "completed"
    assert _visited_nodes(path.segments) & top  # the detour won
    _assert_exact(slow, 0, sequences, plan, table, path)


def test_precedence_delays_the_manipulation():
    """earliest_start folds the frozen prerequisite (op 0 completes at
    tick 7) into the table; the search may not start its own pick before
    tick 8 even though it stands on the entry node from tick 0, and the
    completion ordering holds on the assembled candidate."""
    problem, sequences, _ = _pick_incumbent()
    plan, table, path, stats = _solve(problem, sequences)
    assert table.earliest_start == [8, 0]
    assert path is not None and stats.reason == "completed"
    bounds = sequence_boundaries(problem, 0, path.segments)
    manip_ticks = [
        (segment, first)
        for segment, first in zip(path.segments, bounds)
        if isinstance(segment, ManipSeg)
    ]
    assert len(manip_ticks) == 1
    segment, start = manip_ticks[0]
    assert start >= 8
    completion = start + segment.prim.ticks - 1
    assert completion > plan.stage_completion_ticks[(1, 0)] == 7
    _assert_exact(problem, 0, sequences, plan, table, path)


@pytest.mark.parametrize(
    "blocker_hold,expected_entry",
    [(2, 1), (30, 4)],  # short squat -> near node; long squat -> far node
)
def test_multi_goal_stage_picks_the_cheaper_realization(blocker_hold, expected_entry):
    problem, sequences, prims = _multi_goal_incumbent(blocker_hold)
    plan, table, path, stats = _solve(problem, sequences)
    assert path is not None and stats.reason == "completed"
    chosen = [s.prim for s in path.segments if isinstance(s, ManipSeg)]
    assert len(chosen) == 1 and chosen[0].entry_node == expected_entry
    _assert_exact(problem, 0, sequences, plan, table, path)


def test_identical_seeds_identical_segments():
    problem, sequences, _ = _grid_incumbent(blocker_hold=4, horizon=44)
    _, _, first, _ = _solve(problem, sequences, seed=3)
    _, _, second, _ = _solve(problem, sequences, seed=3)
    assert _signature(first.segments) == _signature(second.segments)
    assert first.g == second.g and first.arrival == second.arrival
    _, _, other_seed, _ = _solve(problem, sequences, seed=11)
    assert other_seed.g == first.g  # both cost-optimal


def test_distance_term_flips_the_route():
    """The sod term steering the SEARCH: with the blocker squatting just
    long enough, the charged wait outprices the top-corridor detour on
    time alone — but the detour's 2 extra edges of joint distance flip
    the choice back to waiting under (1, 1, 1). Both runs match the DP
    in their own currency; the blend stays deterministic."""
    top = {4, 5, 6, 7}
    timed, sequences, _ = _grid_incumbent(blocker_hold=24, horizon=44)
    plan, table, path, stats = _solve(timed, sequences)
    assert path is not None and stats.reason == "completed"
    assert _visited_nodes(path.segments) & top  # time alone: the detour
    _assert_exact(timed, 0, sequences, plan, table, path)

    blended, sequences, _ = _grid_incumbent(
        blocker_hold=24, horizon=44, weights=(1.0, 1.0, 1.0)
    )
    plan, table, path, stats = _solve(blended, sequences)
    assert path is not None and stats.reason == "completed"
    assert not (_visited_nodes(path.segments) & top)  # distance: waiting
    _assert_exact(blended, 0, sequences, plan, table, path)
    _, _, again, _ = _solve(blended, sequences, seed=7)
    assert _signature(again.segments) == _signature(path.segments)


def test_unreachable_goal_returns_none():
    """The frozen robot parks on the goal node through the final tick, so
    no terminal hold exists inside the FIXED horizon: (None, stats),
    counted — never a silent partial itinerary."""
    problem, sequences, _ = _travel_incumbent((3, 5, 4), 5)
    _, _, path, stats = _solve(problem, sequences)
    assert path is None and not stats.completed and stats.reason == "exhausted"


def test_expansion_cap_bails_deterministically():
    problem, sequences, _ = _travel_incumbent((3, 5, 4), 3)
    _, _, path, stats = _solve(problem, sequences, max_expansions=0)
    assert path is None and stats.reason == "cap" and stats.expansions == 0


def test_deadline_bails_like_the_cap():
    """budget_seconds mode bounds the search INSIDE one iteration: an
    already-expired deadline stops the expansion loop with its own reason
    (the same best-completion salvage as the cap)."""
    import time

    problem, sequences, _ = _travel_incumbent((3, 5, 4), 3)
    _, _, path, stats = _solve(problem, sequences, deadline=time.monotonic() - 1.0)
    assert path is None and stats.reason == "deadline" and stats.expansions == 0
    # No deadline (the budget_iterations default): same problem solves.
    _, _, path, stats = _solve(problem, sequences)
    assert path is not None and stats.reason == "completed"


def _two_goal_tie_incumbent():
    """line_with_siding: robot 0 (idle incumbent at node 2) is replanned
    toward a final travel stage with TWO holdable goals {1, 3}, each one
    edge away; the frozen robot idles far off at node 5. The terminal
    entry and the rival goal's label tie on f, so the heap's seeded
    tie-break decides which pops first."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    specs = [
        agent_spec(roadmap, 2, [Stage(goals=frozenset([1, 3]))], config),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([5]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)
    horizon = 20
    r0 = [Hold(roadmap.nodes[2], horizon, 2)]
    r1 = [Hold(roadmap.nodes[5], horizon, 5)]
    return problem, [r0, r1]


def test_cap_salvages_best_completion_on_heap():
    """The cap's best-so-far salvage: after two expansions one goal's
    terminal entry sits ON the heap; seeds where the rival goal's tied
    label pops first hit the cap and must salvage that completion —
    feasible, horizon-spanning, and exactly the DP minimum (both goals
    tie at one edge's cost). Seeds where the terminal pops first finish
    "completed"."""
    problem, sequences = _two_goal_tie_incumbent()
    salvaged = 0
    for seed in range(8):
        plan, table, path, stats = _solve(
            problem, sequences, seed=seed, max_expansions=2
        )
        assert path is not None and stats.completed
        if stats.reason == "completed":
            continue
        assert stats.reason == "cap" and stats.expansions == 2
        salvaged += 1
        reference = _dp_min_cost(problem, 0, sequences, plan, table)
        assert path.g == pytest.approx(reference, abs=1e-5)
        bounds = sequence_boundaries(problem, 0, path.segments)
        assert bounds[-1] == table.horizon
        candidate = [path.segments, sequences[1]]
        candidate_plan = assemble_segments(problem, candidate)
        assert min_separation(candidate_plan.paths) >= 0.205 - 1e-6
    assert salvaged, "no seed in 0..7 popped the rival label first — widen the sweep"


def test_unreachable_heuristic_pruned_outright():
    """The inf guard in push: a state with inf h can never complete inside
    any horizon — it must be pruned outright, never heaped (an inf f would
    also poison the heap's tie-break arithmetic)."""

    class _Unreachable:
        def __init__(self, num_edges: int) -> None:
            self.edge_weights = torch.zeros(num_edges)  # cost rows still consumed

        def h(self, stage: int, node: int) -> float:
            return float("inf")

    problem, sequences, _ = _travel_incumbent((3, 5, 4), 3)
    plan = assemble_segments(problem, sequences)
    table = build_sit(problem, 0, sequences, plan)
    path, stats = sipp(
        problem, 0, sequences, plan, table,
        heuristic=_Unreachable(problem.agents[0].roadmap.num_edges),
    )
    assert path is None and stats.reason == "exhausted" and stats.generated == 0


def _still_primitive(
    roadmap, anchor: int, op: int, min_duration: float = 0.2
) -> ManipPrimitive:
    """3-tick still manipulation at `anchor`, nothing held (the dwell
    floor keeps its cost positive)."""
    return ManipPrimitive(
        agent=0,
        op=op,
        entry_node=anchor,
        exit_node=anchor,
        q_trace=roadmap.nodes[anchor].unsqueeze(0).repeat(3, 1),
        min_duration=min_duration,
    )
