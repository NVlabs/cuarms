# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Manip slot realization: a manip-bearing candidate realizes
[travel, trace, hold-padding, travel] through the ONE layout (realize);
post-manip slots obey the SUCCESSOR mode's validity (through
ModeMap.mode_of semantics, overrides included); a primitive whose exit
node is invalid in the mapped successor mode is never admitted;
dwell floors never span
post-manip motion; an unmapped successor stage tuple yields Wait-only
continuations; a post-manip arrival credits the next travel stage at the
round boundary; and the fused swept set contains the entire realized
occupancy (the table's any-tick certificate)."""
import torch

from cuarms.candidates import (
    Candidate,
    Edge,
    Manip,
    Wait,
    build_sphere_plan,
    enumerate_candidates,
    nominal_tick_seconds,
    realize,
    valid_adjacency,
)
from cuarms.heuristic import slot_heuristic
from cuarms.preflight import run_preflight
from cuarms.problem import Event, Problem, ManipPrimitive, ModeMap, Stage
from cuarms.solve import solve
from slot_reference import _slot_tick_configs
from toy import (
    agent_spec,
    config_spheres,
    find_edge,
    lift_primitive as _lift_primitive,
    line_with_siding,
    toy_fk,
    toy_config,
    trivial_modes,
)


def _enumerate(spec, node, config, successor_mode=None):
    # The beam contract: heuristic tables, adjacency weights, and slot_cost
    # share one currency — the slot tables, as in the joint search.
    heuristic = slot_heuristic(spec)
    adjacency = valid_adjacency(spec, heuristic.edge_weights, mode=0)
    successor = (
        None
        if successor_mode is None
        else valid_adjacency(spec, heuristic.edge_weights, mode=successor_mode)
    )
    successor_valid = (
        None
        if successor_mode is None
        else spec.validity.node[:, successor_mode].tolist()
    )
    return enumerate_candidates(
        spec, heuristic, node, 0, True, adjacency, successor, successor_valid,
        config.search, nominal_tick_seconds(spec, config),
        torch.Generator().manual_seed(0),
    )


def test_slot_tick_path_matches_the_layout():
    # Budget 12 (h3): [Edge(0->1), Manip(trace 3 + hold-padding 1),
    # Edge(1->2)] — the layout is the single source of the split and the
    # realized path follows it tick for tick.
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=3)
    prim = _lift_primitive(roadmap, anchor=1)
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    cand = next(
        c
        for c in _enumerate(spec, 0, config, successor_mode=0)
        if c.manip is prim
        and len(c.slots) == 3
        and isinstance(c.slots[2], Edge)
        and c.slots[2].node == 2
    )
    ticks = roadmap.ticks_per_edge
    budget = config.search.horizon * ticks
    layout = realize(cand.slots, ticks, config.search.horizon)
    assert layout.ticks == budget
    assert layout.slot_ranges == ((0, 4), (4, 8), (8, 12))
    assert layout.manip_slot == 1
    assert layout.trace_range == (4, 7) and layout.hold_range == (7, 8)
    assert layout.floor_range == (4, 8)  # trace + hold-padding, not the edge
    assert layout.post_manip == (False, False, True)
    first_slot, _, last_slot = cand.slots
    assert int(roadmap.edge_from[first_slot.edge]) == 0 and first_slot.node == 1
    assert cand.end_node == last_slot.node == 2
    configs = _slot_tick_configs(problem, 0, cand, layout, start_node=0)
    assert configs.shape[0] == budget
    assert torch.equal(configs[:ticks], roadmap.edge_ticks[first_slot.edge])
    assert torch.equal(configs[ticks : ticks + prim.ticks], prim.q_trace)
    assert torch.equal(configs[ticks + prim.ticks], prim.q_trace[-1])  # padding at exit
    assert torch.equal(configs[-ticks:], roadmap.edge_ticks[last_slot.edge])


def test_post_manip_slots_obey_successor_mode_validity():
    # The manip flips mode 0 -> 1; edges between 2 and 3 exist only in mode
    # 0. Both next-stage goals {1, 3} are one edge from the exit and the
    # merit order prefers 3 — under mode 1 the post-manip edge must route
    # to 1.
    roadmap, _ = line_with_siding()
    config = toy_config()

    def solve_with(successor_mode):
        prim = _lift_primitive(roadmap, anchor=2)
        stages = [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([1, 3]))]
        spec = agent_spec(roadmap, 2, stages, config, num_modes=2)
        blocked = ((roadmap.edge_from == 2) & (roadmap.edge_to == 3)) | (
            (roadmap.edge_from == 3) & (roadmap.edge_to == 2)
        )
        spec.validity.edge[blocked, 1] = False
        modes = ModeMap(num_modes=2, mode_of_stages={(0,): 0, (1,): successor_mode}, held={})
        result = solve(Problem(agents=[spec], modes=modes, config=config), fk_spheres=toy_fk)
        assert result.stats.solved
        return result

    restricted = solve_with(successor_mode=1)
    chosen = restricted.rounds[0][0]
    assert [slot.node for slot in chosen.slots if isinstance(slot, Edge)] == [1]
    assert restricted.plan.paths[0][-1].allclose(roadmap.nodes[1])
    # Identical geometry under an all-valid successor takes the blocked
    # edge: the reroute above is successor-mode validity, nothing else.
    free = solve_with(successor_mode=0)
    assert [slot.node for slot in free.rounds[0][0].slots if isinstance(slot, Edge)] == [3]
    assert free.plan.paths[0][-1].allclose(roadmap.nodes[3])


def test_manip_admission_requires_exit_valid_in_successor_mode():
    # The manip flips mode 0 -> 1 and node 2 is invalid in mode 1.
    # Realization A enters/exits at 2 — where the agent starts, so admission
    # ranking would otherwise commit it round 1; realization B at 4.
    # Enumeration must drop A, solve() must route to B, and with B absent
    # return None rather than a plan parked on an invalid node.
    roadmap, _ = line_with_siding()
    config = toy_config()
    modes = ModeMap(num_modes=2, mode_of_stages={(0,): 0, (1,): 1}, held={})

    def make_spec(prims, next_goals):
        stages = [
            Stage(goals=frozenset(p.entry_node for p in prims), manips=tuple(prims)),
            Stage(goals=frozenset(next_goals)),
        ]
        spec = agent_spec(roadmap, 2, stages, config, num_modes=2)
        spec.validity.node[2, 1] = False
        return spec

    prim_a = _lift_primitive(roadmap, anchor=2)
    prim_b = _lift_primitive(roadmap, anchor=4)
    spec = make_spec([prim_a, prim_b], next_goals=[5])
    cands = _enumerate(spec, 2, config, successor_mode=1)
    assert not any(c.manip is prim_a for c in cands)
    # Travel and pure-wait candidates are untouched by the admission gate.
    assert any(c.is_pure_wait for c in cands)
    assert any(c.manip is None and not c.is_pure_wait for c in cands)

    result = solve(Problem(agents=[spec], modes=modes, config=config), fk_spheres=toy_fk)
    assert result.stats.solved
    committed = [c.manip for r in result.rounds for c in r if c.manip is not None]
    assert committed == [prim_b]
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[5])

    lone = make_spec([prim_a], next_goals=[1])
    result = solve(Problem(agents=[lone], modes=modes, config=config), fk_spheres=toy_fk)
    assert not result.stats.solved


class _SingleMode(ModeMap):
    """roboballet's SingleModeMap pattern: empty dict, mode_of overridden."""

    def __init__(self) -> None:
        super().__init__(num_modes=1, mode_of_stages={}, held={})

    def mode_of(self, stages: tuple[int, ...]) -> int:
        return 0


def test_mode_of_override_supplies_successor_adjacency():
    # A mode_of() override with an EMPTY mode_of_stages dict must still
    # yield successor adjacency for post-manip slots and pass preflight's
    # final-mode check: lacam and preflight go through
    # mode_of_or_none, never the raw dict.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _lift_primitive(roadmap, anchor=2)
    spec = agent_spec(
        roadmap, 2, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    problem = Problem(agents=[spec], modes=_SingleMode(), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    chosen = result.rounds[0][0]
    assert chosen.manip is prim
    assert any(isinstance(slot, Edge) for slot in chosen.slots[1:])
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[3])


def test_floor_excludes_post_manip_motion():
    # Dwell manip (0.3 s, span 1) followed by a post-manip edge: the floor
    # spans the trace plus the hold-padding only — round ticks 1..8 are
    # trace 1-3, padding 4, edge 5-8, so the floor must end before the
    # edge's first segment (tick 4 -> 5).
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _lift_primitive(roadmap, anchor=2, min_duration=0.3)
    spec = agent_spec(
        roadmap, 2, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved and result.stats.rounds == 1
    chosen = result.rounds[0][0]
    assert chosen.manip is prim and isinstance(chosen.slots[-1], Edge)
    ticks = roadmap.ticks_per_edge
    edge_first_segment = 1 + result.stats.round_ticks - ticks - 1
    [floor] = result.plan.time_floors
    assert floor.last < edge_first_segment
    assert (floor.first, floor.last, floor.seconds) == (1, 3, 0.3)
    assert result.plan.paths[0][4].allclose(roadmap.nodes[2])  # padding at the exit
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[3])


def test_unmapped_successor_yields_wait_only_continuations():
    # No successor adjacency (unmapped advanced tuple): manip candidates are
    # still emitted, all their post-manip slots Wait. A manip in the FINAL
    # stage scores h == 0 everywhere after it, so the merit tie-break keeps
    # the still shape first (done agents do not drift by default).
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _lift_primitive(roadmap, anchor=2)
    spec = agent_spec(
        roadmap, 2, [Stage(goals=frozenset([2]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    def after_manip(cand):
        index = next(i for i, slot in enumerate(cand.slots) if isinstance(slot, Manip))
        return cand.slots[index + 1 :]

    cands = [c for c in _enumerate(spec, 2, config, successor_mode=None) if c.manip is prim]
    assert cands
    assert all(isinstance(slot, Wait) for c in cands for slot in after_manip(c))
    final = agent_spec(roadmap, 2, [Stage(goals=frozenset([2]), manip=prim)], config)
    best = next(c for c in _enumerate(final, 2, config, successor_mode=0) if c.manip is prim)
    assert all(isinstance(slot, Wait) for slot in after_manip(best))


def test_solve_succeeds_with_unmapped_successor_tuple():
    # Agent 1's op requires agent 0's, so the app maps only reachable stage
    # tuples — (0, 1) is absent. Expansion probes it for agent 1's
    # post-manip slots (defensive Wait-only) and the solve still completes,
    # in order.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim0 = _lift_primitive(roadmap, anchor=1, op=0)
    prim1 = _lift_primitive(roadmap, anchor=4, op=1, agent=1)
    specs = [
        agent_spec(
            roadmap, 1,
            [Stage(goals=frozenset([1]), manip=prim0), Stage(goals=frozenset([0]))],
            config,
        ),
        agent_spec(
            roadmap, 4,
            [
                Stage(goals=frozenset([4]), manip=prim1, requires=frozenset([0])),
                Stage(goals=frozenset([5])),
            ],
            config,
        agent=1),
    ]
    modes = ModeMap(num_modes=1, mode_of_stages={(0, 0): 0, (1, 0): 0, (1, 1): 0}, held={})
    result = solve(Problem(agents=specs, modes=modes, config=config), fk_spheres=toy_fk)
    assert result.stats.solved
    assert result.plan.stage_completion_rounds[(0, 0)] < result.plan.stage_completion_rounds[(1, 0)]
    blocked = result.rounds[result.plan.stage_completion_rounds[(0, 0)]][1]
    assert blocked.manip is None
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[0])
    assert result.plan.paths[1][-1].allclose(roadmap.nodes[5])


def test_post_manip_arrival_credits_travel_stage_at_round_boundary():
    # Round 1's post-manip edge ends ON the next travel stage's goal (node
    # 3), so the stage advances at the boundary and round 2 goes straight
    # for node 4 — without the credit a dedicated round would stand on 3
    # first.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _lift_primitive(roadmap, anchor=2)
    stages = [
        Stage(goals=frozenset([2]), manip=prim),
        Stage(goals=frozenset([3])),
        Stage(goals=frozenset([4])),
    ]
    spec = agent_spec(roadmap, 2, stages, config)
    problem = Problem(agents=[spec], modes=trivial_modes(1, [3]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    chosen = result.rounds[0][0]
    assert chosen.manip is prim
    assert [slot.node for slot in chosen.slots if isinstance(slot, Edge)] == [3]
    assert result.stats.rounds == 2
    assert result.plan.paths[0][result.stats.round_ticks].allclose(roadmap.nodes[3])
    assert result.plan.paths[0][-1].allclose(roadmap.nodes[4])


def test_edge_manip_wait_edge_layout_is_exact():
    # h4 [Edge 0->1, Manip(3-tick lift, close event, 0.3 s), Wait, Edge
    # 1->2]: the ONE layout yields the bit-exact tick path, anchors the
    # event inside the manip span, and floors through the post-manip Wait
    # but NEVER the trailing Edge motion.
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=4)
    anchor_q = roadmap.nodes[1]
    lift = anchor_q + torch.tensor([0.0, 0.2])
    prim = ManipPrimitive(
        agent=0,
        op=0,
        entry_node=1,
        exit_node=1,
        q_trace=torch.stack([anchor_q, lift, anchor_q]),
        min_duration=0.3,
        events=(Event(tick=1, kind="close"),),
    )
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([2]))], config
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    ticks = roadmap.ticks_per_edge
    e01, e12 = find_edge(roadmap, 0, 1), find_edge(roadmap, 1, 2)
    slots = (Edge(e01, 1), Manip(prim, 1), Wait(1), Edge(e12, 2))
    layout = realize(slots, ticks, config.search.horizon)
    assert layout.ticks == 4 * ticks
    assert layout.slot_ranges == ((0, 4), (4, 8), (8, 12), (12, 16))
    assert layout.manip_slot == 1
    assert layout.trace_range == (4, 7) and layout.hold_range == (7, 8)
    assert layout.event_ticks == (5,)  # prim tick 1, anchored in the span
    assert layout.floor_range == (4, 12)  # through the Wait, not the Edge
    assert layout.post_manip == (False, False, True, True)
    cand = Candidate(slots=slots, end_node=2, end_h=0.0)
    configs = _slot_tick_configs(problem, 0, cand, layout, start_node=0)
    expected = torch.cat(
        [
            roadmap.edge_ticks[e01],
            prim.q_trace,
            prim.q_trace[-1:],
            roadmap.nodes[1].unsqueeze(0).expand(ticks, -1),
            roadmap.edge_ticks[e12],
        ]
    )
    assert torch.equal(configs, expected)


def test_swept_set_covers_entire_realized_occupancy():
    # The table sees a manip-bearing candidate as ONE swept set (any-tick
    # rule); its soundness certificate is containment: every realized tick
    # sphere of [travel, trace, hold-padding, travel] lies inside a swept
    # sphere.
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=3)
    prim = _lift_primitive(roadmap, anchor=1)
    spec = agent_spec(
        roadmap, 0, [Stage(goals=frozenset([1]), manip=prim), Stage(goals=frozenset([3]))], config
    )
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    run_preflight(problem, toy_fk)
    cand = next(
        c
        for c in _enumerate(spec, 0, config, successor_mode=0)
        if len(c.slots) == 3
        and isinstance(c.slots[0], Edge)
        and isinstance(c.slots[1], Manip)
        and isinstance(c.slots[2], Edge)
    )
    plan = build_sphere_plan(
        spec, [cand], None, None, config.search.horizon, config.table, {}
    )
    assert plan.candidate_sources == [("swept", 0)]
    swept = plan.swept[0]
    swept = swept[swept[:, 3] > 0]  # drop PAD_RADIUS padding
    layout = realize(cand.slots, roadmap.ticks_per_edge, config.search.horizon)
    ticks = _slot_tick_configs(problem, 0, cand, layout, start_node=0)
    occupancy = config_spheres(ticks).reshape(-1, 4)
    gap = (
        (occupancy[:, None, :3] - swept[None, :, :3]).norm(dim=-1)
        + occupancy[:, None, 3]
        - swept[None, :, 3]
    )
    assert float(gap.min(dim=1).values.max()) <= 1e-5


def _dwell_primitive(roadmap, anchor, op, min_duration):
    q = roadmap.nodes[anchor]
    return ManipPrimitive(
        agent=0, op=op, entry_node=anchor, exit_node=anchor,
        q_trace=torch.stack([q, q]), min_duration=min_duration,
    )


def _chained_stages(roadmap, group, chunks=2, min_duration=0.2):
    """chunk 1 travel-reachable, chunks 2.. chained; one realization per
    node in `group` per chunk; final travel stage to node 3."""
    stages = []
    for offset in range(chunks):
        prims = tuple(_dwell_primitive(roadmap, node, op=offset, min_duration=min_duration)
                      for node in sorted(group))
        stages.append(Stage(goals=frozenset(group), manips=prims, chained=offset > 0))
    stages.append(Stage(goals=frozenset([3])))
    return stages


def test_chained_stage_pins_the_agent_wait_or_continue():
    """Facing a chained stage the beam emits NO travel BEFORE the chained
    manip: the agent waits or continues at its node — the dwell cannot
    migrate. Travel AFTER the chain's last chunk is legal (the dwell is
    complete; the successor is an ordinary travel stage)."""
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=3)
    stages = _chained_stages(roadmap, [1])
    spec = agent_spec(roadmap, 0, stages, config)
    heuristic = slot_heuristic(spec)
    adjacency = valid_adjacency(spec, heuristic.edge_weights, mode=0)
    cands = enumerate_candidates(
        spec, heuristic, 1, 1, True, adjacency, adjacency,
        spec.validity.node[:, 0].tolist(), config.search,
        nominal_tick_seconds(spec, config), torch.Generator().manual_seed(0),
    )
    assert cands, "the chained stage must still enumerate wait/continue"
    for cand in cands:
        for slot in cand.slots:
            if isinstance(slot, Manip):
                break  # post-chain travel is ordinary
            assert not isinstance(slot, Edge), cand.slots
    assert any(any(isinstance(slot, Manip) for slot in cand.slots) for cand in cands)

    blocked = enumerate_candidates(
        spec, heuristic, 1, 1, False, adjacency, adjacency,
        spec.validity.node[:, 0].tolist(), config.search,
        nominal_tick_seconds(spec, config), torch.Generator().manual_seed(0),
        travel_goal_cost=roadmap.dijkstra([0], heuristic.edge_weights).tolist(),
    )
    assert blocked and all(cand.is_pure_wait for cand in blocked)


def test_edges_blocked_after_manip_whose_successor_is_chained():
    """A candidate that executes chunk 1 mid-round may not travel afterwards
    (its successor stage is chained): slots after the Manip are Waits."""
    roadmap, _ = line_with_siding()
    config = toy_config(horizon=3)
    stages = _chained_stages(roadmap, [1])
    spec = agent_spec(roadmap, 0, stages, config)
    cands = _enumerate(spec, 0, config, successor_mode=0)
    manip_cands = [c for c in cands if any(isinstance(s, Manip) for s in c.slots)]
    assert manip_cands, "chunk 1 must be reachable by travel"
    for cand in manip_cands:
        after = False
        for slot in cand.slots:
            if isinstance(slot, Manip):
                after = True
            elif after:
                assert isinstance(slot, Wait), cand.slots


def test_chained_dwell_executes_contiguously_and_floors_sum():
    """End to end: a 2-chunk chained dwell solves, both chunks execute at
    the SAME node with no motion between them, and the retimed plan pays
    the full summed dwell."""
    from cuarms.retime import retime
    from cuarms.segments import Free, Hold, ManipSeg

    roadmap, _ = line_with_siding()
    config = toy_config(horizon=3)
    stages = _chained_stages(roadmap, [1], chunks=2, min_duration=0.2)
    spec = agent_spec(roadmap, 0, stages, config)
    problem = Problem(agents=[spec], modes=trivial_modes(1, [3]), config=config)
    result = solve(problem, fk_spheres=toy_fk)
    assert result.stats.solved
    sequence = result.segments[0]
    manips = [seg for seg in sequence if isinstance(seg, ManipSeg)]
    assert len(manips) == 2 and manips[0].prim.op == 0 and manips[1].prim.op == 1
    assert manips[0].prim.entry_node == manips[1].prim.entry_node
    between = sequence[sequence.index(manips[0]) + 1: sequence.index(manips[1])]
    assert all(isinstance(seg, Hold) for seg in between), between
    assert not any(isinstance(seg, Free) for seg in sequence)
    retimed = retime(result.plan, [spec.cost], dt=0.05)
    assert retimed.makespan >= 0.4 - 1e-6  # both chunk floors paid
