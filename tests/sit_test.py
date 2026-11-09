# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Parity of the SIPP-refiner safe-interval table (refine/sit.py) against a
brute-force reference built row-by-row on overlap._overlap_per_tick_ref.

Every table field is recomputed the literal way — one reference call per
pool row, explicit python loops for the s + i + 1 edge-start alignment,
member windows, exempt ops, sweep spans, span-reduced manip starts, and
precedence — and compared exactly (lazy rows materialize through list()).
The scripted incumbents need not be good plans; the table describes the
frozen geometry, whatever it is. Everything here is deterministic:
scripted sequences, seeded RNG only in the RoboBallet-scale perf scenario.

Toy geometry cheat sheet (see toy.py): robots are 0.1-radius spheres, so
two rows hit at distance < 0.205 (table margin) and a row hits a member at
distance < 0.18 (preflight margin -0.02); line nodes sit 0.3 apart, edges
carry 4 source-exclusive samples 0.075 apart; a held object rides
GRASP_DY = 0.2 above its carrier.
"""
import time

import pytest
import torch

from cuarms.overlap import _overlap_per_tick_ref
from cuarms.problem import Problem, ManipPrimitive, Member, ModeMap, Stage
from cuarms.preflight import run_preflight
from cuarms.refine.geometry import build_plan_geometry, held_after_manips
from cuarms.refine.sit import PairTableCache, build_sit
from cuarms.segments import Hold, ManipSeg, assemble_segments, sequence_boundaries
from cuarms.spheres import node_pool_index
from toy import (
    reference_flat_pool,
    GRASP_DY,
    add_held_pool,
    agent_spec,
    config_spheres,
    edge_seg,
    find_edge,
    held_grasp,
    line_with_siding,
    pick_primitive,
    toy_fk,
    toy_config,
    trivial_modes,
)


# --------------------------------------------------------------------------
# Brute-force reference: the literal rules, one _overlap_per_tick_ref call
# per row, python loops everywhere.


def _ref_row_blocked(rows: torch.Tensor, field: torch.Tensor, margin: float) -> torch.Tensor:
    """rows [R, S, 4] vs field [T, So, 4] -> [R, T], row by row."""
    out = []
    for r in range(rows.shape[0]):
        a = rows[r : r + 1].unsqueeze(1).expand(1, field.shape[0], -1, -1)
        out.append(_overlap_per_tick_ref(a, field.unsqueeze(0), margin)[0, 0])
    return torch.stack(out)


def _ref_set_hit(row: torch.Tensor, spheres: torch.Tensor, margin: float) -> bool:
    return bool(
        _overlap_per_tick_ref(
            row.reshape(1, 1, -1, 4), spheres.reshape(1, 1, -1, 4), margin
        )[0, 0, 0]
    )


def _ref_intervals(blocked_row: torch.Tensor) -> list:
    """[T] blocked -> sorted disjoint half-open free intervals."""
    out, start = [], None
    for t, hit in enumerate(blocked_row.tolist() + [True]):
        if not hit and start is None:
            start = t
        elif hit and start is not None:
            out.append((start, t))
            start = None
    return out


def _ref_goal_holding(blocked_row: torch.Tensor) -> int:
    hits = [t for t, hit in enumerate(blocked_row.tolist()) if hit]
    return hits[-1] + 1 if hits else 0


def _ref_masks(problem, robot, geometry, held_op) -> torch.Tensor:
    """The full [R, T] blocked mask of one held-op leg group: per-tick
    frozen field, then every TimedSet over its window — members at the
    preflight margin, frozen sweeps at the table margin, the robot's own
    sweeps skipped. Travel rows exempt ONLY the members the held op
    DELIMITS (produced_by / removed_by); ignore_members contacts (a
    support surface) coexist with a carry and stay checked."""
    pool = reference_flat_pool(problem.agents[robot].spheres, held_op)
    blocked = _ref_row_blocked(
        pool, geometry.others(robot), problem.config.table.margin
    )
    for ts in geometry.timed:
        if ts.robot == robot:
            continue
        if ts.robot is None:
            if held_op is not None and held_op in (ts.produced_by, ts.removed_by):
                continue
            margin = problem.config.preflight.member_margin
        else:
            margin = problem.config.table.margin
        for r in range(pool.shape[0]):
            if _ref_set_hit(pool[r], ts.spheres, margin):
                blocked[r, ts.first : ts.last] = True
    return blocked


def _ref_edge_start(sample_blocked, num_edges, n, horizon) -> torch.Tensor:
    """THE alignment oracle: start s is blocked iff any sample i of the
    edge is blocked at tick s + i + 1 (edge ticks are source-exclusive,
    target-inclusive), or the edge cannot finish inside the horizon."""
    out = torch.zeros((num_edges, horizon), dtype=torch.bool)
    for e in range(num_edges):
        for s in range(horizon):
            if s + n >= horizon:
                out[e, s] = True
                continue
            out[e, s] = any(
                bool(sample_blocked[e * n + i, s + i + 1]) for i in range(n)
            )
    return out


def _ref_manip_starts(problem, robot, geometry) -> list:
    spec = problem.agents[robot]
    horizon = geometry.ticks
    out = []
    for stage in spec.stages:
        per_stage = []
        for prim in stage.manips:
            ticks_blocked = _ref_row_blocked(
                prim.swept.unsqueeze(0),
                geometry.others(robot),
                problem.config.table.margin,
            )[0]
            for ts in geometry.timed:
                if ts.robot == robot:
                    continue
                if ts.robot is None:
                    if prim.op in ts.exempt_ops:
                        continue
                    margin = problem.config.preflight.member_margin
                else:
                    margin = problem.config.table.margin
                if _ref_set_hit(prim.swept, ts.spheres, margin):
                    ticks_blocked[ts.first : ts.last] = True
            start_blocked = torch.tensor(
                [
                    s + prim.ticks > horizon
                    or bool(ticks_blocked[s : s + prim.ticks].any())
                    for s in range(horizon)
                ]
            )
            per_stage.append(_ref_intervals(start_blocked))
        out.append(per_stage)
    return out


def _ref_earliest_starts(problem, robot, plan) -> list:
    completion = {}
    for agent, spec in enumerate(problem.agents):
        for idx, stage in enumerate(spec.stages):
            if stage.op is not None and (agent, idx) in plan.stage_completion_ticks:
                completion[stage.op] = plan.stage_completion_ticks[(agent, idx)]
    spec = problem.agents[robot]
    own = {stage.op for stage in spec.stages if stage.op is not None}
    out = []
    for stage in spec.stages:
        requires = set(stage.requires)
        if stage.op is not None:
            requires |= set(problem.extra_requires.get(stage.op, frozenset()))
        out.append(max((completion[op] + 1 for op in requires if op not in own), default=0))
    return out


def _assert_matches_reference(problem, robot, sequences, plan, table) -> None:
    geometry = build_plan_geometry(problem, sequences, plan)
    spec = problem.agents[robot]
    n = spec.roadmap.ticks_per_edge
    num_edges = spec.roadmap.num_edges
    assert table.horizon == geometry.ticks
    assert table.held_of == held_after_manips(problem, robot)
    for k, held_op in enumerate(table.held_of):
        blocked = _ref_masks(problem, robot, geometry, held_op)
        samples, nodes = blocked[: num_edges * n], blocked[num_edges * n :]
        assert list(table.node_intervals[k]) == [_ref_intervals(row) for row in nodes]
        assert list(table.goal_holding[k]) == [_ref_goal_holding(row) for row in nodes]
        starts = _ref_edge_start(samples, num_edges, n, geometry.ticks)
        assert list(table.edge_start_intervals[k]) == [
            _ref_intervals(row) for row in starts
        ]
    assert table.manip_start_intervals == _ref_manip_starts(problem, robot, geometry)
    assert table.earliest_start == _ref_earliest_starts(problem, robot, plan)


def _assert_tables_equal(a, b) -> None:
    assert a.robot == b.robot and a.horizon == b.horizon and a.held_of == b.held_of
    for k in range(len(a.held_of)):
        assert list(a.node_intervals[k]) == list(b.node_intervals[k])
        assert list(a.edge_start_intervals[k]) == list(b.edge_start_intervals[k])
        assert list(a.goal_holding[k]) == list(b.goal_holding[k])
    assert a.manip_start_intervals == b.manip_start_intervals
    assert a.earliest_start == b.earliest_start


# --------------------------------------------------------------------------
# Scenarios (scripted incumbents; robot 0 is always the replanned one).


def _travel_incumbent(dwell=(3, 5, 4)):
    """Pure travel: frozen robot 1 walks 5 -> 3, dwells, walks back while
    robot 0 (whole roadmap = rows) idles at node 0."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([5]))], config),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([5]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)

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
    return problem, [r0, r1]


def _probe_incumbent():
    """Frozen robot 1 sits far away except for ONE tick (tick 9) at an
    off-roadmap probe point 0.202 above sample i=2 of edge 0 -> 1 — inside
    the 0.205 hit limit of that sample only (every other row is at least
    0.2155 away)."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    specs = [
        agent_spec(roadmap, 0, [Stage(goals=frozenset([5]))], config),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([5]))], config, agent=1),
    ]
    problem = Problem(agents=specs, modes=trivial_modes(2, [1, 1]), config=config)
    probe = torch.tensor([0.225, 0.202])
    r1 = [
        Hold(roadmap.nodes[5], 9, 5),
        Hold(probe, 1, None, spheres=config_spheres(probe)),
        Hold(roadmap.nodes[5], 10, 5),
    ]
    r0 = [Hold(roadmap.nodes[0], 20, 0)]
    return problem, [r0, r1], roadmap


def _pick_incumbent(support: bool = False):
    """Two picks and three members on the 26-tick axis. Robot 0 (replanned,
    op 1) picks at node 1 over ticks [9, 14) and retreats to node 0; frozen
    robot 1 (op 0) picks at node 4 over ticks [2, 8) — completion tick 7 —
    then walks 4 -> 3 -> 2 -> 1 and parks AT node 1 from tick 20. Members:
    m0 = robot 0's own object above node 1 (removed_by op 1, exempt for the
    carry group), m1 = a placement above node 2 removed by frozen op 0
    (window [0, 8)), m2 = a placement at node 5 produced by frozen op 0
    (window [8, 26)). Op ids are schedule-ordered (frozen pick first).

    support=True adds m3: a PERMANENT fixture 0.35 above node 1, listed in
    the pick's ignore_members — within the 0.18 member hit limit of the
    held object riding at +0.2 (and of the pick's swept set) but out of
    reach of the bare robot. Trace contact is exempt (preflight and the
    manip rows), yet the fixture coexists with the carry, so carry TRAVEL
    near it must stay blocked — the exemption-narrowing plant."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim0 = pick_primitive(roadmap, anchor=1, op=1, agent=0)
    prim0.ignore_members = frozenset([0, 3]) if support else frozenset([0])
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

    def above(node):
        offset = roadmap.nodes[node] + torch.tensor([0.0, GRASP_DY])
        return config_spheres(offset).reshape(-1, 4)

    members = [
        Member(spheres=above(1), produced_by=None, removed_by=1),
        Member(spheres=above(2), produced_by=None, removed_by=0),
        Member(
            spheres=config_spheres(roadmap.nodes[5]).reshape(-1, 4),
            produced_by=0, removed_by=None,
        ),
    ]
    if support:
        fixture = roadmap.nodes[1] + torch.tensor([0.0, 0.35])
        members.append(
            Member(
                spheres=config_spheres(fixture).reshape(-1, 4),
                produced_by=None, removed_by=None,
            )
        )
    problem = Problem(agents=specs, modes=modes, config=config, members=members)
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


# --------------------------------------------------------------------------
# Tests.


def test_travel_table_matches_reference():
    problem, sequences = _travel_incumbent()
    plan = assemble_segments(problem, sequences)
    table = build_sit(problem, 0, sequences, plan)
    _assert_matches_reference(problem, 0, sequences, plan, table)
    assert table.held_of == [None]
    # The frozen walk really blocks something (the parity is not vacuous).
    assert table.node_intervals[0][3] != [(0, table.horizon)]
    assert table.pair_nnz > 0
    _assert_tables_equal(build_sit(problem, 0, sequences, plan), table)  # deterministic


def test_edge_start_alignment_is_source_exclusive():
    """The probe occupies tick 9 above sample i=2 of edge 0 -> 1, so the
    ONLY probe-blocked start is s = 9 - (2 + 1) = 6 — the s + i + 1
    alignment — plus the horizon tail (an edge must finish inside the
    horizon, blocking s >= T - n). The reverse edge's flipped tick order
    sees the probe as sample i=0, blocking s = 8."""
    problem, sequences, roadmap = _probe_incumbent()
    plan = assemble_segments(problem, sequences)
    table = build_sit(problem, 0, sequences, plan)
    fwd = find_edge(roadmap, 0, 1)
    rev = find_edge(roadmap, 1, 0)
    assert table.edge_start_intervals[0][fwd] == [(0, 6), (7, 16)]
    assert table.edge_start_intervals[0][rev] == [(0, 8), (9, 16)]
    # The probe grazes no node row (nearest node is 0.2155 away, over the
    # 0.205 limit): waiting at either endpoint stays legal throughout.
    assert table.node_intervals[0][0] == [(0, 20)]
    assert table.node_intervals[0][1] == [(0, 20)]
    _assert_matches_reference(problem, 0, sequences, plan, table)


def test_pick_table_matches_reference():
    problem, sequences, roadmap = _pick_incumbent()
    plan = assemble_segments(problem, sequences)
    table = build_sit(problem, 0, sequences, plan)
    _assert_matches_reference(problem, 0, sequences, plan, table)
    assert table.held_of == [None, 1]

    # PRECEDENCE: stage 0 requires frozen op 0, completed at tick 7.
    assert table.earliest_start == [8, 0]

    # MEMBER WINDOWS. m2 (produced at tick 7, resting AT node 5) blocks
    # node 5 for both leg groups exactly over [8, 26) — and a node blocked
    # at the final tick can never host a terminal hold.
    for k in (0, 1):
        assert table.node_intervals[k][5] == [(0, 8)]
        assert table.goal_holding[k][5] == 26
    # m1 (above node 2, removed at tick 7) reaches only the CARRY group's
    # held sphere: group None loses node 2 only to the frozen walk-by
    # [13, 18), the carry group additionally over m1's window [0, 8).
    assert table.node_intervals[0][2] == [(0, 13), (18, 26)]
    assert table.node_intervals[1][2] == [(8, 13), (18, 26)]

    # EXEMPT OPS: the carry group's node-1 row geometrically hits m0 (the
    # object it would itself be carrying) ...
    pool = reference_flat_pool(problem.agents[0].spheres, 1)
    row = pool[node_pool_index(roadmap, 1)]
    assert _ref_set_hit(row, problem.members[0].spheres, problem.config.preflight.member_margin)
    # ... yet stays free over m0's whole window [0, 14): only the frozen
    # robot's approach from tick 17 blocks it. Without the exemption the
    # first interval would start at 14.
    assert table.node_intervals[1][1] == [(0, 17)]
    assert table.node_intervals[0][1] == [(0, 17)]

    # SWEEP SPAN: node 4 is blocked by robot 1's presence [0, 2), its
    # frozen manipulation sweep exactly [2, 8) (row_of holds the swept row
    # there), then its departure through tick 9 — one seamless run.
    assert table.node_intervals[0][4] == [(10, 26)]

    # MANIP STARTS: the pick's swept set is reachable by the frozen robot
    # only from tick 17, so with a 3-tick trace the last safe start is 14.
    assert table.manip_start_intervals[0] == [[(0, 15)]]
    assert table.manip_start_intervals[1] == []
    assert table.member_nnz > 0


def test_carry_travel_near_ignored_support_stays_blocked():
    """Exemptions stay narrow: a PERMANENT
    fixture in the pick's ignore_members exempts trace contact (the manip
    rows, certify_edits' manip_op rule) but coexists with the carry, so
    the carry group's TRAVEL rows near it must stay blocked — certify
    checks candidate travel rows (manip_op = -1) against every member,
    and a laxer table would send provably-failing candidates to
    certification as false 'SIT bug' reports."""
    problem, sequences, roadmap = _pick_incumbent(support=True)
    plan = assemble_segments(problem, sequences)
    table = build_sit(problem, 0, sequences, plan)
    _assert_matches_reference(problem, 0, sequences, plan, table)

    support = problem.members[3]
    member_margin = problem.config.preflight.member_margin
    # Geometry of the plant: the held object rides within the fixture's
    # hit limit, the bare robot does not — only the CARRY group sees it.
    carry_row = reference_flat_pool(problem.agents[0].spheres, 1)[node_pool_index(roadmap, 1)]
    bare_row = reference_flat_pool(problem.agents[0].spheres, None)[node_pool_index(roadmap, 1)]
    assert _ref_set_hit(carry_row, support.spheres, member_margin)
    assert not _ref_set_hit(bare_row, support.spheres, member_margin)

    # Carry travel at node 1: blocked over the fixture's whole permanent
    # window despite the ignore_members listing. The DELIMITING exemption
    # (m0's removed_by = the held op) still applies — without the fixture
    # the row is free through tick 17 (test_pick_table_matches_reference),
    # and the empty-handed group still is.
    assert table.node_intervals[1][1] == []
    assert table.node_intervals[0][1] == [(0, 17)]

    # The pick's own manip rows DO exempt the fixture: its swept set
    # overlaps it, yet the start intervals match the fixture-free scenario.
    prim = problem.agents[0].stages[0].manips[0]
    assert _ref_set_hit(prim.swept, support.spheres, member_margin)
    assert table.manip_start_intervals[0] == [[(0, 15)]]


def test_static_invalidity_is_always_blocked():
    """Statically invalid nodes/edges (spec.validity,
    e.g. panda's case boxes) must be structurally invisible to the search —
    empty intervals, no goal holding — because nothing downstream re-checks
    static geometry (certify_edits sees only robots and members)."""
    problem, sequences = _travel_incumbent()
    plan = assemble_segments(problem, sequences)
    roadmap = problem.agents[0].roadmap
    fwd = find_edge(roadmap, 0, 1)
    problem.agents[0].validity.node[3, 0] = False
    problem.agents[0].validity.edge[fwd, 0] = False
    table = build_sit(problem, 0, sequences, plan)
    assert table.node_intervals[0][3] == []
    assert table.goal_holding[0][3] == table.horizon
    assert table.edge_start_intervals[0][fwd] == []
    # Valid neighbors keep their intervals: the fold is per node/edge.
    assert table.node_intervals[0][0] == [(0, table.horizon)]
    assert table.edge_start_intervals[0][find_edge(roadmap, 1, 2)] != []


def test_carry_group_folds_its_own_mode_validity():
    """Group validity bits come from the leg's OWN mode: a node invalid
    only in the carry mode (mode 1) blocks the carry group and leaves the
    empty-handed group untouched."""
    problem, sequences, _ = _pick_incumbent()
    plan = assemble_segments(problem, sequences)
    problem.agents[0].validity.node[0, 1] = False  # mode 1 = robot 0 carrying
    table = build_sit(problem, 0, sequences, plan)
    assert table.node_intervals[1][0] == []
    assert table.node_intervals[0][0] != []


def _pick_place_incumbent():
    """Pick at node 1 (op 0), place at node 3 (op 1), travel home to node 4:
    held_of [None, 0, None] — TWO empty-hand legs in DIFFERENT modes (0
    pre-pick, 2 post-place). Frozen robot 1 idles at node 5."""
    roadmap, _ = line_with_siding()
    config = toy_config()
    pose, obj = held_grasp()

    def still(anchor, op):
        return ManipPrimitive(
            agent=0, op=op, entry_node=anchor, exit_node=anchor,
            q_trace=roadmap.nodes[anchor].unsqueeze(0).repeat(3, 1),
            min_duration=0.2, held_spheres=obj, grasp_pose=pose, held_range=(1, 3))

    pick, place = still(1, 0), still(3, 1)
    specs = [
        agent_spec(roadmap, 0,
                   [Stage(goals=frozenset([1]), manip=pick),
                    Stage(goals=frozenset([3]), manip=place),
                    Stage(goals=frozenset([4]))], config, num_modes=3),
        agent_spec(roadmap, 5, [Stage(goals=frozenset([5]))], config, num_modes=3, agent=1),
    ]
    add_held_pool(specs[0], 0)
    combos = {(c0, c1): min(c0, 2) for c0 in range(4) for c1 in range(2)}
    modes = ModeMap(num_modes=3, mode_of_stages=combos, held={(0, 1): 0})
    problem = Problem(agents=specs, modes=modes, config=config)
    run_preflight(problem, toy_fk)

    def edge(a, b):
        return edge_seg(roadmap, a, b)

    r0 = [Hold(roadmap.nodes[0], 3, 0), edge(0, 1), ManipSeg(pick, pad=1),
          edge(1, 2), edge(2, 3), ManipSeg(place, pad=1), edge(3, 4),
          Hold(roadmap.nodes[4], 4, 4)]
    r1 = [Hold(roadmap.nodes[5], sequence_boundaries(problem, 0, r0)[-1], 5)]
    return problem, [r0, r1]


def test_leg_validity_folds_only_its_own_mode():
    """Per-leg validity: held_of [None, 0, None] has TWO
    empty-hand legs in different modes. A node invalid only post-place (mode 2)
    blanks only the HOME leg; the old AND-over-held-group fold blanked the
    pre-pick leg too, and on the start node crashed the search's root assert
    instead of replanning."""
    from cuarms.refine.sipp import sipp

    problem, sequences = _pick_place_incumbent()
    plan = assemble_segments(problem, sequences)
    problem.agents[0].validity.node[2, 2] = False  # invalid ONLY post-place
    problem.agents[0].validity.node[0, 2] = False  # ... including the start node
    table = build_sit(problem, 0, sequences, plan)
    assert table.held_of == [None, 0, None]
    for node in (0, 2):
        assert table.node_intervals[2][node] == []
        assert table.node_intervals[0][node] == [(0, table.horizon)]
        assert table.node_intervals[1][node] == [(0, table.horizon)]
    path, stats = sipp(problem, 0, sequences, plan, table)
    assert path is not None and stats.reason == "completed"


def test_travel_stage_prerequisites_bail_loudly():
    """The search consults earliest_start only at manipulation starts, so
    a TRAVEL stage carrying a frozen prerequisite must fail the build
    loudly, never silently drop the ordering the solver's
    blocked() honored."""
    import dataclasses

    problem, sequences, _ = _pick_incumbent()
    plan = assemble_segments(problem, sequences)
    spec = problem.agents[0]
    stages = list(spec.stages)
    stages[1] = dataclasses.replace(stages[1], requires=frozenset([0]))
    problem.agents[0] = dataclasses.replace(spec, stages=tuple(stages))
    with pytest.raises(NotImplementedError, match="travel stage"):
        build_sit(problem, 0, sequences, plan)


def test_margin_wiring(monkeypatch):
    """Margins pinned at the call sites: members at the preflight margin,
    the narrow phase at the table margin. The toy's 0.075 grid has no
    row-to-sweep distance between the two limits, so a lenient-margin
    mixup is geometrically invisible to the parity tests — this spy is the
    check. (The broad phase runs at the table margin too; a too-tight
    broad margin would break parity by dropping true narrow hits.)"""
    import cuarms.refine.geometry as geometry_module

    problem, sequences, _ = _pick_incumbent()
    plan = assemble_segments(problem, sequences)
    any_margins, pair_margins, gate_margins = [], [], []
    real_any, real_pairs, real_gate = (
        geometry_module.overlap_any,
        geometry_module.overlap_pairs,
        geometry_module.gate_pairs,
    )
    monkeypatch.setattr(
        geometry_module, "overlap_any",
        lambda a, b, m: any_margins.append(m) or real_any(a, b, m),
    )
    monkeypatch.setattr(
        geometry_module, "overlap_pairs",
        lambda a, b, ai, bi, m: pair_margins.append(m) or real_pairs(a, b, ai, bi, m),
    )
    monkeypatch.setattr(
        geometry_module, "gate_pairs",
        lambda ab, bb, ac, bc, m: gate_margins.append(m) or real_gate(ab, bb, ac, bc, m),
    )
    build_sit(problem, 0, sequences, plan)
    # Narrow chunks all at the table margin; one member pass per own block
    # (pool rows, then the swept block) at the preflight margin.
    assert pair_margins and set(pair_margins) == {problem.config.table.margin}
    assert gate_margins == [problem.config.table.margin]
    assert any_margins == [problem.config.preflight.member_margin] * 2


def test_narrow_chunking_is_invariant(monkeypatch):
    """Forcing the grid-cap chunk down to 7 pairs splits the narrow phase
    into many launches; every table field must be bit-identical."""
    import cuarms.refine.geometry as geometry_module

    problem, sequences, _ = _pick_incumbent()
    plan = assemble_segments(problem, sequences)
    whole = build_sit(problem, 0, sequences, plan)
    monkeypatch.setattr(geometry_module, "PAIR_CHUNK", 7)
    _assert_tables_equal(build_sit(problem, 0, sequences, plan), whole)


def test_warm_rebuild_is_pure_cache(monkeypatch):
    """With every pair table cached, a rebuild does NO device work at all —
    the collision kernels and the broad phase are unreachable."""
    import cuarms.refine.geometry as geometry_module

    problem, sequences, _ = _pick_incumbent()
    plan = assemble_segments(problem, sequences)
    cache = PairTableCache()
    first = build_sit(problem, 0, sequences, plan, cache=cache)

    def bomb(*_args, **_kwargs):
        raise AssertionError("warm build touched a collision kernel")

    monkeypatch.setattr(geometry_module, "overlap_any", bomb)
    monkeypatch.setattr(geometry_module, "overlap_per_tick", bomb)
    monkeypatch.setattr(geometry_module, "overlap_pairs", bomb)
    monkeypatch.setattr(geometry_module, "gate_pairs", bomb)
    _assert_tables_equal(build_sit(problem, 0, sequences, plan, cache=cache), first)


def test_cache_invalidation_tracks_the_new_trajectory():
    """Cache invalidation: after robot 1's incumbent
    changes, invalidate(1) is enough for the cached build to match a fresh
    one — pair tables against unchanged robots persist."""
    problem, seq_a = _travel_incumbent()
    _, seq_b = _travel_incumbent(dwell=(5, 3, 4))  # same 28 ticks, walk moved
    plan_a = assemble_segments(problem, seq_a)
    plan_b = assemble_segments(problem, seq_b)
    cache = PairTableCache()
    table_a = build_sit(problem, 0, seq_a, plan_a, cache=cache)
    cache.invalidate(1)
    table_b = build_sit(problem, 0, seq_b, plan_b, cache=cache)
    _assert_tables_equal(table_b, build_sit(problem, 0, seq_b, plan_b))
    # The moved walk really changed the table (the check is not vacuous).
    assert list(table_a.node_intervals[0]) != list(table_b.node_intervals[0])


def test_deadline_aborts_cleanly(monkeypatch):
    """An in-flight deadline yields None — pre-expired at entry, and hit
    MID-BUILD under a fake clock that expires between narrow chunks — and
    leaves no partial state: the same cache then builds a fresh-identical
    table (completed entries are pure and may persist)."""
    import cuarms.refine.geometry as geometry_module

    problem, sequences = _travel_incumbent()
    plan = assemble_segments(problem, sequences)
    cache = PairTableCache()
    expired = time.monotonic() - 1.0
    assert build_sit(problem, 0, sequences, plan, cache=cache, deadline=expired) is None

    class Clock:  # 0.6 s per monotonic() call: alive at entry, dead mid-build
        now = 1000.0

        @classmethod
        def monotonic(cls):
            cls.now += 0.6
            return cls.now

    with monkeypatch.context() as patch:
        patch.setattr(geometry_module, "time", Clock)
        assert build_sit(problem, 0, sequences, plan, cache=cache, deadline=1001.0) is None
    table = build_sit(problem, 0, sequences, plan, cache=cache)
    _assert_tables_equal(table, build_sit(problem, 0, sequences, plan))


def _to_cuda(problem) -> None:
    """Move every sphere pool build_sit consumes to the GPU — the state
    the real refiner runs in (preflight computes swept sets on the compute
    device; the refiner reuses the device-resident pools)."""
    for spec in problem.agents:
        source = spec.spheres
        source.node_spheres = source.node_spheres.cuda()
        source.edge_spheres = source.edge_spheres.cuda()
        source.node_tool = source.node_tool.cuda()
        source.edge_tool = source.edge_tool.cuda()
        source.held_node = {k: v.cuda() for k, v in source.held_node.items()}
        source.held_edge = {k: v.cuda() for k, v in source.held_edge.items()}
        for stage in spec.stages:
            for prim in stage.manips:
                prim.swept = prim.swept.cuda()
    for member in problem.members:
        member.spheres = member.spheres.cuda()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_build_matches_cpu():
    """The full GPU path — pair-key gate, pair-list narrow kernel, one
    device CSR sort — agrees with the CPU path on every field of the
    richest scenario."""
    problem, sequences, _ = _pick_incumbent()
    plan = assemble_segments(problem, sequences)
    cpu_table = build_sit(problem, 0, sequences, plan)
    _to_cuda(problem)
    _assert_tables_equal(build_sit(problem, 0, sequences, plan), cpu_table)


# --------------------------------------------------------------------------
# Build-time budget at RoboBallet scale (10 targets): < 100 ms cold, < 20 ms warm.


def _rb_scale_problem(device):
    """RoboBallet (10-target) scale synthetic: the replanned robot owns ~404k pool rows
    (100k directed edges x 4 samples + 4k nodes, 48 spheres per config in
    an 8 m box); 3 frozen robots share a 200-node ring roadmap in a 2 m
    corner of it and walk a 4000-tick incumbent (5 bursts of 15 edges each
    between long holds -> a few hundred unique rows per robot)."""
    from cuarms.candidates import Edge
    from cuarms.cost import CostModel
    from cuarms.problem import AgentSpec, SphereSource, Validity
    from cuarms.retime import TickPlan
    from cuarms.roadmap import Roadmap, edge_tick_samples_inclusive, mirrored_edges

    gen = torch.Generator().manual_seed(0)
    n, num_spheres, config = 4, 48, toy_config()
    offsets = (torch.rand((num_spheres, 3), generator=gen) - 0.5) * 0.4
    radii = torch.full((num_spheres, 1), 0.05)

    def ring_roadmap(nodes):
        forward = torch.arange(nodes.shape[0])
        rolled = (forward + 1) % nodes.shape[0]
        ticks = edge_tick_samples_inclusive(nodes[forward], nodes[rolled], n)
        return Roadmap(nodes, *mirrored_edges(forward, rolled, ticks))

    def spec_of(roadmap, source, start, agent):
        ones = torch.ones
        return AgentSpec(
            agent=agent, roadmap=roadmap, start_node=start,
            stages=(Stage(goals=frozenset([0])),),
            cost=CostModel(config.cost, ones(3)), spheres=source,
            validity=Validity(node=ones((roadmap.num_nodes, 1), dtype=torch.bool),
                              edge=ones((roadmap.num_edges, 1), dtype=torch.bool)),
        )

    def source_of(roadmap):
        def spheres(q):
            centers = q.unsqueeze(-2) + offsets
            return torch.cat(
                [centers, radii.expand(*q.shape[:-1], num_spheres, 1)], -1
            ).to(device)

        def tools(q):
            quat = torch.zeros(*q.shape[:-1], 4)
            quat[..., 0] = 1.0
            return torch.cat([q, quat], dim=-1).to(device)

        return SphereSource(spheres(roadmap.nodes), spheres(roadmap.edge_ticks),
                            tools(roadmap.nodes), tools(roadmap.edge_ticks))

    nodes = torch.rand((4000, 3), generator=gen) * 8.0
    pair_ids = torch.arange(50_000)
    pair_from = pair_ids % 4000
    pair_to = (pair_from + 1 + pair_ids // 4000) % 4000
    ticks = edge_tick_samples_inclusive(nodes[pair_from], nodes[pair_to], n)
    big = Roadmap(nodes, *mirrored_edges(pair_from, pair_to, ticks))
    ring = ring_roadmap(torch.rand((200, 3), generator=gen) * 2.0)
    ring_source = source_of(ring)

    def walk(start):
        seq, v = [], start
        for _ in range(5):
            seq.append(Hold(ring.nodes[v], 740, v))
            for _ in range(15):  # forward ring edge v -> v + 1 has id v
                seq.append(Edge(v, (v + 1) % 200))
                v = (v + 1) % 200
        return seq

    specs = [spec_of(big, source_of(big), 0, 0)] + [
        spec_of(ring, ring_source, s, 1 + i) for i, s in enumerate((0, 66, 133))
    ]
    problem = Problem(agents=specs, modes=trivial_modes(4, [1, 1, 1, 1]), config=config)
    sequences = [[Hold(big.nodes[0], 4000, 0)], walk(0), walk(66), walk(133)]
    return problem, sequences, TickPlan(paths=[torch.zeros((4000, 3))] * 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_rb_scale_build_under_budget():
    """The build-time budget as hard asserts, plus a spot parity check of
    the shipped CSR + row_of lookups against the per-tick kernel at scale."""
    from cuarms.overlap import overlap_per_tick, warm as warm_overlap

    device = torch.device("cuda")
    problem, sequences, plan = _rb_scale_problem(device)
    # Process warmup — Triton/kernel module loads and caching-allocator
    # growth are paid by solve() long before the refiner runs; the gate
    # measures table work. One tiny CUDA build + one large allocation.
    warm_overlap(device)
    small_problem, small_sequences = _travel_incumbent()
    _to_cuda(small_problem)
    build_sit(small_problem, 0, small_sequences,
              assemble_segments(small_problem, small_sequences))
    torch.empty(1 << 31, dtype=torch.uint8, device=device)
    torch.cuda.synchronize()

    cache = PairTableCache()
    t0 = time.perf_counter()
    table = build_sit(problem, 0, sequences, plan, cache=cache)
    torch.cuda.synchronize()
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    build_sit(problem, 0, sequences, plan, cache=cache)
    torch.cuda.synchronize()
    warm = time.perf_counter() - t0

    unique = sum(cache.frozen[j].rows.shape[0] for j in (1, 2, 3))
    print(f"\nrb-scale sit build: cold {cold * 1e3:.1f} ms, warm {warm * 1e3:.1f} ms,"
          f" pair_nnz {table.pair_nnz}, unique frozen rows {unique}")
    assert table.pair_nnz > 0, "vacuous scenario: no frozen row ever near the roadmap"
    assert cold < 0.100, f"cold build {cold * 1e3:.1f} ms over the 100 ms gate"
    assert warm < 0.020, f"warm build {warm * 1e3:.1f} ms over the 20 ms gate"

    # Spot parity at scale: the roadmap node nearest the frozen ring and
    # one of its out-edges, lazy lookups vs the per-tick kernel.
    geometry = build_plan_geometry(problem, sequences, plan)
    roadmap = problem.agents[0].roadmap
    field = geometry.others(0)  # [T, So, 4]
    pool = reference_flat_pool(problem.agents[0].spheres, None)
    center = problem.agents[1].roadmap.nodes.mean(dim=0)
    near = int((roadmap.nodes - center).norm(dim=1).argmin())

    def kernel_blocked(row):
        a = pool[row].unsqueeze(0).unsqueeze(0).expand(1, field.shape[0], -1, -1)
        return overlap_per_tick(a, field.unsqueeze(0), problem.config.table.margin)[0, 0].cpu()

    node_mask = kernel_blocked(node_pool_index(roadmap, near))
    assert bool(node_mask.any()), "spot node never blocked: the scenario drifted"
    assert table.node_intervals[0][near] == _ref_intervals(node_mask)
    edge = roadmap.out_edges[near][0]
    n = roadmap.ticks_per_edge
    samples = torch.stack([kernel_blocked(edge * n + i) for i in range(n)])
    assert table.edge_start_intervals[0][edge] == _ref_intervals(
        _ref_edge_start(samples, 1, n, table.horizon)[0]
    )
