# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Pair-carry contracts. Candidate level: only the leader
enumerates a multi-participant prim and only Manip-first; the follower's
forced follower candidate mirrors the sole-slot stretch layout and the
leader's successor-mode exit gate; selection never drops the rendezvous;
and the follower's sphere-plan row is inert and cache-isolated from the
leader's composed pair volume. Search level (group commit): the rendezvous
scan, PIBT's atomic force/backtrack, agent-order adjacency, constraint-tree
pair units, the all-at-pair-stage successor rule, and the group telemetry —
on the 3-agent toy (pair + independent robot), a two-arm carry next to an
independent arm in miniature."""
import dataclasses

import pytest
import torch

from cuarms.candidates import (
    Candidate,
    Edge,
    Manip,
    Wait,
    build_sphere_plan,
    enumerate_candidates,
    manip_span,
    nominal_tick_seconds,
    forced_follower_candidates,
    select_candidates,
    valid_adjacency,
)
from cuarms.config import CostConfig, SelectConfig
from cuarms.heuristic import SequenceHeuristic
from cuarms.lacam import LaCAM, reconstruct
from cuarms.pibt import run_round
from cuarms.preflight import run_preflight
from cuarms.problem import Problem, ManipPrimitive, ModeMap, Stage
from cuarms.solve import SolveStats, solve
from cuarms.spheres import pad_rows
from toy import (
    RADIUS,
    agent_spec,
    carry_prim,
    expand_node,
    line_with_siding,
    min_separation,
    pair_problem,
    toy_fk,
    toy_config,
    trivial_modes,
)

ENTRIES = (1, 4)  # (leader, follower) anchors on the shared toy roadmap


def _pair_prim(roadmap, entries=ENTRIES, op=0, min_duration=0.2):
    """Both arms still at their own anchors for 3 ticks; leader-attributed
    (the dwell keeps the still trace's stage cost positive)."""
    return ManipPrimitive(
        agent=0, op=op, entry_node=entries[0], exit_node=entries[0],
        q_trace=torch.cat(
            [roadmap.nodes[e].unsqueeze(0).repeat(3, 1) for e in entries], dim=1),
        min_duration=min_duration,
        participants=(0, 1), participant_dofs=(2, 2),
        participant_entries=entries, participant_exits=entries,
        swept=torch.tensor([[0.3, 0.0, 0.0, 0.1]]),
    )


def _pair_specs(roadmap, prim, config, entries=ENTRIES, num_modes=1):
    return [
        agent_spec(
            roadmap, entries[a],
            [Stage(goals=frozenset([entries[a]]), manip=prim),
             Stage(goals=frozenset([entries[a]]))],
            config, num_modes=num_modes, agent=a)
        for a in (0, 1)
    ]


def _enumerate(spec, node, config, successor_mode=0, manip_allowed=True):
    heuristic = SequenceHeuristic(spec)
    adjacency = valid_adjacency(spec, heuristic.edge_weights, mode=0)
    successor = (
        None if successor_mode is None
        else valid_adjacency(spec, heuristic.edge_weights, mode=successor_mode)
    )
    successor_valid = (
        None if successor_mode is None
        else spec.validity.node[:, successor_mode].tolist()
    )
    return enumerate_candidates(
        spec, heuristic, node, 0, manip_allowed, adjacency, successor,
        successor_valid, config.search, nominal_tick_seconds(spec, config),
        torch.Generator().manual_seed(0),
    )


def test_leader_pair_candidates_are_manip_first_and_wait_only_after():
    # The rendezvous holds on round-START configs: every leader candidate
    # carrying the pair prim starts with the Manip. Post-manip travel is
    # FORBIDDEN in the same round: the follower's table row is inert, so the
    # travel would be checked against nothing it parks near — the leader
    # waits at its exit (inside the pair volume) and the coupled spans stay
    # width-identical at flatten.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pair_prim(roadmap)
    leader, _ = _pair_specs(roadmap, prim, config)
    pair_cands = [c for c in _enumerate(leader, 1, config) if c.manip is prim]
    assert pair_cands
    for cand in pair_cands:
        assert isinstance(cand.slots[0], Manip)
        assert all(
            isinstance(s, Wait) and s.node == prim.exit_of(0)
            for s in cand.slots[1:]
        )
        assert cand.end_node == prim.exit_of(0)


# test_leader_never_ends_a_rendezvous_round_on_the_parked_follower was
# deleted: the fix it re-checked is the structural Wait-only-after gate,
# pinned by test_leader_pair_candidates_are_manip_first_and_wait_only_after;
# solved-plan separation on a 3-agent pair scene is pinned end to end by
# test_group_telemetry_reaches_solve_stats.


def test_no_travel_welds_before_a_pair_manip():
    # One edge from the entry the beam reaches it mid-round; a pair prim must
    # not ride that (it was admitted under a round-start rendezvous). The
    # Manip-first gate is PAIR-only: a single-op prim still welds as today.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pair_prim(roadmap)
    leader, _ = _pair_specs(roadmap, prim, config)
    assert not any(c.manip is prim for c in _enumerate(leader, 0, config))
    single = ManipPrimitive(
        agent=0, op=0, entry_node=1, exit_node=1,
        q_trace=roadmap.nodes[1].unsqueeze(0).repeat(3, 1),
        min_duration=0.2, swept=torch.tensor([[0.3, 0.0, 0.0, 0.1]]))
    spec = agent_spec(
        roadmap, 0,
        [Stage(goals=frozenset([1]), manip=single), Stage(goals=frozenset([1]))],
        config)
    welded = [
        c for c in _enumerate(spec, 0, config)
        if c.manip is single and isinstance(c.slots[0], Edge)
    ]
    assert welded


def test_follower_gets_exactly_one_forced_candidate():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pair_prim(roadmap)
    follower = _pair_specs(roadmap, prim, config)[1]
    cands = _enumerate(follower, 4, config)
    carrying = [c for c in cands if c.manip is prim]
    assert len(carrying) == 1
    [cand] = carrying
    assert cand is cands[-1]  # appended after selection, never ranked
    span = manip_span(
        prim, roadmap.ticks_per_edge, nominal_tick_seconds(follower, config))
    assert isinstance(cand.slots[0], Manip) and cand.slots[0].span == span
    assert all(isinstance(s, Wait) and s.node == 4 for s in cand.slots[1:])
    assert len(cand.slots) == config.search.horizon - span + 1
    assert cand.end_node == 4 and not cand.is_pure_wait


def test_shared_entry_node_id_stays_leader_only():
    # Node ids are per-roadmap ints: with both entries raw id 1 the follower's
    # beam finds the prim in manips_by_entry at its own node — the leader-only
    # gate suppresses beam emission; the forced follower remains.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pair_prim(roadmap, entries=(1, 1))
    follower = _pair_specs(roadmap, prim, config, entries=(1, 1))[1]
    carrying = [c for c in _enumerate(follower, 1, config) if c.manip is prim]
    assert len(carrying) == 1
    assert all(isinstance(s, (Manip, Wait)) for s in carrying[0].slots)


def test_follower_candidate_gates_entry_exit_and_manip_allowed():
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pair_prim(roadmap)
    leader, follower = _pair_specs(roadmap, prim, config, num_modes=2)
    ticks = roadmap.ticks_per_edge
    tick_seconds = nominal_tick_seconds(follower, config)
    horizon = config.search.horizon
    stage = follower.stages[0]
    # Off its own entry: nothing to force.
    assert forced_follower_candidates(
        follower, stage, 5, None, ticks, tick_seconds, horizon) == []
    # Exit invalid in the successor mode: mirrors the leader's exit gate.
    invalid_exit = follower.validity.node[:, 1].tolist()
    invalid_exit[4] = False
    assert forced_follower_candidates(
        follower, stage, 4, invalid_exit, ticks, tick_seconds, horizon) == []
    # Unmapped successor (None) emits — Wait-only-after-Manip handles it.
    assert len(forced_follower_candidates(
        follower, stage, 4, None, ticks, tick_seconds, horizon)) == 1
    # The leader never gets a follower candidate for its own primitive.
    assert forced_follower_candidates(
        leader, leader.stages[0], 1, None, ticks, tick_seconds, horizon) == []
    # Blocked stage (manip_allowed False): the append is suppressed.
    assert not any(
        c.manip is prim
        for c in _enumerate(follower, 4, config, manip_allowed=False)
    )


def test_selection_keeps_one_candidate_per_pair_prim():
    # k_top=1 would drop a pair candidate ranked below travel; the survival
    # guarantee re-appends the BEST-ranked candidate per distinct prim.
    # Single-op manips get no such guarantee (existing selection unchanged).
    roadmap, _ = line_with_siding()
    prim_a = _pair_prim(roadmap, op=0)
    prim_b = _pair_prim(roadmap, op=1)
    edge_cand = Candidate(slots=(Edge(0, 1), Wait(1)), end_node=1, end_h=0.0)
    pure = Candidate(slots=(Wait(0), Wait(0)), end_node=0, end_h=0.0)
    best_a = Candidate(slots=(Manip(prim_a, 1), Wait(1)), end_node=1, end_h=0.0)
    worse_a = Candidate(slots=(Manip(prim_a, 2),), end_node=1, end_h=0.0)
    only_b = Candidate(slots=(Manip(prim_b, 1), Wait(1)), end_node=1, end_h=0.0)
    ranked = [(0.0, edge_cand), (1.0, best_a), (2.0, worse_a), (3.0, only_b)]
    out = select_candidates(
        ranked, pure, SelectConfig(k_top=1), retain_pair_primitives=True
    )
    assert any(c is best_a for c in out) and any(c is only_b for c in out)
    assert not any(c is worse_a for c in out)  # one survivor per prim
    single = ManipPrimitive(
        agent=0, op=0, entry_node=1, exit_node=1,
        q_trace=roadmap.nodes[1].unsqueeze(0).repeat(3, 1))
    single_cand = Candidate(slots=(Manip(single, 1), Wait(1)), end_node=1, end_h=0.0)
    out = select_candidates(
        [(0.0, edge_cand), (1.0, single_cand)], pure, SelectConfig(k_top=1),
        retain_pair_primitives=True)
    assert not any(c is single_cand for c in out)


def test_follower_sphere_row_is_inert_and_cache_isolated():
    # The collision the bypass prevents: both sides' sole-slot (Manip(prim,
    # span),) share one slots_key. The follower must never read or write the
    # swept cache and the leader's key is agent-scoped — BOTH build orders
    # yield the composed pair volume for the leader, the inert PAD row for
    # the follower, and exactly one (leader) cache entry.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pair_prim(roadmap)
    leader, follower = _pair_specs(roadmap, prim, config)
    span = manip_span(
        prim, roadmap.ticks_per_edge, nominal_tick_seconds(follower, config))
    cands = {
        "leader": (leader, Candidate(slots=(Manip(prim, span),), end_node=1, end_h=0.0)),
        "follower": (follower, Candidate(slots=(Manip(prim, span),), end_node=4, end_h=0.0)),
    }
    inert = pad_rows(1, 1, prim.swept.device)
    for order in (("follower", "leader"), ("leader", "follower")):
        cache: dict = {}
        plans = {}
        for who in order:
            spec, cand = cands[who]
            plans[who] = build_sphere_plan(
                spec, [cand], None, None, config.search.horizon, config.table, cache)
        assert plans["follower"].candidate_sources == [("swept", 0)]
        assert torch.equal(plans["follower"].swept, inert)
        assert torch.equal(plans["leader"].swept[0], prim.swept)
        assert len(cache) == 1


def test_follower_candidate_with_an_edge_slot_asserts():
    # Loud bail: a follower candidate with an Edge has travel nothing welds.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = _pair_prim(roadmap)
    follower = _pair_specs(roadmap, prim, config)[1]
    bad = Candidate(slots=(Manip(prim, 1), Edge(0, 1)), end_node=1, end_h=0.0)
    with pytest.raises(AssertionError, match="cannot contain travel"):
        build_sphere_plan(
            follower, [bad], None, None, config.search.horizon, config.table, {})


# --- Search-level rows: group commit through LaCAM + PIBT ---


def _search(problem):
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, problem.config)
    goal = search.solve(tuple(spec.start_node for spec in problem.agents))
    return search, goal


def _expand(search, config, stages):
    """expand_node with the search's own pair-aware agent order."""
    return expand_node(search, config, stages,
                       agent_order=search._agent_order([0.0] * len(config), stages))


def _pair_round(rounds, prim):
    """(round index, chosen) of the committed pair round."""
    for index, chosen in enumerate(rounds):
        if chosen[0].manip is prim:
            return index, chosen
    raise AssertionError("the pair never committed")


def _round_start_configs(starts, rounds):
    configs = [tuple(starts)]
    for chosen in rounds[:-1]:
        configs.append(tuple(cand.end_node for cand in chosen))
    return configs


def _pair_bindings(node):
    """Return group bindings and the leader/follower candidate indices."""
    group = node.round_state.group
    pair_idxs = {idx for (agent, idx) in group.partners if agent == 0}
    part_idxs = {idx for (agent, idx) in group.followers if agent == 1}
    return group, pair_idxs, part_idxs


class _StageProbe(LaCAM):
    """Records every (config, stages) _advance_stages produces — the closed
    set's states all pass through it."""

    def __init__(self, problem, config):
        super().__init__(problem, config)
        self.visited = []

    def _advance_stages(self, config, stages, chosen):
        out = super()._advance_stages(config, stages, chosen)
        self.visited.append((config, out))
        return out


def test_group_bindings_none_for_single_op_domains():
    # The zero-cost fast path every existing domain takes.
    roadmap, _ = line_with_siding()
    config = toy_config()
    single = ManipPrimitive(
        agent=0, op=0, entry_node=1, exit_node=1,
        q_trace=roadmap.nodes[1].unsqueeze(0).repeat(3, 1), min_duration=0.2)
    spec = agent_spec(
        roadmap, 1,
        [Stage(goals=frozenset([1]), manip=single), Stage(goals=frozenset([0]))],
        config)
    problem = Problem(agents=[spec], modes=trivial_modes(1, [2]), config=config)
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)
    assert not search.has_pairs
    assert _expand(search, (1,), (0,)).round_state.group is None


def test_rendezvous_commits_the_first_round_both_sit_at_entries():
    # (a) The follower starts one edge off its entry: the leader enumerates
    # the pair while no forced follower exists (rendezvous_unmet counted), and
    # the carry group-commits EXACTLY the first round both start at entries.
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)))
    problem = pair_problem(config, roadmap, prim, starts=(1, 5), homes=(0, 5))
    search, goal = _search(problem)
    assert goal is not None
    rounds = reconstruct(goal)
    pair_at, chosen = _pair_round(rounds, prim)
    assert chosen[1].manip is prim  # both advance in ONE round
    configs = _round_start_configs((1, 5), rounds)
    first_meet = next(
        index for index, cfg in enumerate(configs) if cfg[:2] == (1, 4)
    )
    assert pair_at == first_meet
    assert search.group_telemetry["rendezvous_unmet"] >= 1
    assert search.group_telemetry["group_commits"] >= 1


class _AtomicityProbe:
    """Table wrapper asserting, at every verdict query, that the leader's
    pair candidate and the forced follower candidate are committed
    together or not at all (the group-commit atomicity invariant)."""

    def __init__(self, table, state, pair_idxs, part_idx):
        self._table = table
        self._state = state
        self._pair_idxs = pair_idxs
        self._part_idx = part_idx
        self.paired_seen = 0

    def _check(self):
        committed = self._state.committed
        leader_paired = committed[0] in self._pair_idxs
        assert leader_paired == (committed[1] == self._part_idx), (
            "half-committed pair observed")
        self.paired_seen += leader_paired

    def collides(self, i, j, ci, cj):
        self._check()
        return self._table.collides(i, j, ci, cj)

    def any_against(self, i, j, ci):
        self._check()
        return self._table.any_against(i, j, ci)


def test_group_commit_backtracks_atomically():
    # (b) Agent 2 sits ON the leader's carry corridor with no escape clear of
    # the pair swept: the leader's forced pair fails through inheritance and
    # the snapshot restore unwinds BOTH participants (never a half state);
    # the greedy round completes without the pair. The full solve then never
    # produces a half-advanced stage tuple and advances both in one round.
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 2), (4, 4)))
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 4), homes=(0, 5),
        third=(2, [Stage(goals=frozenset([6]))]))
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)
    node = _expand(search, (1, 4, 2), (0, 0, 0))
    state = node.round_state
    group, pair_idxs, part_idxs = _pair_bindings(node)
    [part_idx] = part_idxs
    assert all(group.partners[(0, idx)] == ((1, part_idx),) for idx in pair_idxs)
    probe = _AtomicityProbe(state.table, state, pair_idxs, part_idx)
    state.table = probe
    assert run_round(state, [0, 1, 2], [3.0, 2.0, 1.0])
    assert probe.paired_seen > 0  # the force fired and was unwound
    assert state.committed[0] not in pair_idxs
    assert state.committed[1] != part_idx

    probe_search = _StageProbe(problem, config)
    goal = probe_search.solve((1, 4, 2))
    assert goal is not None
    for _, stages in probe_search.visited:
        assert (stages[0] >= 1) == (stages[1] >= 1), "half-advanced pair tuple"


def test_pushed_follower_recovery():
    # (c) The follower stays PUSHABLE while waiting: agent 2's gate op
    # needs the follower's entry node, PIBT pushes the follower off, EDF
    # returns it once the pair unblocks, and the carry fires late.
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)), op=0)
    gate = ManipPrimitive(
        agent=2, op=1, entry_node=4, exit_node=4,
        q_trace=roadmap.nodes[4].unsqueeze(0).repeat(3, 1), min_duration=0.2)
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 4), homes=(0, 3),
        requires=frozenset([1]),
        third=(5, [Stage(goals=frozenset([4]), manip=gate),
                   Stage(goals=frozenset([5]))]))
    search, goal = _search(problem)
    assert goal is not None
    rounds = reconstruct(goal)
    pair_at, _ = _pair_round(rounds, prim)
    configs = _round_start_configs((1, 4, 5), rounds)
    assert any(cfg[1] != 4 for cfg in configs[:pair_at])  # pushed off its entry
    assert search.group_telemetry["rendezvous_unmet"] >= 1
    assert search.group_telemetry["group_commits"] >= 1


def _travel_ticks(roadmap, cand, start):
    """[T, 2] tick positions of a travel (Edge/Wait) candidate."""
    ticks, node = [], start
    for slot in cand.slots:
        if isinstance(slot, Edge):
            ticks.append(roadmap.edge_ticks[slot.edge])
            node = int(roadmap.edge_to[slot.edge])
        else:
            ticks.append(
                roadmap.nodes[node].unsqueeze(0).repeat(roadmap.ticks_per_edge, 1))
    return torch.cat(ticks)


def _clearance(points_xy, spheres):
    """Min signed clearance between robot spheres at points and a sphere set."""
    points = torch.cat([points_xy, torch.zeros(points_xy.shape[0], 1)], dim=1)
    return float(
        (torch.cdist(points, spheres[:, :3]) - spheres[:, 3] - RADIUS).min())


def test_independent_robot_vs_pair_table_rows():
    # (d) Third robots see the pair through the LEADER's swept row: the
    # (leader, follower) cell of the paired assignment is compatible, the
    # (leader, agent2) corridor cell blocks, and the inert follower row sees
    # nothing. The solved plan keeps agent 2 clear of prim.swept during the
    # carry round (oracle geometry, not the table).
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 2), (4, 3)))
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 4), homes=(0, 4),
        third=(3, [Stage(goals=frozenset([6]))]))
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)
    node = _expand(search, (1, 4, 3), (0, 0, 0))
    group, pair_idxs, part_idxs = _pair_bindings(node)
    [part_idx] = part_idxs
    table = node.round_state.table
    corridor = [
        idx for idx, cand in enumerate(node.round_state.candidates[2])
        if _clearance(_travel_ticks(roadmap, cand, 3), prim.swept) <= 0.0
    ]
    assert corridor  # agent 2 starts inside the carry corridor
    for pair_idx in pair_idxs:
        assert not table.collides(0, 1, pair_idx, part_idx)
        assert all(table.collides(0, 2, pair_idx, idx) for idx in corridor)
        assert not any(
            table.collides(1, 2, part_idx, idx)
            for idx in range(len(node.round_state.candidates[2]))
        )

    goal = search.solve((1, 4, 3))
    assert goal is not None
    rounds = reconstruct(goal)
    pair_at, chosen = _pair_round(rounds, prim)
    start2 = _round_start_configs((1, 4, 3), rounds)[pair_at][2]
    assert _clearance(_travel_ticks(roadmap, chosen[2], start2), prim.swept) > 0.0


def test_order_inversion_adjacency():
    # (e) Priorities that would sort the follower first: it adopts the
    # leader's FULL key + participant rank and lands right after it; once
    # past the pair op the current-op scoping lapses and its own key returns.
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)))
    problem = pair_problem(config, roadmap, prim, starts=(1, 4), homes=(0, 5))
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)
    assert search._agent_order([1.0, 5.0], (0, 0)) == (0, 1)
    assert search._agent_order([1.0, 5.0], (1, 1)) == (1, 0)


def test_adjacency_stress_equal_prefix_and_shared_leader():
    # (e') Two ways key ordering could break a pair. (i) An independent agent whose key
    # PREFIX ties the follower's cannot interleave: the follower carries the
    # leader's unique index, the independent agent its own + (0,).
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)))
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 4), homes=(0, 5),
        third=(6, [Stage(goals=frozenset([6]))]))
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)
    # Old own-index tiebreak would give [0, 2, 1]; adoption welds [0, 1, ...].
    assert search._agent_order([3.0, 2.0, 3.0], (0, 0, 0)) == (0, 1, 2)
    _, goal = _search(problem)
    assert goal is not None

    # (ii) Two pair ops sharing a leader: only the leader's CURRENT op's
    # follower adopts; the other pair's follower keeps its own key.
    prim_a = carry_prim(roadmap, ((1, 1, 1), (3, 3, 3)), op=0, participants=(0, 2))
    prim_b = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)), op=1, participants=(0, 1))
    specs = [
        agent_spec(roadmap, 1, [
            Stage(goals=frozenset([1]), manip=prim_a),
            Stage(goals=frozenset([1]), manip=prim_b),
            Stage(goals=frozenset([0])),
        ], config),
        agent_spec(roadmap, 4, [
            Stage(goals=frozenset([4]), manip=prim_b),
            Stage(goals=frozenset([5])),
        ], config, agent=1),
        agent_spec(roadmap, 3, [
            Stage(goals=frozenset([3]), manip=prim_a),
            Stage(goals=frozenset([6])),
        ], config, agent=2),
    ]
    shared = Problem(agents=specs, modes=trivial_modes(3, [3, 2, 2]), config=config)
    run_preflight(shared, toy_fk)
    search = LaCAM(shared, config)
    # At (0, 0, 0) the leader is at op A: only agent 2 adopts its key.
    assert search._agent_order([2.0, 9.0, 1.0], (0, 0, 0)) == (1, 0, 2)
    # Past op A the leader is at op B: now agent 1 adopts, agent 2 does not.
    assert search._agent_order([2.0, 1.0, 9.0], (1, 0, 1)) == (2, 0, 1)
    goal = LaCAM(shared, config).solve((1, 4, 3))
    assert goal is not None  # both carries fire; the unit-append assert holds


def test_partner_preemption_and_tree_forcing():
    # (f) Greedy: a higher-priority agent inherits the follower into a travel
    # commitment before the leader's turn — the pair candidate fails with
    # partner_preempted. The constraint tree then appends the (leader,
    # follower) UNIT (never a standalone follower) and run_round's
    # prefilled unit commits the pair.
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)))
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 4), homes=(0, 3),
        third=(5, [Stage(goals=frozenset([3]))]))
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)
    node = _expand(search, (1, 4, 5), (0, 0, 0))
    state = node.round_state
    group, pair_idxs, part_idxs = _pair_bindings(node)
    [part_idx] = part_idxs
    # Follower above leader in inheritance: agent 2's corridor commit
    # inherits the follower into a travel escape BEFORE the leader runs.
    order, priorities = [2, 0, 1], [1.0, 2.0, 3.0]
    assert run_round(state, order, priorities)
    assert search.group_telemetry["partner_preempted"] >= 1
    assert state.committed[0] not in pair_idxs  # preempted: no pair this round

    node.constraint_tree.clear()
    search._extend_constraints(node, ())
    tree = list(node.constraint_tree)
    # Prefix agents are implicit: node.agent_prefixes[len(where)].
    units = [
        where for where in tree
        if len(where) >= 2 and node.agent_prefixes[2] == (0, 1)
        and where[0] in pair_idxs
    ]
    assert units and all(where[1] == part_idx for where in units)
    assert search.group_telemetry["group_tree_forced"] == len(units)
    travel = next(where for where in tree if where[0] not in pair_idxs)
    search._extend_constraints(node, travel)
    for where in node.constraint_tree:
        who = node.agent_prefixes[len(where)]
        for position, (agent, cand) in enumerate(zip(who, where)):
            if (agent, cand) in group.followers:  # never standalone
                assert position > 0 and where[position - 1] in pair_idxs
    where = units[0]
    assert run_round(state, order, priorities, node.agent_prefixes[len(where)], where)
    assert state.committed[0] == where[0] and state.committed[1] == part_idx


def test_route_alternatives_select_by_cost():
    # (g) K=2 realizations of one op: the cheaper trace ranks first and the
    # group commit binds the follower to the SAME realization by identity.
    config = toy_config()
    roadmap, _ = line_with_siding()
    costly = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)), min_duration=1.0)
    cheap = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)), min_duration=0.2)
    problem = pair_problem(
        config, roadmap, (costly, cheap), starts=(1, 4), homes=(0, 5))
    _, goal = _search(problem)
    assert goal is not None
    _, chosen = _pair_round(reconstruct(goal), cheap)
    assert chosen[0].manip is cheap and chosen[1].manip is cheap


def test_sod_prices_both_arms_makespan_shares_the_clock():
    # (h) One forced carry round: the optimal cost pays w_mk for ONE shared
    # round plus w_sod for EACH arm's own trace distance — SOD is additive
    # over participants, makespan takes the shared clock.
    config = dataclasses.replace(
        toy_config(optimize=True), cost=CostConfig(weights=(1.0, 0.0, 1.0)))
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 2), (4, 3)))
    problem = pair_problem(config, roadmap, prim, starts=(1, 4), homes=(2, 3))
    result = solve(problem, toy_fk, verbose=False)
    assert result.stats.solved
    arm_distances = [
        problem.agents[a].cost.path_distance(prim.trace_of(a)) for a in (0, 1)
    ]
    assert min(arm_distances) > 0.0
    assert result.stats.upper_bound == pytest.approx(1.0 + sum(arm_distances))


def test_over_horizon_pair_rides_the_sole_slot_stretch():
    # (i) span > horizon: BOTH sides commit the lone Manip slot (realize's
    # sole-slot assert holds through flatten) and the round stretches once.
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1,) * 12, (4,) * 12))  # 12 ticks > the 8-tick budget
    problem = pair_problem(config, roadmap, prim, starts=(1, 4), homes=(0, 5))
    result = solve(problem, toy_fk, verbose=False)
    assert result.stats.solved
    assert result.stats.stretched_rounds >= 1
    _, chosen = _pair_round(result.rounds, prim)
    for cand in chosen[:2]:
        assert len(cand.slots) == 1
        assert cand.slots[0].span > config.search.horizon


def test_group_telemetry_reaches_solve_stats():
    # The miniature round-4 scene end to end: follower starts off its entry
    # (rendezvous_unmet), an independent robot crosses the carry corridor,
    # solve() ships a separated plan — and the five group-commit counters
    # SURVIVE the solve in SolveStats.group (summary + as_row), so "how many
    # rounds missed the rendezvous?" is answerable from the run's statistics.
    # No-pair solves keep the field empty and OUT of rows (golden identity).
    config = toy_config()
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 2), (4, 3)))
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 5), homes=(0, 4),
        third=(3, [Stage(goals=frozenset([6]))]))
    result = solve(problem, toy_fk, verbose=False)
    assert result.stats.solved
    assert min_separation(result.plan.paths) >= 2 * RADIUS - 1e-6
    group = result.stats.group
    assert group["group_commits"] >= 1 and group["rendezvous_unmet"] >= 1
    assert "group_commits=" in result.stats.summary()
    assert result.stats.as_row()["group"] == group
    empty = SolveStats()
    assert "group" not in empty.as_row()
    assert "group_commits" not in empty.summary()


def test_follower_exit_invalid_blocks_the_group():
    # (j) The follower's exit is invalid in the successor mode: no
    # follower candidate exists, every leader pair candidate is
    # uncommittable (partners None), follower_exit_invalid is counted, no
    # group ever commits, and no visited state parks any robot on a node
    # invalid in its mode.
    config = toy_config(time_limit=2.0)
    roadmap, _ = line_with_siding()
    prim = carry_prim(roadmap, ((1, 1, 1), (4, 4, 4)))
    modes = ModeMap(
        num_modes=2,
        mode_of_stages={
            (g, f): 1 if g >= 1 and f >= 1 else 0
            for g in range(3) for f in range(3)
        },
        held={},
    )
    problem = pair_problem(
        config, roadmap, prim, starts=(1, 4), homes=(0, 3), num_modes=2,
        modes=modes)
    problem.agents[1].validity.node[4, 1] = False  # exit invalid post-carry
    run_preflight(problem, toy_fk)
    search = _StageProbe(problem, config)
    node = _expand(search, (1, 4), (0, 0))
    group, pair_idxs, part_idxs = _pair_bindings(node)
    assert pair_idxs and not part_idxs
    assert all(group.partners[(0, idx)] is None for idx in pair_idxs)
    assert search.group_telemetry["follower_exit_invalid"] >= 1
    goal = search.solve((1, 4))
    assert goal is None  # the carry is the only route to the goal
    assert search.group_telemetry["group_commits"] == 0
    for cfg, stages in search.visited:
        mode = problem.modes.mode_of(stages)
        for agent, spec in enumerate(problem.agents):
            assert bool(spec.validity.node[cfg[agent], mode])
