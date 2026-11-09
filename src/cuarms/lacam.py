# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""LaCAM search over the robots' joint state: every robot's roadmap node and task stage.

Each search node is one joint state, and its successors come from rounds: every robot
proposes ranked candidates (move along an edge, wait, or manipulate), and PIBT picks a
collision-free combination. LaCAM's constraint tree revisits a node to try other
combinations, which makes the search complete on the sampled roadmaps. By default it returns
the first state in which every robot has finished its stages.

With `SearchConfig.optimize`, the search continues as depth-first branch and bound on the
weighted cost (makespan in rounds plus admissible cost-to-go, sum of costs, distance) and
reports whether the incumbent is optimal among the successors it generated. Exact pricing in
seconds happens only in refinement.
"""
from __future__ import annotations

import heapq
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import torch

from cuarms.candidates import (
    Adjacency,
    Candidate,
    Edge,
    ExchangeMark,
    Manip,
    SpherePlan,
    Wait,
    build_sphere_plan,
    enumerate_candidates,
    exchange_marks,
    gather_plan_spheres,
    nominal_tick_seconds,
    plan_assembly,
    valid_adjacency,
)
from cuarms.config import Config
from cuarms.heuristic import (
    BlendedHeuristic,
    SequenceHeuristic,
    distance_heuristic,
    slot_heuristic,
)
from cuarms.overlap import warm as warm_overlap
from cuarms.pibt import (
    GroupBindings,
    RoundState,
    _run_prepared_round,
    run_round,
)
from cuarms.problem import Problem, ManipPrimitive
from cuarms.profiling import add_wall, phase, phase_detail_enabled
from cuarms.table import (
    _PrebuiltSlotStore,
    PrebuiltTables,
    apply_exchange_exemption,
    build_table,
)

@dataclass(frozen=True)
class RoundPlanKey:
    """Inputs that determine an agent's candidate and sphere plans.
    Cache-soundness rule: everything enumerate_candidates and
    build_sphere_plan read must be a pure function of these fields."""

    agent: int
    node: int
    stage: int
    mode: int
    successor_mode: Optional[int]
    manip_allowed: bool


@dataclass(frozen=True, slots=True)
class _CandidateTransition:
    """Search-local objective facts for one candidate transition."""

    end_stage: int
    done_at_end: bool
    active_slot_mask: int
    loss_slots: float
    distance: float


@dataclass(frozen=True, slots=True)
class _AgentRoundPlan:
    """Aligned products prepared for one agent-round cache key."""

    candidates: list[Candidate]
    spheres: SpherePlan
    held: Optional[int]
    end_stages: tuple[int, ...]
    transitions: Optional[tuple[_CandidateTransition, ...]]


# Nodes use identity as outgoing-edge keys. In optimize mode
# g/f/parent/chosen_from_parent MUTATE under _rewrite when a revisit finds a
# cheaper route; h is a pure function of (config, stages).
@dataclass(eq=False, slots=True)
class HLNode:
    config: tuple[int, ...]
    stages: tuple[int, ...]
    parent: Optional["HLNode"]
    chosen_from_parent: Optional[list[Candidate]]
    priorities: list[float]
    agent_order: tuple[int, ...]

    # Constraint enumeration state.
    constraint_tree: deque[tuple[int, ...]] = field(default_factory=lambda: deque([()]))
    agent_prefixes: tuple[tuple[int, ...], ...] = field(init=False, repr=False)
    constraint_masks: list[Optional[tuple[tuple[int, ...], ...]]] = field(
        init=False, repr=False
    )
    round_state: Optional[RoundState] = None
    transition_rows: Optional[list[tuple[_CandidateTransition, ...]]] = None

    # Optimize-mode path state.
    g: float = 0.0
    h: float = 0.0
    f: float = 0.0
    outgoing_edges: Optional[dict["HLNode", tuple[float, list[Candidate]]]] = None

    # Per-node memoized values.
    at_goal: Optional[bool] = None
    rank_priorities: Optional[list[float]] = None

    def __post_init__(self) -> None:
        self.agent_order = tuple(self.agent_order)
        self.agent_prefixes = tuple(
            self.agent_order[:depth] for depth in range(len(self.agent_order) + 1)
        )
        self.constraint_masks = [None] * len(self.agent_order)


class SearchStats:
    """Mirrored by field name into SolveStats (solve.py asserts the names)."""

    def __init__(self) -> None:
        self.hl_expansions = 0
        self.rounds_attempted = 0
        self.table_builds = 0
        self.table_pair_pieces = 0
        # Prebuilt slot-gate totals over cache misses.
        self.table_gate_domain = 0
        self.table_gate_survivors = 0
        self.table_gate_hits = 0
        self.table_dense_fallbacks = 0
        self.revisits = 0
        self.solutions_found = 0
        self.lower_bound = 0.0
        self.upper_bound = 0.0
        self.gap = 0.0
        self.bound_ratio = 0.0
        self.suboptimality_bound = 0.0
        self.last_improvement_seconds = 0.0
        self.first_solution_seconds = 0.0
        self.first_solution_f = 0.0

    def as_dict(self) -> dict:
        return dict(vars(self))


def active_slots(cand: Candidate) -> int:
    """Slots up to the candidate's last motion — the agent's ARRIVAL index
    (sum-of-costs accounting; trailing waits retime to 0)."""
    return max(
        (i + 1 for i, slot in enumerate(cand.slots) if not isinstance(slot, Wait)),
        default=0,
    )


class LossSocTerm:
    """Sum-of-costs term: each unfinished slot costs one."""

    def __init__(self, slot_h: SequenceHeuristic) -> None:
        self.heuristic = slot_h

    def candidate_cost(self, cand: Candidate, done_at_end: bool) -> float:
        """The agent's own cost of one committed candidate."""
        if not done_at_end:
            return float(len(cand.slots))
        return float(active_slots(cand))


class OpenSet:
    """LIFO or f-priority OPEN frontier."""

    __slots__ = ("heap", "items", "count", "push", "discard_top")

    def __init__(self, heap: bool) -> None:
        self.heap = heap
        self.items: list = []
        self.count = 0
        if heap:
            self.push = self._heap_push
            self.discard_top = self._heap_discard
        else:
            self.push = self.items.append
            self.discard_top = self.items.pop

    def _heap_push(self, node: "HLNode") -> None:
        heapq.heappush(self.items, (node.f, -node.g, self.count, node))
        self.count += 1

    def _heap_discard(self) -> None:
        heapq.heappop(self.items)

    def peek(self) -> "HLNode":
        return self.items[0][3] if self.heap else self.items[-1]

    def __len__(self) -> int:
        return len(self.items)


class LaCAM:
    def __init__(
        self,
        problem: Problem,
        config: Config,
        verbose: bool = True,
        prebuilt_slots: Optional[_PrebuiltSlotStore] = None,
    ) -> None:
        self.problem = problem
        self.config = config
        self.verbose = verbose
        self.generator = torch.Generator().manual_seed(config.search.seed)
        self.stats = SearchStats()
        self._tick_seconds = [nominal_tick_seconds(spec, config) for spec in problem.agents]
        self._stages_of = [spec.stages for spec in problem.agents]

        # Multi-participant (pair) ops: span agreement + the no-pairs fast
        # path. Group telemetry is a plain dict, not a SearchStats field.
        pair_prims = [
            prim for prim in problem.primitives() if len(prim.participants) > 1
        ]
        self.has_pairs = bool(pair_prims)
        for prim in pair_prims:
            seconds = {self._tick_seconds[p] for p in prim.participants}
            assert len(seconds) == 1, (
                f"op {prim.op}: participants {prim.participants} disagree on"
                f" tick_seconds {seconds} — pair spans must agree"
            )
        self.group_telemetry = dict.fromkeys(
            ("rendezvous_unmet", "follower_exit_invalid", "partner_preempted",
             "group_commits", "group_tree_forced"),
            0,
        )

        # Reused across high-level nodes.
        self._adjacency_cache: dict[tuple[int, int], Adjacency] = {}
        self._round_plan_cache: dict[RoundPlanKey, _AgentRoundPlan] = {}
        self._agent_round_cache: dict[
            tuple, tuple[_AgentRoundPlan, Optional[list[Optional[ExchangeMark]]]]
        ] = {}
        self._successor_validity_cache: dict[tuple[int, int], list[bool]] = {}
        self._yield_goal_cost: dict[tuple[int, int], list[float]] = {}
        self._blocked_cache: dict[tuple[int, ...], list[bool]] = {}
        self._swept_sphere_cache: dict[tuple, torch.Tensor] = {}
        self.termination: str = ""

        # Optimize-mode objective and heuristic state.
        self._optimize = config.search.optimize
        self._weight = float(config.search.optimize_weight)
        self._certified_termination = "optimal" if self._weight == 1.0 else "bounded"
        if self._optimize:
            if self._weight < 1.0:
                raise ValueError("optimize_weight must be >= 1.0")
            if self._weight > 1.0 and config.search.optimize_strategy != "dfs":
                raise ValueError(
                    "optimize_weight > 1 requires optimize_strategy 'dfs' —"
                    " the ID driver's first-in-bound-goal certificate is an"
                    " exactness proof and does not scale with w"
                )
        self._w_mk, self._w_soc, self._w_sod = (float(w) for w in config.cost.weights)
        self._dist_h: Optional[list[SequenceHeuristic]] = None
        self._edge_dist: list[list[float]] = []
        self._manip_dist: dict[tuple[int, int], float] = {}
        # One search currency: slot tables (blended with distance when
        # w_sod > 0) guide completion tests, priorities, beam ranking, and —
        # in optimize mode — the admissible bound.
        with phase("search-init/heuristic"):
            self._slot_h = [slot_heuristic(spec) for spec in problem.agents]
            self._rank_h: list = self._slot_h
            if self._w_sod > 0.0:
                self._dist_h = [
                    distance_heuristic(spec) for spec in problem.agents
                ]
                self._edge_dist = [h.edge_weights.tolist() for h in self._dist_h]
                self._manip_dist = {
                    (agent, primitive): cost
                    for agent, heuristic in enumerate(self._dist_h)
                    for primitive, cost in heuristic.primitive_costs.items()
                }
                travel = self._slot_travel_cost()
                self._rank_h = [
                    BlendedHeuristic(((travel, slot), (self._w_sod, dist)))
                    for slot, dist in zip(self._slot_h, self._dist_h)
                ]
        if self._optimize:
            if self._w_soc > 0.0 and config.search.soc_term != "loss":
                raise ValueError(f"unsupported sum-of-costs term: {config.search.soc_term}")
            self._soc_terms = (
                [LossSocTerm(self._slot_h[agent]) for agent in range(problem.num_agents)]
                if self._w_soc > 0.0
                else None
            )

        # Per-solve frontier, bounds, and result state.
        self._incumbent: Optional[HLNode] = None
        self._upper = math.inf
        self._f_root = math.inf
        self._open: Optional[OpenSet] = None
        self._id_bound: Optional[float] = None
        self._min_next_bound = math.inf
        self._solve_started = time.monotonic()
        if prebuilt_slots is not None and not config.search.prebuilt_table:
            raise ValueError("shared prebuilt slots require prebuilt_table search")
        with phase("search-init/prebuilt"):
            self._prebuilt_tables = (
                PrebuiltTables(problem.agents, config.table, prebuilt_slots)
                if config.search.prebuilt_table
                else None
            )
        self._plan_assembly_cache: dict[int, object] = {}
        self.incumbent_rounds: Optional[list[list[Candidate]]] = None
        with phase("search-init/warm"):
            warm_overlap(
                problem.agents[0].spheres.device, config.search.prebuilt_table
            )

    def agent_done(self, agent: int, stage: int, node: int) -> bool:
        return self._slot_h[agent].h(stage, node) == 0.0

    def node_at_goal(self, node: HLNode) -> bool:
        if node.at_goal is None:
            node.at_goal = all(
                self.agent_done(agent, node.stages[agent], node.config[agent])
                for agent in range(self.problem.num_agents)
            )
        return node.at_goal

    def _root_priorities(self, config: tuple[int, ...], stages: tuple[int, ...]) -> list[float]:
        n = self.problem.num_agents
        out = []
        for agent in range(n):
            h = self._slot_h[agent].h(stages[agent], config[agent])
            out.append((h if math.isfinite(h) else 1e9) / max(1, n))
        return out

    def _child_priorities(self, parent: HLNode, config: tuple[int, ...], stages: tuple[int, ...]) -> list[float]:
        out = []
        for agent, prio in enumerate(parent.priorities):
            if self.agent_done(agent, stages[agent], config[agent]):
                out.append(prio - math.floor(prio))
            else:
                out.append(prio + 1.0)
        return out

    @staticmethod
    def _prepared_child_priorities(
        parent: HLNode, transitions: list[_CandidateTransition]
    ) -> list[float]:
        assert len(transitions) == len(parent.priorities)
        return [
            prio - math.floor(prio) if transition.done_at_end else prio + 1.0
            for prio, transition in zip(parent.priorities, transitions)
        ]

    def _blocked_flags(self, stages: tuple[int, ...]) -> list[bool]:
        flags = self._blocked_cache.get(stages)
        if flags is None:
            flags = self._blocked_cache[stages] = [
                self.problem.blocked(agent, stages)
                for agent in range(self.problem.num_agents)
            ]
        return flags

    def _agent_order(
        self, priorities: list[float], stages: tuple[int, ...]
    ) -> tuple[int, ...]:
        """Order unblocked agents by deadline, then priority. A pair op's
        follower adopts its leader's FULL key + participant rank whenever both
        sit at that op, so leader and followers come out adjacent; every
        non-adopting key ends with its own unique agent index + (0,), so
        nothing interleaves."""
        problem = self.problem
        blocked = self._blocked_flags(stages)

        def key(agent: int):
            stages_of = problem.agents[agent].stages
            if stages[agent] < len(stages_of):
                deadline = stages_of[stages[agent]].deadline
            else:
                deadline = math.inf
            return (
                1 if blocked[agent] else 0,
                0 if math.isfinite(deadline) else 1,
                deadline,
                -priorities[agent],
                agent,
            )

        if not self.has_pairs:
            return tuple(sorted(range(problem.num_agents), key=key))

        def current_stage(agent: int):
            stages_of = self._stages_of[agent]
            return stages_of[stages[agent]] if stages[agent] < len(stages_of) else None

        def pair_key(agent: int):
            stage = current_stage(agent)
            prim = stage.manips[0] if stage is not None and stage.manips else None
            if prim is not None and len(prim.participants) > 1 and agent != prim.agent:
                leader_stage = current_stage(prim.agent)
                if leader_stage is not None and leader_stage.op == stage.op:
                    return key(prim.agent) + (prim.participants.index(agent),)
            return key(agent) + (0,)

        return tuple(sorted(range(problem.num_agents), key=pair_key))

    @staticmethod
    def _rank_priorities(node: HLNode) -> list[float]:
        """PIBT priorities derived from agent order."""
        if node.rank_priorities is None:
            n = len(node.agent_order)
            priorities = [0.0] * n
            for rank, agent in enumerate(node.agent_order):
                priorities[agent] = float(n - rank)
            node.rank_priorities = priorities
        return node.rank_priorities

    def _rank_heuristic(self, agent: int) -> SequenceHeuristic:
        """Heuristic used to rank this agent's candidate beam."""
        return self._rank_h[agent]

    def _slot_travel_cost(self) -> float:
        """Blended rank cost of one travel slot: the critical agent's
        per-slot marginal in the slot-granular objective."""
        return self._w_mk + self._w_soc

    def _beam_pricing(self, agent: int) -> tuple[float, Optional[object]]:
        """Return slot and manipulation costs for candidate ranking."""
        if self._dist_h is None:
            return 1.0, None
        travel = self._slot_travel_cost()

        def manip_rank_cost(prim, span: int) -> float:
            return travel * span + self._w_sod * self._manip_distance(agent, prim)

        return travel, manip_rank_cost

    def _manip_distance(self, agent: int, prim) -> float:
        """Return the primitive trace distance under this agent's metric."""
        key = (agent, id(prim))
        value = self._manip_dist.get(key)
        if value is None:
            value = self._manip_dist[key] = self.problem.agents[
                agent
            ].cost.path_distance(prim.trace_of(agent))
        return value

    def _candidate_distance(self, agent: int, cand: Candidate) -> float:
        """Return one candidate's distance contribution."""
        edge_dist = self._edge_dist[agent]
        total = 0.0
        for slot in cand.slots:
            if isinstance(slot, Edge):
                total += edge_dist[slot.edge]
            elif isinstance(slot, Manip):
                total += self._manip_distance(agent, slot.prim)
        return total

    def _candidate_transition(
        self,
        agent: int,
        stage: int,
        cand: Candidate,
        end_stage: Optional[int] = None,
    ) -> _CandidateTransition:
        if end_stage is None:
            end_stage = self._advance_agent_stage(
                agent, cand.end_node, stage, cand.manip
            )
        done_at_end = self.agent_done(agent, end_stage, cand.end_node)
        active_slot_mask = 0
        for index, slot in enumerate(cand.slots):
            if not isinstance(slot, Wait):
                active_slot_mask |= 1 << index
        return _CandidateTransition(
            end_stage=end_stage,
            done_at_end=done_at_end,
            active_slot_mask=active_slot_mask,
            loss_slots=(
                self._soc_terms[agent].candidate_cost(cand, done_at_end)
                if self._soc_terms is not None
                else 0.0
            ),
            distance=(
                self._candidate_distance(agent, cand)
                if self._dist_h is not None
                else 0.0
            ),
        )

    def _mode_adjacency(self, agent: int, mode: int) -> Adjacency:
        adjacency = self._adjacency_cache.get((agent, mode))
        if adjacency is None:
            with phase("search/adjacency"):
                adjacency = self._adjacency_cache[(agent, mode)] = valid_adjacency(
                    self.problem.agents[agent], self._rank_heuristic(agent).edge_weights, mode
                )
        return adjacency

    def _yield_cost(self, agent: int, mode: int) -> list[float]:
        """Return mode-valid cost-to-yield, cached per agent and mode."""
        row = self._yield_goal_cost.get((agent, mode))
        if row is None:
            spec = self.problem.agents[agent]
            assert spec.yield_node is not None
            _, valid = spec.usable([mode])
            weights = self._rank_heuristic(agent).edge_weights.masked_fill(
                ~valid, math.inf
            )
            row = spec.roadmap.dijkstra([spec.yield_node], weights).tolist()
            self._yield_goal_cost[(agent, mode)] = row
        return row

    def _successor_node_validity(self, agent: int, mode: int) -> list[bool]:
        validity = self._successor_validity_cache.get((agent, mode))
        if validity is None:
            validity = self._successor_validity_cache[(agent, mode)] = (
                self.problem.agents[agent].validity.node[:, mode].tolist()
            )
        return validity

    def _agent_round(
        self, agent: int, node: HLNode
    ) -> tuple[_AgentRoundPlan, "Optional[list[Optional[ExchangeMark]]]"]:
        """Return one agent's round plan (aligned candidates, transition
        facts, sphere plan) plus its exchange marks. Marks are ROUND STATE
        (stage-dependent): they live only in this state-keyed cache, never
        in any geometry or round-plan cache key."""
        state_key = (agent, node.config[agent], node.stages)
        agent_round = self._agent_round_cache.get(state_key)
        if agent_round is not None:
            return agent_round
        problem = self.problem
        spec = problem.agents[agent]
        mode = problem.modes.mode_of(node.stages)
        # Finished agents still enumerate moves so PIBT can push them.
        stage_idx = node.stages[agent]
        blocked = self._blocked_flags(node.stages)[agent]
        manip_allowed = stage_idx < len(spec.stages) and not blocked
        held = problem.modes.held_op(agent, mode)
        # Travel after a manipulation uses the advanced-stage mode.
        successor_mode = self._successor_mode(agent, stage_idx, node.stages)
        successor_held = None if successor_mode is None else problem.modes.held_op(agent, successor_mode)
        round_plan_key = RoundPlanKey(
            agent, node.config[agent], stage_idx, mode, successor_mode, manip_allowed
        )
        round_plan = self._round_plan_cache.get(round_plan_key)
        if round_plan is None:
            successor_node_valid = (
                None
                if successor_mode is None
                else self._successor_node_validity(agent, successor_mode)
            )
            slot_cost, manip_rank_cost = self._beam_pricing(agent)
            adjacency = self._mode_adjacency(agent, mode)
            with phase("candidates"):
                cands = enumerate_candidates(
                    spec,
                    self._rank_heuristic(agent),
                    node.config[agent],
                    stage_idx,
                    manip_allowed,
                    adjacency,
                    None if successor_mode is None else self._mode_adjacency(agent, successor_mode),
                    successor_node_valid,
                    self.config.search,
                    self._tick_seconds[agent],
                    self.generator,
                    travel_goal_cost=(
                        self._yield_cost(agent, mode)
                        if blocked and spec.yield_node is not None
                        else None
                    ),
                    slot_cost=slot_cost,
                    manip_rank_cost=manip_rank_cost,
                )
                end_stages = tuple(
                    self._advance_agent_stage(
                        agent, cand.end_node, stage_idx, cand.manip
                    )
                    for cand in cands
                )
                transitions = (
                    tuple(
                        self._candidate_transition(
                            agent, stage_idx, cand, end_stage
                        )
                        for cand, end_stage in zip(cands, end_stages)
                    )
                    if self._optimize
                    else None
                )
            with phase("gather"):
                plan = build_sphere_plan(
                    spec,
                    cands,
                    held,
                    successor_held,
                    self.config.search.horizon,
                    self.config.table,
                    self._swept_sphere_cache,
                )
            round_plan = self._round_plan_cache[round_plan_key] = _AgentRoundPlan(
                candidates=cands,
                spheres=plan,
                held=held,
                end_stages=end_stages,
                transitions=transitions,
            )
        marks = exchange_marks(spec, stage_idx, round_plan.candidates)
        agent_round = self._agent_round_cache[state_key] = (round_plan, marks)
        return agent_round

    def _successor_mode(self, agent: int, stage_idx: int, stages: tuple[int, ...]) -> Optional[int]:
        """Mode for travel after this agent's manipulation. A pair op advances
        EVERY participant; a partner pointed elsewhere forces UNMAPPED
        (Wait-only-after-Manip) — advancing its unrelated stage would weld
        wrong-mode geometry into the table. RoundPlanKey carries the result,
        keeping the round-plan cache sound."""
        spec_stages = self._stages_of[agent]
        stage = spec_stages[stage_idx] if stage_idx < len(spec_stages) else None
        prim = stage.manips[0] if stage is not None and stage.manips else None
        if prim is None or len(prim.participants) == 1:
            advanced = stages[:agent] + (stage_idx + 1,) + stages[agent + 1 :]
            return self.problem.modes.mode_of_or_none(advanced)
        advanced_list = list(stages)
        for participant in prim.participants:
            participant_stages = self._stages_of[participant]
            at = stages[participant]
            if at >= len(participant_stages) or participant_stages[at].op != stage.op:
                return None
            advanced_list[participant] = at + 1
        return self.problem.modes.mode_of_or_none(tuple(advanced_list))

    def _plan_assembly(self, agent: int, cands: list[Candidate], plan: SpherePlan):
        info = self._plan_assembly_cache.get(id(plan))
        if info is None:
            info = self._plan_assembly_cache[id(plan)] = plan_assembly(
                self.problem.agents[agent].roadmap, cands, plan
            )
        return info

    def ensure_expanded(self, node: HLNode) -> None:
        if node.round_state is not None:
            return
        problem = self.problem
        candidates = []
        plans = []
        helds = []
        end_stage_rows = []
        transition_rows = []
        marks = []
        for agent in range(problem.num_agents):
            agent_round, agent_marks = self._agent_round(agent, node)
            candidates.append(agent_round.candidates)
            plans.append(agent_round.spheres)
            helds.append(agent_round.held)
            end_stage_rows.append(agent_round.end_stages)
            marks.append(agent_marks)
            if self._optimize:
                assert agent_round.transitions is not None
                assert len(agent_round.transitions) == len(agent_round.candidates)
                transition_rows.append(agent_round.transitions)
        if self._prebuilt_tables is not None:
            with phase("table"):
                assemblies = [
                    self._plan_assembly(agent, candidates[agent], plans[agent])
                    for agent in range(problem.num_agents)
                ]
                table = self._prebuilt_tables.assemble(assemblies, helds)
        else:
            spheres = []
            for agent, spec in enumerate(problem.agents):
                with phase("gather"):
                    spheres.append(
                        gather_plan_spheres(spec, plans[agent], helds[agent])
                    )
            with phase("table"):
                table = build_table(spheres, self.config.table)
        apply_exchange_exemption(table, marks)
        self.stats.table_builds += 1
        self.stats.table_pair_pieces += table.pair_pieces
        node.round_state = RoundState(
            candidates=candidates,
            table=table,
            group=self._group_bindings(node, candidates),
            end_stages=end_stage_rows,
        )
        node.transition_rows = transition_rows if self._optimize else None
        self.stats.hl_expansions += 1

    def _advance_agent_stage(
        self,
        agent: int,
        node: int,
        stage: int,
        manip: Optional[ManipPrimitive],
    ) -> int:
        spec_stages = self._stages_of[agent]
        if manip is not None:
            assert manip in spec_stages[stage].manips, (
                "executed a manip out of stage order"
            )
            stage += 1
        while (
            stage < len(spec_stages) - 1
            and not spec_stages[stage].manips
            and node in spec_stages[stage].goals
        ):
            stage += 1
        return stage

    def _group_bindings(self, node: HLNode, candidates: list[list[Candidate]]) -> Optional[GroupBindings]:
        """Bind each coupled leader candidate to its forced followers."""
        if not self.has_pairs:
            return None
        follower_idx: dict[tuple[int, int], int] = {}
        leaders: list[tuple[int, int, ManipPrimitive]] = []
        for agent, cands in enumerate(candidates):
            for idx, cand in enumerate(cands):
                prim = cand.manip
                if prim is None or len(prim.participants) == 1:
                    continue
                if agent == prim.agent:
                    leaders.append((agent, idx, prim))
                else:
                    follower_idx[(id(prim), agent)] = idx
        if not leaders and not follower_idx:
            return None
        partners: dict[tuple[int, int], Optional[tuple[tuple[int, int], ...]]] = {}
        unmet: dict[int, ManipPrimitive] = {}
        for agent, idx, prim in leaders:
            bound: Optional[list[tuple[int, int]]] = []
            for follower in prim.participants[1:]:
                candidate_idx = follower_idx.get((id(prim), follower))
                if candidate_idx is None:
                    bound = None
                    unmet[id(prim)] = prim
                    break
                bound.append((follower, candidate_idx))
            partners[(agent, idx)] = None if bound is None else tuple(bound)
        for prim in unmet.values():
            for follower in prim.participants[1:]:
                if (id(prim), follower) in follower_idx:
                    continue
                stages_of = self._stages_of[follower]
                at = node.stages[follower]
                at_pair_stage = at < len(stages_of) and any(
                    p is prim for p in stages_of[at].manips
                )
                if at_pair_stage and node.config[follower] == prim.entry_of(follower):
                    self.group_telemetry["follower_exit_invalid"] += 1
                else:
                    self.group_telemetry["rendezvous_unmet"] += 1
        return GroupBindings(
            partners=partners,
            followers=frozenset(
                (agent, idx) for (_, agent), idx in follower_idx.items()
            ),
            telemetry=self.group_telemetry,
        )

    def _extend_constraints(self, node: HLNode, where: tuple[int, ...]) -> None:
        """Append constraint-tree children, keeping coupled commits atomic."""
        round_state = node.round_state
        constraint_tree = node.constraint_tree
        depth = len(where)
        agent = node.agent_order[depth]
        layer = node.constraint_masks[depth]
        if layer is None:
            layer = tuple(
                round_state.table.directional_masks(agent, fixed_agent)
                for fixed_agent in node.agent_prefixes[depth]
            )
            node.constraint_masks[depth] = layer
        allowed = (1 << len(round_state.candidates[agent])) - 1
        for masks, fixed_idx in zip(layer, where):
            allowed &= masks[fixed_idx]
        group = round_state.group
        while allowed:
            bit = allowed & -allowed
            cand_idx = bit.bit_length() - 1
            allowed ^= bit
            if group is None:
                constraint_tree.append(where + (cand_idx,))
                continue
            partners = group.forced_followers(agent, cand_idx)
            if partners is None:
                continue
            if partners:
                order = node.agent_order
                assert all(
                    order[depth + 1 + rank] == partner
                    for rank, (partner, _) in enumerate(partners)
                ), "pair unit vs agent_order adjacency mismatch"
                self.group_telemetry["group_tree_forced"] += 1
                constraint_tree.append(
                    where + (cand_idx,) + tuple(c for _, c in partners))
            else:
                constraint_tree.append(where + (cand_idx,))

    def _advance_stages(
        self,
        config: tuple[int, ...],
        stages: tuple[int, ...],
        chosen: list[Candidate | None],
    ) -> tuple[int, ...]:
        new_stages: Optional[list[int]] = None
        for agent, cand in enumerate(chosen):
            start = stages[agent]
            manip = None if cand is None else cand.manip
            if manip is not None and len(manip.participants) > 1:
                assert all(
                    chosen[p] is not None and chosen[p].manip is manip
                    for p in manip.participants
                ), "participants of a pair op must advance together"
            stage = self._advance_agent_stage(agent, config[agent], start, manip)
            if stage != start:
                if new_stages is None:
                    new_stages = list(stages)
                new_stages[agent] = stage
        return stages if new_stages is None else tuple(new_stages)

    def _h_value(self, config: tuple[int, ...], stages: tuple[int, ...]) -> float:
        """Admissible lower bound in the blended objective. Makespan is
        priced in team-active SLOTS: any agent's remaining slots occupy
        distinct future active slots, so the peak lower-bounds the team."""
        peak = 0.0
        for agent in range(self.problem.num_agents):
            slots = self._slot_h[agent].h(stages[agent], config[agent])
            if not math.isfinite(slots):
                return math.inf
            peak = max(peak, slots)
        h = self._w_mk * peak
        if self._soc_terms is not None:
            total = 0.0
            for agent, term in enumerate(self._soc_terms):
                h_c = term.heuristic.h(stages[agent], config[agent])
                if not math.isfinite(h_c):
                    return math.inf
                total += h_c
            h += self._w_soc * total
        if self._dist_h is not None:
            total = 0.0
            for agent, table in enumerate(self._dist_h):
                h_d = table.h(stages[agent], config[agent])
                if not math.isfinite(h_d):
                    return math.inf
                total += h_d
            h += self._w_sod * total
        return h

    def _edge_cost(
        self,
        transitions: list[_CandidateTransition],
    ) -> float:
        """Cost of one high-level transition. Makespan charges the round's
        team-active slots (team-stationary slots retime to zero wall time)."""
        active_slot_mask = 0
        loss_slots = 0.0
        distance = 0.0
        for transition in transitions:
            active_slot_mask |= transition.active_slot_mask
            loss_slots += transition.loss_slots
            distance += transition.distance
        cost = self._w_mk * float(active_slot_mask.bit_count())
        if self._soc_terms is not None:
            cost += self._w_soc * loss_slots
        if self._dist_h is not None:
            cost += self._w_sod * distance
        return cost

    def _record_incumbent(self, node: HLNode) -> bool:
        """Record a goal and return whether it meets the stopping bound."""
        self._incumbent, self._upper = node, node.f
        self.incumbent_rounds = reconstruct(node)
        self.stats.upper_bound = node.f
        self.stats.gap = node.f - self.stats.lower_bound
        self.stats.last_improvement_seconds = time.monotonic() - self._solve_started
        if self.stats.solutions_found == 1 and not self.stats.first_solution_f:
            self.stats.first_solution_seconds = self.stats.last_improvement_seconds
            self.stats.first_solution_f = node.f
            if self.verbose:
                print(
                    f"cuarms) init sol t={self.stats.first_solution_seconds:.2f}s"
                    f" f={node.f:.2f} lb={self.stats.lower_bound:.2f}"
                    f" gap={self.stats.gap:.2f} hl={self.stats.hl_expansions}"
                )
        return node.f <= self._weight * self._f_root + 1e-9

    def _certify(self) -> None:
        """Mark the incumbent as optimal or bounded."""
        self.termination = self._certified_termination
        if self._weight > 1.0:
            self.stats.suboptimality_bound = self._weight

    def _rewrite(
        self, source: HLNode, target: HLNode, chosen: list[Candidate], edge_cost: float
    ) -> bool:
        """Relax a new or cheaper edge after a revisit.

        Every older source edge is already relaxed at the current ``source.g``.
        Direct and descendant updates stay inline to preserve incumbent-before-OPEN
        ordering without adding calls to this measured hot path.
        """
        source.outgoing_edges[target] = (edge_cost, chosen)
        direct_g = source.g + edge_cost
        if not direct_g < target.g:
            return False
        target.g = direct_g
        target.f = direct_g + target.h
        target.parent = source
        target.chosen_from_parent = chosen
        if target is self._incumbent and self._record_incumbent(target):
            return True
        queue = deque([target])
        if self._id_bound is not None:
            if target.f <= self._id_bound + 1e-9:
                self._open.push(target)
            else:
                self._min_next_bound = min(self._min_next_bound, target.f)
        elif (
            self._incumbent is not None
            and target.g + self._weight * target.h < self._upper
        ):
            self._open.push(target)
        while queue:
            current = queue.popleft()
            for successor, (transition_cost, via) in current.outgoing_edges.items():
                g_val = current.g + transition_cost
                if g_val < successor.g:
                    successor.g = g_val
                    successor.f = g_val + successor.h
                    successor.parent = current
                    successor.chosen_from_parent = via
                    if successor is self._incumbent and self._record_incumbent(successor):
                        return True
                    queue.append(successor)
                    if self._id_bound is not None:
                        if successor.f <= self._id_bound + 1e-9:
                            self._open.push(successor)
                        else:
                            self._min_next_bound = min(self._min_next_bound, successor.f)
                    elif (
                        self._incumbent is not None
                        and successor.g + self._weight * successor.h < self._upper
                    ):
                        self._open.push(successor)
        return False

    def _finish(self) -> Optional[HLNode]:
        assert self._incumbent is None or self.incumbent_rounds is not None
        return self._incumbent

    def solve(self, starts: tuple[int, ...]) -> Optional[HLNode]:
        """Solve from starts, using iterative deepening when configured."""
        config = self.config.search
        self._solve_started = time.monotonic()
        if not (config.optimize and config.optimize_strategy == "id"):
            return self._solve(starts)
        deadline = time.monotonic() + config.time_limit
        bound: Optional[float] = None
        while True:
            node = self._solve(starts, deadline=deadline, id_mode=True, id_bound=bound)
            if node is not None or self.termination in ("timeout", "hl_node_limit"):
                return node
            next_bound = self._min_next_bound
            if not math.isfinite(next_bound):
                return None
            assert bound is None or next_bound > bound, (
                "ID bound failed to escalate: next_bound=%r <= bound=%r"
                % (next_bound, bound)
            )
            bound = next_bound

    def _solve(
        self,
        starts: tuple[int, ...],
        deadline: Optional[float] = None,
        id_mode: bool = False,
        id_bound: Optional[float] = None,
    ) -> Optional[HLNode]:
        config = self.config.search
        stages0 = tuple(0 for _ in range(self.problem.num_agents))
        stages0 = self._advance_stages(starts, stages0, [None] * self.problem.num_agents)
        priorities = self._root_priorities(starts, stages0)
        root = HLNode(
            config=starts,
            stages=stages0,
            parent=None,
            chosen_from_parent=None,
            priorities=priorities,
            agent_order=self._agent_order(priorities, stages0),
        )
        optimize = config.optimize
        self._incumbent = None
        self._upper = math.inf
        self.incumbent_rounds = None
        if optimize:
            root.outgoing_edges = {}
            root.h = self._h_value(root.config, root.stages)
            root.f = root.g + root.h
            self._f_root = root.f
            self._id_bound = (root.f if id_bound is None else id_bound) if id_mode else None
            self._min_next_bound = math.inf
            self.stats.lower_bound = root.f
            self.stats.upper_bound = math.inf
            self.stats.gap = math.inf
            self.stats.bound_ratio = self._weight
        open_ = self._open = OpenSet(
            heap=optimize and config.open_policy == "priority"
        )
        open_.push(root)
        closed: dict[tuple, HLNode] = {(root.config, root.stages): root}
        if deadline is None:
            deadline = time.monotonic() + config.time_limit

        stats = self.stats
        num_agents = self.problem.num_agents
        # Group bindings force partner candidates atomically — the prepared
        # native engines do not model them, so pair problems run the Python
        # round (run_round gates its own native paths on state.group).
        round_runner = (
            _run_prepared_round
            if num_agents in (3, 4) and not self.has_pairs
            else run_round
        )
        max_hl_nodes = config.max_hl_nodes
        weight = self._weight
        monotonic = time.monotonic
        open_items = open_.items
        open_peek, open_discard, open_push = open_.peek, open_.discard_top, open_.push
        attempted = revisits = 0
        pibt_wall = 0.0
        measure_pibt = phase_detail_enabled()
        try:
            while open_items:
                if monotonic() > deadline:
                    self.termination = "timeout"
                    return self._finish()
                if len(closed) > max_hl_nodes:
                    self.termination = "hl_node_limit"
                    return self._finish()
                node = open_peek()
                if (
                    optimize
                    and self._incumbent is not None
                    and node.g + weight * node.h >= self._upper
                ):
                    open_discard()
                    continue
                at_goal = node.at_goal
                if at_goal is None:
                    at_goal = self.node_at_goal(node)
                if at_goal:
                    if not optimize:
                        self.termination = "solved"
                        return node
                    if self._incumbent is None or node.f < self._upper:
                        stats.solutions_found += 1
                        certified = self._record_incumbent(node)
                        if certified or self._id_bound is not None:
                            self._certify()
                            return self._finish()
                    open_discard()
                    continue
                constraint_tree = node.constraint_tree
                if not constraint_tree:
                    node.constraint_masks.clear()
                    open_discard()
                    continue
                if node.round_state is None:
                    self.ensure_expanded(node)
                round_state = node.round_state
                where = constraint_tree.popleft()
                who = node.agent_prefixes[len(where)]
                if len(where) < num_agents:
                    self._extend_constraints(node, where)
                rank_priorities = node.rank_priorities
                if rank_priorities is None:
                    rank_priorities = self._rank_priorities(node)
                attempted += 1
                if measure_pibt:
                    t0 = monotonic()
                committed = round_runner(
                    round_state, node.agent_order, rank_priorities, who, where,
                )
                if measure_pibt:
                    pibt_wall += monotonic() - t0
                if not committed:
                    continue
                chosen = [
                    candidates[candidate_index]
                    for candidates, candidate_index in zip(
                        round_state.candidates, round_state.committed
                    )
                ]
                new_config = tuple([cand.end_node for cand in chosen])
                transitions: list[_CandidateTransition]
                if optimize:
                    assert node.transition_rows is not None
                    transitions = [
                        row[candidate_index]
                        for row, candidate_index in zip(
                            node.transition_rows, round_state.committed
                        )
                    ]
                    new_stages = tuple(
                        transition.end_stage for transition in transitions
                    )
                elif not self.has_pairs:
                    assert round_state.end_stages is not None
                    new_stages = tuple(
                        row[candidate_index]
                        for row, candidate_index in zip(
                            round_state.end_stages, round_state.committed
                        )
                    )
                else:
                    new_stages = self._advance_stages(
                        new_config, node.stages, chosen
                    )
                key = (new_config, new_stages)
                existing = closed.get(key)
                if existing is not None:
                    revisits += 1
                    if optimize:
                        edge_cost = self._edge_cost(transitions)
                        prev = node.outgoing_edges.get(existing)
                        if prev is None or edge_cost < prev[0]:
                            if self._rewrite(node, existing, chosen, edge_cost):
                                self._certify()
                                return self._finish()
                        if self._id_bound is not None:
                            if existing.f <= self._id_bound + 1e-9:
                                open_push(existing)
                            else:
                                self._min_next_bound = min(self._min_next_bound, existing.f)
                        elif (
                            self._incumbent is None
                            or existing.g + weight * existing.h < self._upper
                        ):
                            open_push(existing)
                    else:
                        open_push(existing)
                    continue
                priorities = (
                    self._prepared_child_priorities(node, transitions)
                    if optimize
                    else self._child_priorities(node, new_config, new_stages)
                )
                child = HLNode(
                    config=new_config,
                    stages=new_stages,
                    parent=node,
                    chosen_from_parent=chosen,
                    priorities=priorities,
                    agent_order=self._agent_order(priorities, new_stages),
                )
                if optimize:
                    edge_cost = self._edge_cost(transitions)
                    child.g = node.g + edge_cost
                    child.h = self._h_value(new_config, new_stages)
                    child.f = child.g + child.h
                    child.outgoing_edges = {}
                    node.outgoing_edges[child] = (edge_cost, chosen)
                    closed[key] = child
                    if self._id_bound is not None and child.f > self._id_bound + 1e-9:
                        self._min_next_bound = min(self._min_next_bound, child.f)
                        continue
                    if (
                        self._incumbent is None
                        or child.g + weight * child.h < self._upper
                    ):
                        open_push(child)
                else:
                    closed[key] = child
                    open_push(child)
        finally:
            stats.rounds_attempted += attempted
            stats.revisits += revisits
            if self._prebuilt_tables is not None:
                cache = self._prebuilt_tables
                stats.table_gate_domain = cache.gate_domain
                stats.table_gate_survivors = cache.gate_survivors
                stats.table_gate_hits = cache.gate_hits
                stats.table_dense_fallbacks = cache.dense_fallbacks
            if measure_pibt:
                add_wall("pibt", pibt_wall, attempted)
        if optimize and self._incumbent is not None:
            self._certify()
        else:
            self.termination = "exhausted"
        return self._finish()

def reconstruct(goal_node: HLNode) -> list[list[Candidate]]:
    """Per-round chosen candidates, root first: [round][agent]."""
    rounds = []
    node = goal_node
    while node.parent is not None:
        rounds.append(node.chosen_from_parent)
        node = node.parent
    rounds.reverse()
    return rounds
