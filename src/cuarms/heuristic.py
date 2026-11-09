# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Cost-to-go for each robot: from a roadmap node and task stage to the end of its sequence.

For each stage, a backward Dijkstra from the stage's goal nodes gives the cost to reach it,
and a tail adds a lower bound on everything after (the manipulation itself, travel to later
goals). Waiting for other robots is ignored, which keeps the estimate admissible.

The edge weights are configurable: seconds under the cost model guide PIBT and the candidate
beam, and distance or slot weights feed cost bounds and ranking. Search relies on h == 0 only
when a robot has finished and on every manipulation lowering h by at least its cost; the
distance variant does not guarantee the first and is used only in bounds.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
import torch

from cuarms.problem import AgentSpec, Stage


def sequence_reachable(spec: AgentSpec) -> bool:
    """Whether the relaxed per-agent stage chain is reachable."""
    stages = spec.stages
    if not stages:
        return True

    roadmap = spec.roadmap
    edge_enabled = spec.validity.edge.any(dim=1)
    labels = roadmap.components() if bool(edge_enabled.all()) else None

    def connected(sources: list[int], targets: list[int]) -> bool:
        if labels is not None:
            source_labels = {labels[node] for node in sources}
            return any(labels[node] in source_labels for node in targets)
        reached = roadmap.reachable(sources, edge_enabled)
        return any(reached[node] for node in targets)

    if not connected(sorted(stages[0].goals), [spec.start_node]):
        return False
    for stage, following in zip(stages, stages[1:]):
        completion = (
            sorted({p.exit_of(spec.agent) for p in stage.manips})
            if stage.manips
            else sorted(stage.goals)
        )
        if not connected(sorted(following.goals), completion):
            return False
    return True


class SequenceHeuristic:
    def __init__(
        self,
        spec: AgentSpec,
        edge_weights: Optional[torch.Tensor] = None,
        manip_stage_cost: Optional[Callable[[int, Stage], float]] = None,
        primitive_costs: Optional[dict[int, float]] = None,
        allow_zero_manip: bool = False,
    ) -> None:
        """edge_weights: [num_edges] Dijkstra edge costs; None = the cost
        model's edge times (seconds). manip_stage_cost: admissible cost of
        completing one indexed manip stage in the same currency; None = the
        CHEAPEST realization's trace_cost(q_trace, min_duration).
        allow_zero_manip: the distance currency only (module docstring
        EXCEPTION) — a stationary trace legitimately costs 0."""
        roadmap = spec.roadmap
        if edge_weights is None:
            edge_weights = spec.cost.edge_costs(
                roadmap.nodes, roadmap.edge_from, roadmap.edge_to
            )
        # An edge invalid in EVERY mode can never be traversed: infinite
        # weight is exact, and tightens h past paths the search cannot take.
        never_valid = ~spec.validity.edge.any(dim=1)
        if bool(never_valid.any()):
            edge_weights = edge_weights.masked_fill(
                never_valid.to(edge_weights.device), math.inf
            )
        self.edge_weights = edge_weights
        self.h_stage: list[list[float]] = [
            roadmap.dijkstra(sorted(stage.goals), self._stage_weights(spec, stage)).tolist()
            for stage in spec.stages
        ]
        num_stages = len(spec.stages)
        if manip_stage_cost is None:
            def manip_stage_cost(_stage_index: int, stage: Stage) -> float:
                # Multi-goal manip stages (one primitive per goal node): the
                # admissible bound is the CHEAPEST realization.
                return min(
                    spec.cost.trace_cost(p.trace_of(spec.agent), p.min_duration)
                    for p in stage.manips
                )

        self.primitive_costs = dict(primitive_costs or ())
        self.manip_cost: list[float] = []
        for stage_index, stage in enumerate(spec.stages):
            if not stage.manips:
                self.manip_cost.append(0.0)
            else:
                cost = manip_stage_cost(stage_index, stage)
                if allow_zero_manip:
                    assert cost >= 0.0, "manipulation stage cost must be nonnegative"
                else:
                    assert cost > 0.0, "manipulation stage must have positive cost"
                self.manip_cost.append(cost)

        # tail[s]: remaining lower bound AFTER standing on a goal node of
        # stage s (before running its manipulation, if any). A final
        # manipulation stage still costs its trace — set BEFORE the backward
        # chain so earlier tails include it.
        self.tail = [0.0] * num_stages
        if num_stages and spec.stages[-1].manips:
            self.tail[-1] = self.manip_cost[-1]
        for s in range(num_stages - 2, -1, -1):
            stage = spec.stages[s]
            if stage.manips:
                completion_nodes = sorted({p.exit_of(spec.agent) for p in stage.manips})
            else:
                completion_nodes = sorted(stage.goals)
            entry = min(self.h_stage[s + 1][node] for node in completion_nodes)
            self.tail[s] = self.manip_cost[s] + entry + self.tail[s + 1]

        self.num_stages = num_stages

    def _stage_weights(self, spec: AgentSpec, stage: Stage) -> torch.Tensor:
        """The edge weights for one stage's cost-to-go: infinite on edges no mode of the stage
        allows (Stage.modes), which the robot cannot take during it."""
        if stage.modes is None:
            return self.edge_weights
        _, usable = spec.usable(stage.modes)
        return self.edge_weights.masked_fill(~usable.to(self.edge_weights.device), math.inf)

    def h(self, stage: int, node: int) -> float:
        if stage >= self.num_stages:
            return 0.0
        return self.h_stage[stage][node] + self.tail[stage]

    def stage_h_row(self, stage: int) -> list[float] | None:
        """Per-node cost-to-go to the CURRENT stage's goal set only (beam
        scoring, plain floats); None past the end."""
        if stage >= self.num_stages:
            return None
        return self.h_stage[stage]


def slot_heuristic(spec: AgentSpec) -> SequenceHeuristic:
    """The SLOT-currency instance: h(stage, node) = remaining SLOTS — hop
    count (unit edge weights) through the remaining stage sequence + exactly
    1 per remaining manip stage. A manipulation occupies one slot/round; its
    min_duration dwell is a retime-level TimeFloor (seconds, often absorbed
    by other robots' concurrent motion) and is NOT priced here."""
    return SequenceHeuristic(
        spec,
        edge_weights=torch.ones(spec.roadmap.num_edges),
        manip_stage_cost=lambda _stage_index, _stage: 1.0,
    )


def distance_heuristic(spec: AgentSpec) -> SequenceHeuristic:
    """The DISTANCE-currency instance (the optimize-mode w_sod channel):
    h(stage, node) = a lower bound on the agent's remaining sum-of-distance
    — edge weights are CostModel.segment_distance of each edge's endpoints,
    a manip stage costs its cheapest realization's path_distance(q_trace)
    (hold-padding and dwells are stationary: zero distance). Both are
    RETIME-INVARIANT, so the bound holds for the retimed plan's
    sum_of_distances: joint metric exactly (collinear tick subdivision sums
    to the endpoint L2); callback metrics as a triangle-inequality lower
    bound of the tick-summed path distance."""
    roadmap = spec.roadmap
    edge_weights = spec.cost.roadmap_edge_distances(
        roadmap.nodes,
        roadmap.edge_from,
        roadmap.edge_to,
        spec.spheres,
    )
    stages = spec.stages
    primitives = [prim for stage in stages for prim in stage.manips]
    primitive_costs = spec.cost.path_distances(
        [prim.trace_of(spec.agent) for prim in primitives]
    )
    stage_costs = []
    offset = 0
    for stage in stages:
        count = len(stage.manips)
        stage_costs.append(
            min(primitive_costs[offset : offset + count]) if count else 0.0
        )
        offset += count
    return SequenceHeuristic(
        spec,
        edge_weights=edge_weights,
        manip_stage_cost=lambda stage_index, _stage: stage_costs[stage_index],
        primitive_costs={
            id(prim): cost for prim, cost in zip(primitives, primitive_costs)
        },
        allow_zero_manip=True,
    )


class BlendedHeuristic:
    """Weighted sum of same-shape currency tables — the optimizing beam's
    RANKING view when w_sod > 0 (rank in the SAME blended currency as the
    HL f: (w_mk/horizon + w_soc) x the slot table + w_sod x the distance
    table — the caller amortizes makespan per slot, see LaCAM._slot_travel_cost).
    Each part's h lower-bounds its own currency, so the blend lower-bounds
    the blended currency; the search's admissible BOUND stays
    channel-separate regardless (lacam._h_value) — this class only orders
    candidates. Exposes exactly the surface the beam reads: edge_weights
    (valid_adjacency weights), h / stage_h_row / tail (CandidateScorer).

    Weights must be positive: a zero weight would turn an unreachable
    part's inf into nan (0 * inf) — callers drop zero-weight parts."""

    def __init__(self, parts: tuple[tuple[float, SequenceHeuristic], ...]) -> None:
        assert parts and all(w > 0.0 for w, _ in parts)
        first = parts[0][1]
        self.num_stages = first.num_stages
        self.edge_weights = sum(w * h.edge_weights for w, h in parts)
        self.h_stage = sum(
            w * np.asarray(h.h_stage) for w, h in parts
        ).tolist()
        self.tail = sum(
            w * np.asarray(h.tail) for w, h in parts
        ).tolist()

    def h(self, stage: int, node: int) -> float:
        if stage >= self.num_stages:
            return 0.0
        return self.h_stage[stage][node] + self.tail[stage]

    def stage_h_row(self, stage: int) -> list[float] | None:
        if stage >= self.num_stages:
            return None
        return self.h_stage[stage]
