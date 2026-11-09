# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Candidate moves for one robot in one search round, and their collision spheres.

A round lasts a fixed number of ticks. A candidate fills it with slots (roadmap edges,
waits, and manipulations); after a manipulation, the remaining slots use the object's new
mode. `realize` lays the slots out on ticks, and path assembly, time floors, and collision
geometry all use that layout.

`CandidateScorer` ranks candidates by cost-to-go, and a beam keeps the best ones for PIBT.
"""
from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, NamedTuple, Optional, Union

import numpy as np
import torch

from cuarms.config import (
    Config,
    RankConfig,
    SearchConfig,
    SelectConfig,
    TableConfig,
    rank_policy_names,
)
from cuarms.heuristic import SequenceHeuristic
from cuarms.problem import AgentSpec, ManipPrimitive, Stage
from cuarms.profiling import phase, phase_detail_enabled
from cuarms.spheres import pad_rows, pad_sphere_sets, pool_layout, pool_rows, reduce_swept_blocks
from cuarms.table import AgentRoundSpheres, RoundAssembly


@dataclass(frozen=True)
class Edge:
    """One roadmap edge; span 1."""

    edge: int
    node: int


@dataclass(frozen=True)
class Wait:
    """Still at a node; span 1."""

    node: int


@dataclass(frozen=True, eq=False)
class Manip:
    """Identity-keyed manipulation slot occupying span slots."""

    prim: ManipPrimitive
    span: int


Slot = Union[Edge, Wait, Manip]

class Adjacency:
    """Filtered CSR with Python rows materialized only when the beam visits them."""

    def __init__(self, spec: AgentSpec, weights: torch.Tensor, mode: int) -> None:
        roadmap = spec.roadmap
        edge_to = roadmap.edge_to.numpy()
        enabled = (
            spec.validity.edge[:, mode].numpy()
            & spec.validity.node[:, mode].numpy()[edge_to]
        )
        ordered = roadmap._csr_edge_ids
        self._edges = ordered[enabled[ordered]]
        self._targets = edge_to[self._edges]
        self._weights = weights.cpu().numpy()[self._edges]
        counts = np.bincount(
            roadmap.edge_from.numpy()[self._edges], minlength=roadmap.num_nodes
        )
        self._indptr = np.concatenate(([0], np.cumsum(counts)))
        self._rows: list[Optional[list[tuple[int, int, float]]]] = [
            None
        ] * roadmap.num_nodes

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, node: int) -> list[tuple[int, int, float]]:
        row = self._rows[node]
        if row is None:
            node %= len(self._rows)
            selection = slice(self._indptr[node], self._indptr[node + 1])
            row = list(zip(
                self._edges[selection].tolist(),
                self._targets[selection].tolist(),
                self._weights[selection].tolist(),
                strict=True,
            ))
            self._rows[node] = row
        return row


@dataclass
class Candidate:
    slots: tuple[Slot, ...]
    end_node: int
    end_h: float
    # Cached manipulation primitive, if this candidate has one.
    manip: Optional[ManipPrimitive] = None

    def __post_init__(self) -> None:
        for slot in self.slots:
            if isinstance(slot, Manip):
                self.manip = slot.prim
                break

    @property
    def is_pure_wait(self) -> bool:
        return all(isinstance(slot, Wait) for slot in self.slots)


def nominal_tick_seconds(spec: AgentSpec, config: Config) -> float:
    """Return the nominal tick duration used to size manipulation slots."""
    if config.search.tick_seconds is not None:
        return config.search.tick_seconds
    return config.roadmap.tick_step / float(spec.cost.velocity_limits.max())


def manip_span(prim: ManipPrimitive, ticks_per_edge: int, tick_seconds: float) -> int:
    """Return slots needed for what retime realizes: the trace (at least its
    minimum duration), then each tick's timed events held for the longest."""
    longest = {}
    for event in prim.events:
        longest[event.tick] = max(longest.get(event.tick, 0.0), event.duration)
    need = max(float(prim.ticks), prim.min_duration / tick_seconds) + sum(longest.values()) / tick_seconds
    return max(1, math.ceil(need / ticks_per_edge))


@dataclass(frozen=True)
class SlotLayout:
    """Candidate-local tick layout shared by assembly and retiming."""

    ticks: int
    slot_ranges: tuple[tuple[int, int], ...]
    # Manipulation-specific ranges, if the candidate has one.
    manip_slot: Optional[int]
    trace_range: Optional[tuple[int, int]]
    hold_range: Optional[tuple[int, int]]
    floor_range: Optional[tuple[int, int]]

    # Event anchors and successor-mode slots.
    event_ticks: tuple[int, ...]
    post_manip: tuple[bool, ...]


def realize(slots: tuple[Slot, ...], ticks_per_edge: int, horizon: int) -> SlotLayout:
    """Return the tick layout for a slot tuple."""
    budget = horizon * ticks_per_edge
    ranges: list[tuple[int, int]] = []
    manip_slot = trace_range = hold_range = floor_range = None
    event_ticks: tuple[int, ...] = ()
    post: list[bool] = []
    at = 0
    for index, slot in enumerate(slots):
        if isinstance(slot, Manip):
            assert manip_slot is None, "at most one Manip slot per candidate"
            prim = slot.prim
            width = slot.span * ticks_per_edge
            if slot.span > horizon:
                assert len(slots) == 1, "an over-horizon Manip must be the sole slot"
                width = max(budget, prim.ticks)
            assert prim.ticks <= width, "trace exceeds its slot span"
            manip_slot = index
            trace_range = (at, at + prim.ticks)
            hold_range = (at + prim.ticks, at + width)
            event_ticks = tuple(at + event.tick for event in prim.events)
            ranges.append((at, at + width))
            at += width
        else:
            ranges.append((at, at + ticks_per_edge))
            at += ticks_per_edge
        post.append(manip_slot is not None and index > manip_slot)
    if manip_slot is not None:
        still_end = hold_range[1]
        for index in range(manip_slot + 1, len(slots)):
            if not isinstance(slots[index], Wait):
                break
            still_end = ranges[index][1]
        floor_range = (trace_range[0], still_end)
    return SlotLayout(
        ticks=at,
        slot_ranges=tuple(ranges),
        manip_slot=manip_slot,
        trace_range=trace_range,
        hold_range=hold_range,
        floor_range=floor_range,
        event_ticks=event_ticks,
        post_manip=tuple(post),
    )


def valid_adjacency(spec: AgentSpec, edge_weights: torch.Tensor, mode: int) -> Adjacency:
    """Return valid weighted outgoing edges without boxing the whole graph."""
    return Adjacency(spec, edge_weights, mode)


def slots_key(slots: tuple[Slot, ...]) -> tuple:
    """Return a cache key using manipulation identity rather than value."""
    return tuple(
        ("manip", id(slot.prim)) if isinstance(slot, Manip) else slot for slot in slots
    )


class BeamEntry(NamedTuple):
    """One partial candidate in the current or successor stage."""

    score: float  # f = g + h(node)
    g: float
    node: int
    manip_used: bool
    spans: int
    slots: tuple[Slot, ...]


class CandidateScorer:
    """Node heuristic used while expanding one candidate lane."""

    def __init__(self, row: Optional[list[float]], tail: float = 0.0) -> None:
        self.row = row
        self.tail = tail if row is not None else 0.0

    @classmethod
    def for_stage(
        cls, heuristic: SequenceHeuristic, stage: int
    ) -> "CandidateScorer":
        row = heuristic.stage_h_row(stage)
        return cls(row, heuristic.tail[stage] if row is not None else 0.0)

    def h(self, node: int) -> float:
        return self.row[node] + self.tail if self.row is not None else 0.0


class CandidateBeam:
    """Beam over partial slot sequences for one agent and round."""

    def __init__(
        self,
        spec: AgentSpec,
        heuristic: SequenceHeuristic,
        stage_idx: int,
        manip_allowed: bool,
        adjacency: Adjacency,
        successor_adjacency: Optional[Adjacency],
        successor_node_valid: Optional[list[bool]],
        config: SearchConfig,
        tick_seconds: float,
        generator: torch.Generator,
        travel_goal_cost: Optional[list[float]] = None,
        slot_cost: float = 1.0,
        manip_rank_cost: Optional[Callable[[ManipPrimitive, int], float]] = None,
    ) -> None:
        # Ranking prices the high-level objective currency per slot; the
        # heuristic tables and adjacency edge weights carry the same currency.
        self.slot_cost = slot_cost
        self.manip_rank_cost = manip_rank_cost
        self.horizon = config.horizon
        self.width = config.beam.width
        self.greedy_fraction = config.beam.greedy_fraction
        self.generator = generator
        self.ticks_per_edge = spec.roadmap.ticks_per_edge
        self.tick_seconds = tick_seconds
        self.current = (
            CandidateScorer(travel_goal_cost)
            if travel_goal_cost is not None
            else CandidateScorer.for_stage(heuristic, stage_idx)
        )
        self.advanced = CandidateScorer.for_stage(heuristic, stage_idx + 1)
        self.adjacency = adjacency
        self.successor_adjacency = successor_adjacency
        self.successor_node_valid = successor_node_valid
        stage = spec.stages[stage_idx] if stage_idx < len(spec.stages) else None
        # A chained stage pins the agent at the previous manipulation's exit:
        # no travel before its manip and none after a manip whose successor
        # stage is chained — wait or continue only, so a chunked dwell stays
        # contiguous at one node and PIBT cannot push the dwelling agent
        # (its candidate set has no moves).
        self.stage_chained = stage is not None and stage.chained
        self.successor_chained = (stage_idx + 1 < len(spec.stages)
                                  and spec.stages[stage_idx + 1].chained)
        self.manips_by_entry: dict[int, list[ManipPrimitive]] = {}
        if manip_allowed and stage is not None:
            for prim in stage.manips:
                # Followers receive forced candidates from the leader.
                if len(prim.participants) > 1 and prim.agent != spec.agent:
                    continue
                self.manips_by_entry.setdefault(prim.entry_node, []).append(prim)

    def scorer(self, entry: BeamEntry) -> CandidateScorer:
        return self.advanced if entry.manip_used else self.current

    def run(self, node: int) -> list[BeamEntry]:
        beam = [BeamEntry(self.current.h(node), 0.0, node, False, 0, ())]
        while any(entry.spans < self.horizon for entry in beam):
            expanded: list[BeamEntry] = []
            for entry in beam:
                if entry.spans >= self.horizon:
                    expanded.append(entry)
                    continue
                self.expand_wait(entry, expanded)
                self.expand_edges(entry, expanded)
                if not entry.manip_used:
                    self.expand_manips(entry, expanded)
            # Preserve stage-advancing entries in their own beam refiner.
            travel = [entry for entry in expanded if not entry.manip_used]
            manips = [entry for entry in expanded if entry.manip_used]
            kept_travel = self.prune(travel)
            kept_manips = self.prune(manips)
            beam = kept_travel + kept_manips
        return beam

    def expand_wait(self, entry: BeamEntry, out: list[BeamEntry]) -> None:
        h = self.scorer(entry)
        g = entry.g + self.slot_cost
        out.append(
            BeamEntry(
                g + h.h(entry.node),
                g,
                entry.node,
                entry.manip_used,
                entry.spans + 1,
                entry.slots + (Wait(entry.node),),
            )
        )

    def expand_edges(self, entry: BeamEntry, out: list[BeamEntry]) -> None:
        pinned = self.successor_chained if entry.manip_used else self.stage_chained
        if pinned:
            return  # a chained stage pins the agent: wait or continue only
        adjacency = self.successor_adjacency if entry.manip_used else self.adjacency
        if adjacency is None:  # unmapped successor tuple: Wait-only after the Manip
            return
        h = self.scorer(entry)
        for edge_id, to, edge_time in adjacency[entry.node]:
            g = entry.g + edge_time
            out.append(
                BeamEntry(
                    g + h.h(to),
                    g,
                    to,
                    entry.manip_used,
                    entry.spans + 1,
                    entry.slots + (Edge(edge_id, to),),
                )
            )

    def expand_manips(self, entry: BeamEntry, out: list[BeamEntry]) -> None:
        for prim in self.manips_by_entry.get(entry.node, ()):
            pair = len(prim.participants) > 1
            # A coupled primitive starts from the round-start rendezvous.
            if pair and entry.spans != 0:
                continue
            # A mapped successor mode must permit the primitive exit node.
            if self.successor_node_valid is not None and not self.successor_node_valid[prim.exit_node]:
                continue
            span = manip_span(prim, self.ticks_per_edge, self.tick_seconds)
            if not self.fits_or_sole_slot_stretch(entry.spans, span):
                continue
            if self.manip_rank_cost is not None:
                g = entry.g + self.manip_rank_cost(prim, span)
            else:
                g = entry.g + float(span)
            slots = entry.slots + (Manip(prim, span),)
            spans = entry.spans + span  # > horizon marks a stretch complete
            if pair and span <= self.horizon:
                # Stay inside the shared swept volume for the rest of the round.
                waits = self.horizon - spans
                slots += tuple(Wait(prim.exit_node) for _ in range(waits))
                spans = self.horizon
                g += waits * self.slot_cost
            out.append(
                BeamEntry(
                    g + self.advanced.h(prim.exit_node),
                    g,
                    prim.exit_node,
                    True,
                    spans,
                    slots,
                )
            )

    def fits_or_sole_slot_stretch(self, spans: int, span: int) -> bool:
        """Allow a primitive that fits, or an over-horizon sole slot."""
        return spans + span <= self.horizon or (spans == 0 and span > self.horizon)

    def prune(self, entries: list[BeamEntry]) -> list[BeamEntry]:
        """Keep the best fraction and sample the remainder uniformly."""
        if len(entries) <= self.width:
            return entries
        greedy = max(1, round(self.width * self.greedy_fraction))
        order = sorted(
            range(len(entries)), key=lambda i: (entries[i].score, entries[i].node, i)
        )
        rest = order[greedy:]
        perm = torch.randperm(len(rest), generator=self.generator).tolist()
        return [entries[i] for i in order[:greedy]] + [
            entries[rest[p]] for p in perm[: self.width - greedy]
        ]

    def assemble(self, entries: list[BeamEntry]) -> list[tuple[float, Candidate]]:
        """Build a slot-key-deduplicated scored candidate pool."""
        scored: list[tuple[float, Candidate]] = []
        seen: set[tuple] = set()
        for entry in entries:
            key = slots_key(entry.slots)
            if key in seen:
                continue
            seen.add(key)
            scored.append(
                (
                    entry.score,
                    Candidate(
                        slots=entry.slots,
                        end_node=entry.node,
                        end_h=self.scorer(entry).h(entry.node),
                    ),
                )
            )
        return scored

    def pure_wait(self, node: int) -> Candidate:
        return Candidate(
            slots=tuple(Wait(node) for _ in range(self.horizon)),
            end_node=node,
            end_h=self.current.h(node),
        )


def motion_spans(cand: Candidate) -> int:
    """Return candidate spans not spent waiting."""
    return sum(
        slot.span if isinstance(slot, Manip) else (0 if isinstance(slot, Wait) else 1)
        for slot in cand.slots
    )


def quantize_f(f: float, quantum: float) -> float:
    """Return the ranking bucket for an f score."""
    return round(f, round(-math.log10(quantum)))


def rank_advancing_first(
    scored: list[tuple[float, Candidate]], config: RankConfig
) -> list[tuple[float, Candidate]]:
    """Rank stage-advancing candidates before travel-only candidates."""
    quantum = config.f_tie_quantum
    return sorted(
        scored,
        key=lambda fc: (
            fc[1].manip is None,
            quantize_f(fc[0], quantum) if fc[1].manip is not None else 0.0,
            fc[1].end_h,
            motion_spans(fc[1]),
        ),
    )


def rank_f(
    scored: list[tuple[float, Candidate]], config: RankConfig
) -> list[tuple[float, Candidate]]:
    """Rank candidates by f score."""
    quantum = config.f_tie_quantum
    return sorted(
        scored,
        key=lambda fc: (quantize_f(fc[0], quantum), fc[1].end_h, motion_spans(fc[1])),
    )


def rank_end_h(
    scored: list[tuple[float, Candidate]], config: RankConfig
) -> list[tuple[float, Candidate]]:
    """Rank candidates by endpoint heuristic."""
    quantum = config.f_tie_quantum
    return sorted(
        scored,
        key=lambda fc: (fc[1].end_h, quantize_f(fc[0], quantum), motion_spans(fc[1])),
    )


rank_functions = {
    "advancing_first": rank_advancing_first,
    "f": rank_f,
    "end_h": rank_end_h,
}
assert set(rank_functions) == set(rank_policy_names)


def rank_candidates(
    scored: list[tuple[float, Candidate]], config: RankConfig
) -> list[tuple[float, Candidate]]:
    with phase("candidates/rank") if phase_detail_enabled() else nullcontext():
        return rank_functions[config.policy](scored, config)


def select_candidates(
    ranked: list[tuple[float, Candidate]],
    pure_wait: Candidate,
    config: SelectConfig,
    retain_pair_primitives: bool = False,
) -> list[Candidate]:
    """Diversify ranked endpoints, then retain waits and coupled primitives."""
    if config.k_per_end is None:
        candidates = [cand for _, cand in ranked[: config.k_top]]
    else:
        candidates = []
        skipped = []
        per_end: dict[int, int] = {}
        for _, cand in ranked:
            if per_end.get(cand.end_node, 0) < config.k_per_end:
                per_end[cand.end_node] = per_end.get(cand.end_node, 0) + 1
                candidates.append(cand)
            else:
                skipped.append(cand)
            if len(candidates) == config.k_top:
                break
        if len(candidates) < config.k_top:
            candidates.extend(skipped[: config.k_top - len(candidates)])
    if not any(cand.is_pure_wait for cand in candidates):
        # Keep a non-wait option when k_top is one.
        if len(candidates) == config.k_top and len(candidates) > 1:
            candidates[-1] = pure_wait
        else:
            candidates.append(pure_wait)
    if retain_pair_primitives:
        kept = {id(cand.manip) for cand in candidates if cand.manip is not None}
        for _, cand in ranked:
            prim = cand.manip
            if prim is not None and len(prim.participants) > 1 and id(prim) not in kept:
                kept.add(id(prim))
                candidates.append(cand)
    return candidates


def forced_follower_candidates(
    spec: AgentSpec,
    stage: Stage,
    node: int,
    successor_node_valid: Optional[list[bool]],
    ticks_per_edge: int,
    tick_seconds: float,
    horizon: int,
) -> list[Candidate]:
    """Build forced candidates for followers at a coupled primitive's entry."""
    out: list[Candidate] = []
    for prim in stage.manips:
        if len(prim.participants) == 1 or spec.agent == prim.agent:
            continue
        if node != prim.entry_of(spec.agent):
            continue
        exit_node = prim.exit_of(spec.agent)
        if successor_node_valid is not None and not successor_node_valid[exit_node]:
            continue
        span = manip_span(prim, ticks_per_edge, tick_seconds)
        slots: tuple[Slot, ...] = (Manip(prim, span),)
        if span <= horizon:
            slots += tuple(Wait(exit_node) for _ in range(horizon - span))
        out.append(Candidate(slots=slots, end_node=exit_node, end_h=0.0))
    return out


def exchange_hold_candidates(
    spec: AgentSpec,
    stage: Stage,
    node: int,
    selected: list[Candidate],
    successor_node_valid: Optional[list[bool]],
    ticks_per_edge: int,
    tick_seconds: float,
    horizon: int,
) -> list[Candidate]:
    """One markable (no-Edge) realization per exchange prim whose entry this
    agent sits at: Manip + Waits at its exit. The beam welds post-manip travel
    toward the successor goal into every realization it keeps, so when that
    goal is not the exit no selected candidate is Edge-free — and only
    Edge-free candidates carry exchange marks (exchange_marks), the sole
    passage past a pinned counterpart's guaranteed near-contact geometry.
    Empty for every domain without exchange ops."""
    out: list[Candidate] = []
    for prim in stage.manips:
        if not prim.exchange_ops or spec.agent != prim.agent:
            continue
        if node != prim.entry_of(spec.agent):
            continue
        exit_node = prim.exit_of(spec.agent)
        if successor_node_valid is not None and not successor_node_valid[exit_node]:
            continue
        if any(
            cand.manip is prim
            and not any(isinstance(slot, Edge) for slot in cand.slots)
            for cand in selected
        ):
            continue
        span = manip_span(prim, ticks_per_edge, tick_seconds)
        slots: tuple[Slot, ...] = (Manip(prim, span),)
        if span <= horizon:
            slots += tuple(Wait(exit_node) for _ in range(horizon - span))
        out.append(Candidate(slots=slots, end_node=exit_node, end_h=0.0))
    return out


def enumerate_candidates(
    spec: AgentSpec,
    heuristic: SequenceHeuristic,
    node: int,
    stage_idx: int,
    manip_allowed: bool,
    adjacency: Adjacency,
    successor_adjacency: Optional[Adjacency],
    successor_node_valid: Optional[list[bool]],
    config: SearchConfig,
    tick_seconds: float,
    generator: torch.Generator,
    travel_goal_cost: Optional[list[float]] = None,
    slot_cost: float = 1.0,
    manip_rank_cost: Optional[Callable[[ManipPrimitive, int], float]] = None,
) -> list[Candidate]:
    """Enumerate, rank, and select candidates for one agent."""
    beam = CandidateBeam(
        spec,
        heuristic,
        stage_idx,
        manip_allowed,
        adjacency,
        successor_adjacency,
        successor_node_valid,
        config,
        tick_seconds,
        generator,
        travel_goal_cost=travel_goal_cost,
        slot_cost=slot_cost,
        manip_rank_cost=manip_rank_cost,
    )
    ranked = rank_candidates(beam.assemble(beam.run(node)), config.rank)
    candidates = select_candidates(
        ranked, beam.pure_wait(node), config.select,
        retain_pair_primitives=spec.in_pair,
    )
    if manip_allowed and stage_idx < len(spec.stages):
        stage = spec.stages[stage_idx]
        candidates += forced_follower_candidates(
            spec,
            stage,
            node,
            successor_node_valid,
            spec.roadmap.ticks_per_edge,
            tick_seconds,
            config.horizon,
        )
        candidates += exchange_hold_candidates(
            spec,
            stage,
            node,
            candidates,
            successor_node_valid,
            spec.roadmap.ticks_per_edge,
            tick_seconds,
            config.horizon,
        )
    return candidates


# One candidate's exchange mark: (own op id, counterpart op ids certified against).
ExchangeMark = tuple[int, frozenset]


def exchange_marks(
    spec: AgentSpec, stage_idx: int, cands: list[Candidate]
) -> Optional[list[Optional[ExchangeMark]]]:
    """Per-candidate exchange marks for one agent round; None when nothing is
    marked (the fast path every existing domain takes). ONLY candidates with no
    Edge slot are ever marked: wait-padded Manip candidates carry their prim's
    (op, exchange_ops); when the CURRENT stage is chained and its manip has
    exchange ops, every pure-Wait candidate of the pinned round carries
    (stage.op, exchange_ops). Candidates containing an Edge stay unmarked —
    build_sphere_plan welds same-round travel into a Manip candidate's swept
    set, and no stream certificate covers that travel against the pinned
    counterpart."""
    stage = spec.stages[stage_idx] if stage_idx < len(spec.stages) else None
    pinned_mark: Optional[ExchangeMark] = None
    if stage is not None and stage.manips:
        exchange = {prim.exchange_ops for prim in stage.manips}
        assert len(exchange) == 1, (
            f"op {stage.op}: alternative realizations disagree on exchange_ops"
        )
        ops = next(iter(exchange))
        if ops and stage.chained:
            pinned_mark = (stage.op, ops)
    marks: list[Optional[ExchangeMark]] = []
    marked = False
    for cand in cands:
        mark: Optional[ExchangeMark] = None
        if cand.manip is not None and cand.manip.exchange_ops:
            if not any(isinstance(slot, Edge) for slot in cand.slots):
                mark = (cand.manip.op, cand.manip.exchange_ops)
        elif pinned_mark is not None and cand.is_pure_wait:
            mark = pinned_mark
        marks.append(mark)
        marked = marked or mark is not None
    return marks if marked else None


@dataclass
class SpherePlan:
    """Cacheable collision geometry for one agent's candidate list."""

    # Candidate-to-source mapping and cached source geometry.
    candidate_sources: list[tuple[str, int]]
    # Solver-local: CPU at construction, promoted once on first dense gather.
    tick_rows: Optional[torch.Tensor]
    swept: Optional[torch.Tensor]


def build_sphere_plan(
    spec: AgentSpec,
    candidates: list[Candidate],
    held_op: Optional[int],
    successor_held: Optional[int],
    horizon: int,
    config: TableConfig,
    swept_cache: dict[tuple, torch.Tensor],
) -> SpherePlan:
    """Build cacheable tick-row and swept geometry for candidates."""
    roadmap = spec.roadmap
    ticks = roadmap.ticks_per_edge
    layout = pool_layout(spec.spheres)
    device = spec.spheres.device

    def slot_rows(slot: Slot) -> torch.Tensor:
        """Return flat-pool gather indices for one travel slot."""
        if isinstance(slot, Edge):
            return layout.edge_rows(slot.edge)
        return torch.full((ticks,), layout.node_row(slot.node), dtype=torch.long)

    candidate_sources: list[tuple[str, int]] = []
    tick_rows: list[torch.Tensor] = []
    swept_sets: list[torch.Tensor] = []
    for cand in candidates:
        prim = cand.manip
        if prim is None:
            candidate_sources.append(("tick", len(tick_rows)))
            tick_rows.append(torch.cat([slot_rows(slot) for slot in cand.slots]))
        elif len(prim.participants) > 1 and spec.agent != prim.agent:
            # The leader owns the shared swept volume; followers use an inert row.
            assert all(isinstance(slot, (Manip, Wait)) for slot in cand.slots), (
                "a forced follower candidate cannot contain travel"
            )
            candidate_sources.append(("swept", len(swept_sets)))
            swept_sets.append(pad_rows(1, 1, device).reshape(1, 4))
        else:
            assert prim.swept is not None, "preflight must set swept volumes"
            key = (slots_key(cand.slots), held_op, successor_held)
            if len(prim.participants) > 1:
                key += (spec.agent,)  # a shared prim id sits in two agents' lists
            swept = swept_cache.get(key)
            if swept is None:
                slot_layout = realize(cand.slots, ticks, horizon)
                pre = [
                    slot_rows(slot)
                    for slot, post in zip(cand.slots, slot_layout.post_manip)
                    if not post and not isinstance(slot, Manip)
                ]
                successor = [
                    slot_rows(slot)
                    for slot, post in zip(cand.slots, slot_layout.post_manip)
                    if post
                ]
                parts = [prim.swept.to(device).unsqueeze(0)]
                if pre:
                    parts.append(pool_rows(spec.spheres, held_op, torch.cat(pre)))
                if successor:
                    rows = torch.cat(successor)
                    parts.append(pool_rows(spec.spheres, successor_held, rows))
                if len(parts) > 1:
                    swept = reduce_swept_blocks(
                        parts, config.swept_voxel, config.swept_max_spheres
                    )
                else:
                    swept = parts[0][0]
                swept_cache[key] = swept
            candidate_sources.append(("swept", len(swept_sets)))
            swept_sets.append(swept)

    return SpherePlan(
        candidate_sources=candidate_sources,
        tick_rows=torch.stack(tick_rows) if tick_rows else None,
        swept=pad_sphere_sets(swept_sets) if swept_sets else None,
    )


def plan_assembly(roadmap, candidates: list[Candidate], plan: SpherePlan) -> RoundAssembly:
    """Return prebuilt-table gather inputs for one cached sphere plan."""
    num_edges = roadmap.num_edges
    tick_cands: list[int] = []
    swept_cands: list[int] = []
    rows: list[list[int]] = []
    for position, (kind, _) in enumerate(plan.candidate_sources):
        if kind == "tick":
            tick_cands.append(position)
            rows.append(
                [
                    slot.edge if isinstance(slot, Edge) else num_edges + slot.node
                    for slot in candidates[position].slots
                ]
            )
        else:
            swept_cands.append(position)
    return RoundAssembly(
        plan_id=id(plan),
        count=len(plan.candidate_sources),
        tick_cands=np.asarray(tick_cands, dtype=np.int64),
        tick_ids=(
            np.asarray(rows, dtype=np.int64)
            if rows
            else np.zeros((0, 0), dtype=np.int64)
        ),
        swept_cands=np.asarray(swept_cands, dtype=np.int64),
        swept=plan.swept,
    )


def gather_plan_spheres(
    spec: AgentSpec, plan: SpherePlan, held_op: Optional[int]
) -> AgentRoundSpheres:
    """Gather one plan's per-tick collision spheres."""
    per_tick = None
    if plan.tick_rows is not None:
        if plan.tick_rows.device != spec.spheres.device:
            plan.tick_rows = plan.tick_rows.to(spec.spheres.device)
        per_tick = pool_rows(spec.spheres, held_op, plan.tick_rows)
    return AgentRoundSpheres(
        candidate_sources=plan.candidate_sources,
        per_tick=per_tick,
        swept=plan.swept,
    )
