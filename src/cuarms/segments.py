# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Per-robot plans as segment sequences (moves, holds, manipulations) on one shared tick axis.

The search's rounds flatten into per-robot segment lists (`flatten_rounds`), and
`assemble_segments` turns them into the TickPlan: joint paths, time floors, and grasp and
release events. Refinement edits segments and reassembles, so every TickPlan is produced the
same way.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Union

import torch

from cuarms.candidates import Edge, Wait, realize
from cuarms.problem import Event, Problem, ManipPrimitive
from cuarms.retime import TickPlan, TimeFloor


@dataclass(eq=False)
class Hold:
    """Still at ``config`` for ``ticks`` ticks; ``node`` is roadmap provenance
    when the config is a roadmap node. Off-roadmap holds (after a Free splice)
    have node None and carry their own sphere set for certification."""

    config: torch.Tensor  # [dof] cpu
    ticks: int
    node: Optional[int] = None
    spheres: Optional[torch.Tensor] = None  # [S, 4] device; off-roadmap only


@dataclass(eq=False)
class ManipSeg:
    """One primitive's trace plus ``pad`` still-at-exit ticks."""

    prim: ManipPrimitive
    pad: int = 0

    @property
    def ticks(self) -> int:
        return self.prim.ticks + self.pad


@dataclass(eq=False)
class Free:
    """Off-roadmap motion given by explicit tick configs."""

    q_ticks: torch.Tensor  # [T, dof] cpu
    # [T, S, 4] device — set by the proposing move's FK batch; consumed
    # when plan geometry is rebuilt.
    spheres: Optional[torch.Tensor] = None

    @property
    def ticks(self) -> int:
        return int(self.q_ticks.shape[0])


Segment = Union[Edge, Hold, ManipSeg, Free]


def segment_ticks(segment: Segment, ticks_per_edge: int) -> int:
    if isinstance(segment, Edge):
        return ticks_per_edge
    return segment.ticks


def segment_configs(segment: Segment, spec) -> torch.Tensor:
    """[T, dof] cpu tick configs realized by one segment of spec's robot."""
    if isinstance(segment, Edge):
        return spec.roadmap.edge_samples(segment.edge)
    if isinstance(segment, Hold):
        return segment.config.unsqueeze(0).expand(segment.ticks, -1)
    if isinstance(segment, ManipSeg):
        trace = segment.prim.trace_of(spec.agent)
        if segment.pad == 0:
            return trace
        return torch.cat([trace, trace[-1:].expand(segment.pad, -1)], dim=0)
    return segment.q_ticks


def sequence_boundaries(problem: Problem, robot: int, sequence: list[Segment]) -> list[int]:
    """Cumulative tick offsets of each segment (len = len(sequence) + 1);
    zip(sequence, bounds, bounds[1:]) walks segments with their global
    [first, last) tick ranges."""
    ticks_per_edge = problem.agents[robot].roadmap.ticks_per_edge
    out = [0]
    for segment in sequence:
        out.append(out[-1] + segment_ticks(segment, ticks_per_edge))
    return out


def segment_end_node(segment: Segment, spec) -> Optional[int]:
    """The roadmap node a segment ends on (None = off-roadmap)."""
    if isinstance(segment, Edge):
        return int(spec.roadmap.edge_to[segment.edge])
    if isinstance(segment, Hold):
        return segment.node
    if isinstance(segment, ManipSeg):
        return segment.prim.exit_of(spec.agent)
    return None


def manip_floor(at: int, width: int, seconds: float,
                paced: bool = False) -> TimeFloor:
    """The min_duration floor for a manip segment occupying ticks
    [at, at + width): segment indices [at, at + width - 2]; a 1-tick
    segment stretches the arriving segment instead — always as a dwell,
    since pacing there would rescale the arriving motion's own edge.
    ``paced`` = the primitive's deficit distribution (see TimeFloor)."""
    first, last = at, at + width - 2
    if first > last:
        first = last = first - 1
        paced = False
    return TimeFloor(first, last, seconds, paced)


def _append_hold(sequence: list[Segment], config: torch.Tensor, ticks: int, node: Optional[int]) -> None:
    """Append still ticks, merging into a trailing Hold at the same config."""
    if ticks <= 0:
        return
    last = sequence[-1] if sequence else None
    if isinstance(last, Hold) and (
        (last.node is not None and last.node == node) or torch.equal(last.config, config)
    ):
        last.ticks += ticks
        return
    sequence.append(Hold(config=config, ticks=ticks, node=node))


def stage_index(problem: Problem, agent: int, prim: ManipPrimitive) -> int:
    return next(
        s for s, stage in enumerate(problem.agents[agent].stages) if prim in stage.manips
    )


def flatten_rounds(
    problem: Problem, rounds: list, starts: tuple[int, ...],
) -> tuple[list[list[Segment]], int, dict[tuple[int, int], int]]:
    """Committed rounds -> (per-robot sequences, stretched_rounds,
    stage_completion_rounds).

    Reproduces assemble()'s tick frame exactly: each round spans the fixed
    budget (or the stretch length), shorter candidates pad at their final
    config, and post-manip stillness folds into ManipSeg.pad so floors match
    the solver's round-local rule bit for bit.
    """
    horizon = problem.config.search.horizon
    ticks_per_edge = problem.agents[0].roadmap.ticks_per_edge
    budget = horizon * ticks_per_edge
    sequences: list[list[Segment]] = []
    for agent in range(problem.num_agents):
        roadmap = problem.agents[agent].roadmap
        seed = Hold(config=roadmap.nodes[starts[agent]], ticks=1, node=starts[agent])
        sequences.append([seed])
    completion_rounds: dict[tuple[int, int], int] = {}
    stretched = 0
    current = list(starts)
    for round_idx, chosen in enumerate(rounds):
        layouts = [
            realize(cand.slots, ticks_per_edge, horizon) for cand in chosen
        ]
        length = max(budget, max(layout.ticks for layout in layouts))
        if length > budget:
            stretched += 1
        for agent, (cand, layout) in enumerate(zip(chosen, layouts)):
            roadmap = problem.agents[agent].roadmap
            sequence = sequences[agent]
            node = current[agent]
            manip_seg: Optional[ManipSeg] = None  # last manip, while still trailing
            for slot, (start, end) in zip(cand.slots, layout.slot_ranges):
                if isinstance(slot, Wait):
                    if manip_seg is not None:
                        manip_seg.pad += end - start  # post-manip stillness
                    else:
                        _append_hold(sequence, roadmap.nodes[node], end - start, node)
                elif isinstance(slot, Edge):
                    assert int(roadmap.edge_from[slot.edge]) == node, "slot chain broken"
                    manip_seg = None
                    sequence.append(slot)
                    node = int(roadmap.edge_to[slot.edge])
                else:
                    prim = slot.prim
                    assert node == prim.entry_of(agent), "manipulation off its entry node"
                    manip_seg = ManipSeg(prim, pad=(end - start) - prim.ticks)
                    sequence.append(manip_seg)
                    node = prim.exit_of(agent)
                    completion_rounds[(agent, stage_index(problem, agent, prim))] = round_idx
            # Round padding: stillness at the final config. When the manip's
            # stillness ran to the candidate's end, the padding continues it
            # (assemble()'s stretched-round floor extension).
            pad = length - layout.ticks
            if manip_seg is not None:
                manip_seg.pad += pad
            else:
                _append_hold(sequence, roadmap.nodes[node], pad, node)
            current[agent] = cand.end_node
    return sequences, stretched, completion_rounds


def assemble_segments(
    problem: Problem,
    sequences: list[list[Segment]],
    stage_completion_rounds: Optional[dict[tuple[int, int], int]] = None,
) -> TickPlan:
    """Materialize sequences into the lockstep tick frame — the sole producer
    of TickPlan. Floors span exactly their ManipSeg (trace + pad); completion
    ticks are each ManipSeg's last tick (dwell included). Coupled participants
    share one span; their events fire once and are attributed to the leader."""
    ticks_per_edge = problem.agents[0].roadmap.ticks_per_edge
    paths: list[torch.Tensor] = []
    events: list[tuple[int, int, Event]] = []
    floors: list[tuple[int, TimeFloor]] = []  # (agent, floor) for deterministic order
    completion_ticks: dict[tuple[int, int], int] = {}
    coupled_spans: dict[ManipPrimitive, dict[int, tuple[int, int]]] = {}
    totals = set()
    for agent, sequence in enumerate(sequences):
        spec = problem.agents[agent]
        chunks: list[torch.Tensor] = []
        at = 0
        for segment in sequence:
            width = segment_ticks(segment, ticks_per_edge)
            chunks.append(segment_configs(segment, spec))
            if isinstance(segment, ManipSeg):
                prim = segment.prim
                if agent == prim.agent:  # events once, leader-attributed
                    for event in prim.events:
                        events.append((at + event.tick, agent, event))
                if prim.min_duration > 0.0 and agent == prim.agent:
                    floors.append((agent, manip_floor(at, width, prim.min_duration,
                                                      prim.paced)))
                stage = stage_index(problem, agent, prim)
                completion_ticks[(agent, stage)] = at + width - 1
                if len(prim.participants) > 1:
                    coupled_spans.setdefault(prim, {})[agent] = (at, at + width)
            at += width
        totals.add(at)
        paths.append(torch.cat(chunks, dim=0))
    assert len(totals) == 1, f"sequences must share one tick count, got {totals}"
    for prim, spans in coupled_spans.items():
        assert set(spans) == set(prim.participants) and len(set(spans.values())) == 1, (
            f"desynchronized coupled span for op {prim.op}: {spans}"
        )
    floors.sort(key=lambda entry: (entry[1].first, entry[0]))
    return TickPlan(
        paths=paths,
        time_floors=tuple(floor for _, floor in floors),
        events=tuple(sorted(events, key=lambda entry: (entry[0], entry[1]))),
        stage_completion_rounds=stage_completion_rounds or {},
        stage_completion_ticks=completion_ticks,
    )
