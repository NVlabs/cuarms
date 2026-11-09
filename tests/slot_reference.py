# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Pinned legacy reference: slot-by-slot tick realization of one committed
candidate, moved here verbatim from cuarms.solve when segments.flatten_rounds +
assemble_segments became the production path (no src code imports it). The
slot tests keep it as the independent oracle the segment pipeline must match
tick for tick."""
import torch

from cuarms.candidates import Candidate, Edge, SlotLayout, Wait
from cuarms.problem import Problem


def _slot_tick_configs(
    problem: Problem, agent: int, cand: Candidate, layout: SlotLayout, start_node: int
) -> torch.Tensor:
    """[ticks, dof] cpu configs realized by one committed candidate's slots:
    edge ticks / node stills / manip trace + hold-padding, per the layout."""
    roadmap = problem.agents[agent].roadmap
    ticks = roadmap.ticks_per_edge
    chunks = []
    node = start_node
    for slot, (start, end) in zip(cand.slots, layout.slot_ranges):
        if isinstance(slot, Wait):
            chunks.append(roadmap.nodes[node].unsqueeze(0).expand(ticks, -1))
        elif isinstance(slot, Edge):
            assert int(roadmap.edge_from[slot.edge]) == node, "slot chain broken"
            chunks.append(roadmap.edge_ticks[slot.edge])
            node = int(roadmap.edge_to[slot.edge])
        else:
            prim = slot.prim
            assert node == prim.entry_node, "manipulation off its entry node"
            chunks.append(prim.q_trace)
            pad = end - start - prim.ticks
            if pad:
                chunks.append(prim.q_trace[-1:].expand(pad, -1))
            node = prim.exit_node
    if not chunks:
        return torch.zeros((0, roadmap.dof))
    return torch.cat(chunks, dim=0)
