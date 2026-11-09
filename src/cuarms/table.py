# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Collision tables between robots' candidates in one search round.

For each pair of robots, the table records which pairs of their candidates collide. Travel
is compared tick by tick, and a manipulation as the volume it sweeps over the round.
Bounding spheres rule out most pairs cheaply; only the rest get the exact sphere check.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np
import torch

from cuarms.config import TableConfig
from cuarms.overlap import (
    gate_pairs,
    overlap_aligned_pairs,
    overlap_any,
    overlap_pairs,
)
from cuarms.profiling import phase
from cuarms.problem import EdgeGeometryBlock
from cuarms.spheres import cluster_bounds, row_bounds

if TYPE_CHECKING:
    from cuarms.problem import SphereSource

# Candidate-pair count above which the dense table is cheaper than the gate (profiled).
_GATE_DENSE_CUTOFF = 200_000

if TYPE_CHECKING:
    from cuarms.candidates import ExchangeMark


@dataclass
class AgentRoundSpheres:
    """Collision geometry for one agent's ordered round candidates."""

    # Candidate index -> ("tick" or "swept", source row).
    candidate_sources: list[tuple[str, int]]
    per_tick: Optional[torch.Tensor]
    swept: Optional[torch.Tensor]

    @property
    def count(self) -> int:
        return len(self.candidate_sources)

    def flat_per_tick(self) -> torch.Tensor:
        """Flatten each candidate's tick spheres into one set."""
        kt, ticks, spheres, _ = self.per_tick.shape
        return self.per_tick.reshape(kt, ticks * spheres, 4)


def _pairwise_overlap(a: torch.Tensor, b: torch.Tensor, margin: float) -> torch.Tensor:
    """Return all-pairs set-overlap verdicts."""
    return overlap_any(a.unsqueeze(1), b.unsqueeze(1), margin)


def _install_hit_pieces(
    blocked: np.ndarray,
    index: list[dict[str, tuple[np.ndarray, np.ndarray]]],
    pieces: list[tuple[int, int, str, str, torch.Tensor]],
) -> None:
    """Pack device verdicts, then route them into the CPU table."""
    if not pieces:
        return
    flats = [hits.reshape(-1) for *_, hits in pieces]
    packed = (flats[0] if len(flats) == 1 else torch.cat(flats)).cpu().numpy()
    offset = 0
    for i, j, kind_a, kind_b, hits in pieces:
        size = hits.numel()
        matrix = packed[offset : offset + size].reshape(tuple(hits.shape))
        cands_a, rows_a = index[i][kind_a]
        cands_b, rows_b = index[j][kind_b]
        selected = matrix[rows_a[:, None], rows_b[None, :]]
        blocked[i, j, cands_a[:, None], cands_b[None, :]] = selected
        offset += size
    blocked |= blocked.transpose(1, 0, 3, 2)


class CollisionTable:
    """Symmetric cross-agent candidate collision verdicts."""

    def __init__(self, counts: list[int]) -> None:
        self.counts = counts
        n = len(counts)
        width = max(counts) if counts else 0
        self.pair_pieces = 0
        self.exchange_clears = 0
        self.set_blocked(torch.from_numpy(np.zeros((n, n, width, width), dtype=bool)))

    def set_blocked(self, blocked: torch.Tensor) -> None:
        """Install the verdict tensor and its zero-copy NumPy view."""
        self._blocked = blocked
        self._np = blocked.numpy()

    @property
    def blocked(self) -> torch.Tensor:
        """An element-writable view of the stable verdict storage."""
        return self._blocked.detach()

    def __getstate__(self) -> dict[str, object]:
        """Serialize the tensor once; its NumPy alias is process-local."""
        state = self.__dict__.copy()
        state.pop("_np", None)
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore the zero-copy NumPy alias, including legacy table pickles."""
        state = state.copy()
        key = "_blocked" if "_blocked" in state else "blocked"
        try:
            blocked = state.pop(key)
        except KeyError as error:
            raise TypeError("collision table pickle has no verdict tensor") from error
        state.pop("_np", None)
        if not isinstance(blocked, torch.Tensor):
            raise TypeError("collision table verdicts must be a tensor")
        self.__dict__.update(state)
        self._blocked = blocked
        self._np = blocked.numpy()

    def collides(self, i: int, j: int, ci: int, cj: int) -> bool:
        return bool(self._np[i, j, ci, cj])

    def directional_masks(self, i: int, j: int) -> tuple[int, ...]:
        """For each j candidate, pack compatible i candidates into an integer."""
        clear = ~self._np[i, j, : self.counts[i], : self.counts[j]].T
        packed = np.packbits(clear, axis=1, bitorder="little")
        return tuple(int.from_bytes(row.tobytes(), "little") for row in packed)

    def any_against(self, i: int, j: int, ci: int) -> bool:
        """Return whether one candidate conflicts with any of another agent's."""
        return bool(self._np[i, j, ci, : self.counts[j]].any())


def apply_exchange_exemption(
    table: CollisionTable, marks: list[Optional[list[Optional[ExchangeMark]]]]
) -> None:
    """Post-verdict clear for the handover exchange handshake: blocked[i, j, ca, cb]
    and blocked[j, i, cb, ca] := False exactly where the candidates' marks are
    MUTUAL — cb's own op in ca's exchange set AND ca's own op in cb's. No-op when
    every agent's marks are None (the fast path every existing domain takes)."""
    if all(agent_marks is None for agent_marks in marks):
        return
    marked = [
        []
        if agent_marks is None
        else [(cand, mark) for cand, mark in enumerate(agent_marks) if mark is not None]
        for agent_marks in marks
    ]
    blocked = table._np
    for i, marked_i in enumerate(marked):
        for j in range(i + 1, len(marked)):
            for ca, (own_a, exchange_a) in marked_i:
                for cb, (own_b, exchange_b) in marked[j]:
                    if own_b in exchange_a and own_a in exchange_b:
                        blocked[i, j, ca, cb] = False
                        blocked[j, i, cb, ca] = False
                        table.exchange_clears += 1


def build_table(rounds: list[AgentRoundSpheres], config: TableConfig) -> CollisionTable:
    """Compute round collisions on device and assemble their CPU table."""
    table = CollisionTable([r.count for r in rounds])
    if table.blocked.numel() == 0:
        return table
    index: list[dict[str, tuple[np.ndarray, np.ndarray]]] = []
    for r in rounds:
        by_kind: dict[str, tuple[list[int], list[int]]] = {"tick": ([], []), "swept": ([], [])}
        for cand, (kind, row) in enumerate(r.candidate_sources):
            by_kind[kind][0].append(cand)
            by_kind[kind][1].append(row)
        index.append(
            {
                kind: (
                    np.asarray(cands, dtype=np.intp),
                    np.asarray(rows, dtype=np.intp),
                )
                for kind, (cands, rows) in by_kind.items()
            }
        )
    all_pieces: list[tuple[int, int, str, str, torch.Tensor]] = []
    for i in range(len(rounds)):
        for j in range(i + 1, len(rounds)):
            a, b = rounds[i], rounds[j]
            pieces = []
            if a.per_tick is not None and b.per_tick is not None:
                pieces.append(
                    ("tick", "tick", overlap_any(a.per_tick, b.per_tick, config.margin))
                )
            if a.per_tick is not None and b.swept is not None:
                pieces.append(
                    ("tick", "swept", _pairwise_overlap(a.flat_per_tick(), b.swept, config.margin))
                )
            if a.swept is not None and b.per_tick is not None:
                pieces.append(
                    ("swept", "tick", _pairwise_overlap(a.swept, b.flat_per_tick(), config.margin))
                )
            if a.swept is not None and b.swept is not None:
                pieces.append(
                    ("swept", "swept", _pairwise_overlap(a.swept, b.swept, config.margin))
                )
            table.pair_pieces += len(pieces)
            for kind_a, kind_b, hits in pieces:
                all_pieces.append((i, j, kind_a, kind_b, hits))
    blocked = table._np
    _install_hit_pieces(blocked, index, all_pieces)
    return table


@dataclass
class RoundAssembly:
    """Cached-plan inputs used to assemble one prebuilt round table."""

    plan_id: int
    count: int
    tick_cands: np.ndarray  # int64 [Kt] candidate positions
    tick_ids: np.ndarray  # int64 [Kt, H] unified slot ids
    swept_cands: np.ndarray  # int64 [Ks] candidate positions
    swept: Optional[torch.Tensor]  # [Ks, Sw, 4] device — plan.swept


def _slot_verdicts_dense(
    edges_i: torch.Tensor,
    nodes_i: torch.Tensor,
    edges_j: torch.Tensor,
    nodes_j: torch.Tensor,
    margin: float,
    *, reverse_i: bool = False, reverse_j: bool = False,
) -> torch.Tensor:
    """Dense reference over combined edge-then-node slot rows."""
    ei, ticks, si = edges_i.shape[0], edges_i.shape[1], edges_i.shape[2]
    ej, sj = edges_j.shape[0], edges_j.shape[2]
    flat_i = edges_i.reshape(ei, 1, ticks * si, 4)
    flat_j = edges_j.reshape(ej, 1, ticks * sj, 4)
    ee = overlap_any(edges_i, edges_j, margin, reverse_a=reverse_i, reverse_b=reverse_j)
    # Put the long flattened edge row on the vectorized operand; returning
    # the transpose preserves the edge-node slot order without a copy.
    en = overlap_any(nodes_j.unsqueeze(1), flat_i, margin).T
    ne = overlap_any(nodes_i.unsqueeze(1), flat_j, margin)
    nn = overlap_any(nodes_i.unsqueeze(1), nodes_j.unsqueeze(1), margin)
    return torch.cat([torch.cat([ee, en], dim=1), torch.cat([ne, nn], dim=1)], dim=0)


def _slot_gate_rows(edges: tuple[torch.Tensor, ...], nodes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Conservative bounds/clusters in combined edge-then-node slot order."""
    rows = [edge.flatten(1, 2) for edge in edges]
    rows.append(nodes)
    bounds = torch.cat([row_bounds(row) for row in rows])
    clusters = torch.cat([cluster_bounds(row) for row in rows])
    return bounds, clusters


def _slot_parts(edges, nodes):
    offset = 0
    for block in edges:
        if block.spheres.shape[0]:
            yield offset, block.spheres, nodes[:0], block.reverse
            offset += block.spheres.shape[0]
    if nodes.shape[0]:
        yield offset, edges[0].spheres[:0], nodes, False


def _slot_count(edges, nodes):
    return sum(block.spheres.shape[0] for block in edges) + nodes.shape[0]


def _slot_verdicts_blocks(edges_i, nodes_i, edges_j, nodes_j, margin, keys=None):
    """Blockwise exact predicates; concatenate verdicts, never base FK geometry."""
    rows_i, rows_j = _slot_count(edges_i, nodes_i), _slot_count(edges_j, nodes_j)
    out = torch.zeros(rows_i, rows_j, dtype=torch.bool, device=nodes_i.device)
    if keys is not None:
        r, u = keys // rows_j, keys % rows_j
    for first_i, edge_i, node_i, reverse_i in _slot_parts(edges_i, nodes_i):
        ni = edge_i.shape[0] + node_i.shape[0]
        for first_j, edge_j, node_j, reverse_j in _slot_parts(edges_j, nodes_j):
            nj = edge_j.shape[0] + node_j.shape[0]
            if keys is None:
                block = _slot_verdicts_dense(edge_i, node_i, edge_j, node_j, margin,
                                            reverse_i=reverse_i, reverse_j=reverse_j)
            else:
                selected = (r >= first_i) & (r < first_i + ni) & (u >= first_j) & (u < first_j + nj)
                local = (r[selected] - first_i) * nj + u[selected] - first_j
                block = _slot_verdicts_gated(edge_i, node_i, edge_j, node_j, margin, local,
                                            reverse_i=reverse_i, reverse_j=reverse_j)
            out[first_i:first_i + ni, first_j:first_j + nj] = block
    return out


def _slot_verdicts_gated(
    edges_i: torch.Tensor,
    nodes_i: torch.Tensor,
    edges_j: torch.Tensor,
    nodes_j: torch.Tensor,
    margin: float,
    keys: Optional[torch.Tensor] = None,
    *, reverse_i: bool = False, reverse_j: bool = False,
) -> torch.Tensor:
    """Evaluate exact slot predicates only at conservative gate survivors."""
    if keys is None:
        gate_i = _slot_gate_rows((edges_i,), nodes_i)
        gate_j = _slot_gate_rows((edges_j,), nodes_j)
        keys = gate_pairs(gate_i[0], gate_j[0], gate_i[1], gate_j[1], margin)
    ei, ticks, si = edges_i.shape[0], edges_i.shape[1], edges_i.shape[2]
    ej, sj = edges_j.shape[0], edges_j.shape[2]
    flat_i = edges_i.reshape(ei, ticks * si, 4)
    flat_j = edges_j.reshape(ej, ticks * sj, 4)
    rows_j = ej + nodes_j.shape[0]
    r, u = keys // rows_j, keys % rows_j
    blocks = (
        (overlap_aligned_pairs, edges_i, edges_j, (r < ei) & (u < ej), 0, 0),
        (overlap_pairs, flat_i, nodes_j, (r < ei) & (u >= ej), 0, ej),
        (overlap_pairs, nodes_i, flat_j, (r >= ei) & (u < ej), ei, 0),
        (overlap_pairs, nodes_i, nodes_j, (r >= ei) & (u >= ej), ei, ej),
    )
    out = torch.zeros(
        ei + nodes_i.shape[0], rows_j, dtype=torch.bool, device=edges_i.device
    )
    for kernel, a, b, mask, r0, u0 in blocks:
        direction = dict(reverse_a=reverse_i, reverse_b=reverse_j) if kernel is overlap_aligned_pairs else {}
        hit = kernel(a, b, r[mask] - r0, u[mask] - u0, margin, **direction)
        out.view(-1)[keys[mask][hit]] = True
    return out


@dataclass
class _PrebuiltSlotStore:
    """Serial store for one rebuilt problem's static slot products."""

    sources: tuple[SphereSource, ...]
    config: TableConfig
    pools: dict[tuple, tuple[tuple[EdgeGeometryBlock, ...], torch.Tensor]]
    gates: dict[tuple, tuple[torch.Tensor, torch.Tensor]]
    tables: dict[tuple, np.ndarray]

    @classmethod
    def prepare(cls, agents: list, config: TableConfig) -> "_PrebuiltSlotStore":
        return cls(
            tuple(spec.spheres for spec in agents), config, {}, {}, {}
        )


class PrebuiltTables:
    """Problem-wide collision verdict cache for prebuilt round tables.

    Slot verdicts cover travel and waits. Swept verdicts are added lazily as
    plans appear, and assemble() gathers them into a CollisionTable.
    """

    def __init__(
        self,
        agents: list,
        config: TableConfig,
        slots: Optional[_PrebuiltSlotStore] = None,
    ) -> None:
        self.config = config
        sources = tuple(spec.spheres for spec in agents)
        if slots is None:
            slots = _PrebuiltSlotStore.prepare(agents, config)
        if config != slots.config or len(sources) != len(slots.sources) or any(
            source is not prepared for source, prepared in zip(sources, slots.sources)
        ):
            raise ValueError("prebuilt slot store does not own these agents/config")
        self._slots = slots
        self._pools = slots.pools
        self._gates = slots.gates
        self._slot_tables = slots.tables
        # Plan-dependent entries remain solve-local.
        self._swept_rows: dict[tuple, np.ndarray] = {}  # (plan_id, other, held_other)
        self._pairs: dict[tuple, tuple[np.ndarray, int]] = {}
        # Cumulative over gated slot-table cache misses.
        self.gate_domain = 0
        self.gate_survivors = 0
        self.gate_hits = 0
        self.dense_fallbacks = 0

    def _pool(self, agent: int, held: Optional[int]) -> tuple[tuple[EdgeGeometryBlock, ...], torch.Tensor]:
        entry = self._pools.get((agent, held))
        if entry is None:
            source = self._slots.sources[agent]
            edges, nodes = source.edge_blocks, source.node_spheres
            if held is not None:
                combined = []
                for section, block in source.edge_chunks():
                    payload = source.held_edge[held][section]
                    if block.reverse:
                        payload = payload.flip(1)
                    combined.append(EdgeGeometryBlock(
                        torch.cat((block.spheres, payload), dim=2), block.tools, block.reverse,
                    ))
                edges = tuple(combined)
                nodes = torch.cat((nodes, source.held_node[held]), dim=1)
            entry = self._pools[(agent, held)] = (edges, nodes)
        return entry

    def _gate(self, agent: int, held: Optional[int]) -> tuple[torch.Tensor, torch.Tensor]:
        entry = self._gates.get((agent, held))
        if entry is None:
            edges, nodes = self._pool(agent, held)
            entry = self._gates[(agent, held)] = _slot_gate_rows(tuple(b.spheres for b in edges), nodes)
        return entry

    def _slot_table(self, i: int, j: int, held_i: Optional[int], held_j: Optional[int]) -> np.ndarray:
        key = (i, j, held_i, held_j)
        table = self._slot_tables.get(key)
        if table is None:
            with phase("table/prebuilt"):
                margin = self.config.margin
                edges_i, nodes_i = self._pool(i, held_i)
                edges_j, nodes_j = self._pool(j, held_j)
                domain = _slot_count(edges_i, nodes_i) * _slot_count(edges_j, nodes_j)
                verdicts = None
                if domain > _GATE_DENSE_CUTOFF:
                    gate_i, gate_j = self._gate(i, held_i), self._gate(j, held_j)
                    keys = gate_pairs(gate_i[0], gate_j[0], gate_i[1], gate_j[1], margin)
                    self.gate_domain += domain
                    self.gate_survivors += keys.shape[0]
                    if 2 * keys.shape[0] >= domain:
                        self.dense_fallbacks += 1
                    else:
                        verdicts = _slot_verdicts_blocks(
                            edges_i, nodes_i, edges_j, nodes_j, margin, keys
                        )
                if verdicts is None:
                    table = _slot_verdicts_blocks(
                        edges_i, nodes_i, edges_j, nodes_j, margin
                    ).cpu().numpy()
                else:
                    table = verdicts.cpu().numpy()  # the ONE bulk transfer per miss
                if domain > _GATE_DENSE_CUTOFF:
                    self.gate_hits += int(table.sum())
                table.flags.writeable = False
            self._slot_tables[key] = table
        return table

    def _swept_vs_slots(self, assembly: RoundAssembly, other: int, held_other: Optional[int]) -> np.ndarray:
        """Return one plan's swept-versus-slot verdicts."""
        key = (assembly.plan_id, other, held_other)
        rows = self._swept_rows.get(key)
        if rows is None:
            with phase("table/prebuilt"):
                margin = self.config.margin
                edges_o, nodes_o = self._pool(other, held_other)
                swept = assembly.swept.unsqueeze(1)  # [Ks, 1, Sw, 4]
                ve = [overlap_any(swept, block.spheres.flatten(1, 2).unsqueeze(1), margin)
                      for block in edges_o]
                vn = overlap_any(swept, nodes_o.unsqueeze(1), margin)  # [Ks, Vo]
                rows = torch.cat([*ve, vn], dim=1).cpu().numpy()
            self._swept_rows[key] = rows
        return rows

    def _pair(
        self,
        i: int,
        j: int,
        a: RoundAssembly,
        b: RoundAssembly,
        held_i: Optional[int],
        held_j: Optional[int],
    ) -> tuple[np.ndarray, int]:
        key = (i, j, a.plan_id, b.plan_id, held_i, held_j)
        entry = self._pairs.get(key)
        if entry is None:
            matrix = np.zeros((a.count, b.count), dtype=bool)
            pieces = 0
            kt_i, kt_j = a.tick_cands.shape[0], b.tick_cands.shape[0]
            ks_i, ks_j = a.swept_cands.shape[0], b.swept_cands.shape[0]
            if kt_i and kt_j:
                tt = self._slot_table(i, j, held_i, held_j)
                hits = tt[a.tick_ids[:, None, :], b.tick_ids[None, :, :]].any(axis=-1)
                matrix[np.ix_(a.tick_cands, b.tick_cands)] = hits
                pieces += 1
            if kt_i and ks_j:
                rows = self._swept_vs_slots(b, i, held_i)  # [Ks_j, Ei + Vi]
                hits = (
                    rows[:, a.tick_ids.reshape(-1)]
                    .reshape(ks_j, kt_i, -1)
                    .any(axis=-1)
                )
                matrix[np.ix_(a.tick_cands, b.swept_cands)] = hits.T
                pieces += 1
            if ks_i and kt_j:
                rows = self._swept_vs_slots(a, j, held_j)  # [Ks_i, Ej + Vj]
                hits = (
                    rows[:, b.tick_ids.reshape(-1)]
                    .reshape(ks_i, kt_j, -1)
                    .any(axis=-1)
                )
                matrix[np.ix_(a.swept_cands, b.tick_cands)] = hits
                pieces += 1
            if ks_i and ks_j:
                with phase("table/prebuilt"):
                    ss = _pairwise_overlap(a.swept, b.swept, self.config.margin).cpu()
                matrix[np.ix_(a.swept_cands, b.swept_cands)] = ss.numpy()
                pieces += 1
            entry = self._pairs[key] = (matrix, pieces)
        return entry

    def assemble(self, assemblies: list[RoundAssembly], helds: list[Optional[int]]) -> CollisionTable:
        """Assemble one round's table from cached pair matrices."""
        table = CollisionTable([a.count for a in assemblies])
        if table.blocked.numel() == 0:
            return table
        blocked = table.blocked.numpy()
        for i in range(len(assemblies)):
            for j in range(i + 1, len(assemblies)):
                matrix, pieces = self._pair(
                    i, j, assemblies[i], assemblies[j], helds[i], helds[j]
                )
                table.pair_pieces += pieces
                blocked[i, j, : matrix.shape[0], : matrix.shape[1]] = matrix
        blocked |= blocked.transpose(1, 0, 3, 2)
        return table
