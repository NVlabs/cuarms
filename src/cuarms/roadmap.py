# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Per-robot roadmaps: sampled configurations, KNN edges, shortest paths, and required-node repair.

Every edge is interpolated with the same number of ticks, so robots moving on different edges
stay tick-aligned and their collision checks line up. Required configurations (starts, goals,
action endpoints) are always nodes, and repair connects any that sampling left disconnected.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import cached_property
from itertools import accumulate
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from cuarms.config import RoadmapConfig
from cuarms.profiling import phase, phase_detail_enabled, record_detail

ValidityFn = Callable[[torch.Tensor], torch.Tensor]


@dataclass(frozen=True)
class EdgeSamples:
    """Interpolated samples of one edge, as read-only blocks shared with the roadmap.
    A block flagged reversed is read back to front, so reverse edges need no copy."""

    blocks: tuple[tuple[torch.Tensor, bool], ...]
    _ends: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self):
        assert isinstance(self.blocks, tuple) and self.blocks, "sample storage needs a block tuple"
        shape = self.blocks[0][0].shape[1:]
        assert len(shape) == 2 and shape[0] > 0
        for samples, reverse in self.blocks:
            assert samples.ndim == 3 and samples.shape[1:] == shape
            assert samples.device.type == "cpu" and samples.dtype == torch.float32
            assert isinstance(reverse, bool)
        object.__setattr__(self, "_ends", tuple(accumulate(len(q) for q, _ in self.blocks)))

    @property
    def shape(self):
        return (self._ends[-1], *self.blocks[0][0].shape[1:])

    def concatenate(self, other: EdgeSamples) -> EdgeSamples:
        return EdgeSamples(self.blocks + other.blocks)

    def section(self, start: int, stop: int) -> EdgeSamples:
        """Retain storage views for a contiguous range of directed edges."""
        assert 0 <= start <= stop <= self.shape[0]
        blocks = []
        first = 0
        for (samples, reverse), last in zip(self.blocks, self._ends):
            if max(start, first) < min(stop, last):
                blocks.append((samples[max(start - first, 0):stop - first], reverse))
            first = last
        return EdgeSamples(tuple(blocks) or ((self.blocks[0][0][:0], False),))

    def gather(self, edge_ids: int | slice | torch.Tensor) -> torch.Tensor:
        count = self.shape[0]
        if isinstance(edge_ids, int):
            edge = edge_ids + count if edge_ids < 0 else edge_ids
            if not 0 <= edge < count:
                raise IndexError("roadmap edge index out of range")
            block = bisect_right(self._ends, edge)
            samples, reverse = self.blocks[block]
            row = samples[edge - (self._ends[block - 1] if block else 0)]
            return row.flip(0) if reverse else row
        if isinstance(edge_ids, slice):
            start, stop, step = edge_ids.indices(count)
            if not range(start, stop, step):
                return self.blocks[0][0].new_empty(0, *self.shape[1:])
            edge_ids = torch.arange(start, stop, step, dtype=torch.long, device="cpu")
        if not isinstance(edge_ids, torch.Tensor) or edge_ids.dtype != torch.long:
            raise TypeError("edge indices must be integers, slices, or CPU long tensors")
        if edge_ids.ndim != 1 or edge_ids.device.type != "cpu":
            raise ValueError("edge index tensor must be one-dimensional and on CPU")
        indices = edge_ids.numpy()
        indices = np.where(indices < 0, indices + count, indices)
        if np.any((indices < 0) | (indices >= count)):
            raise IndexError("roadmap edge index out of range")
        block_ids = np.searchsorted(self._ends, indices, side="right")
        groups = np.unique(block_ids)
        result = None
        if len(groups) != 1:
            result = self.blocks[0][0].new_empty(len(indices), *self.shape[1:])
        for block in groups:
            positions = np.flatnonzero(block_ids == block)
            offset = self._ends[block - 1] if block else 0
            samples, reverse = self.blocks[block]
            rows = samples[torch.from_numpy(indices[positions] - offset)]
            rows = rows.flip(1) if reverse else rows
            if len(groups) == 1:
                return rows
            result[torch.from_numpy(positions)] = rows
        return result


@dataclass(frozen=True)
class RoadmapIndex:
    """A roadmap's edge index: each directed edge's reverse, and the edges grouped by source
    node (CSR, each row in edge-id order)."""

    reverse_edge: torch.Tensor  # [E] long
    csr_edge_ids: np.ndarray  # [E] int64
    csr_indptr: np.ndarray  # [N + 1] int64


class Roadmap:
    """CPU roadmap nodes, directed edges, and per-edge tick samples."""

    def __init__(
        self,
        nodes: torch.Tensor,
        edge_from: torch.Tensor,
        edge_to: torch.Tensor,
        edge_ticks: torch.Tensor | EdgeSamples,
        *,
        sampling_config: Optional[RoadmapConfig] = None,
        index: Optional[RoadmapIndex] = None,
    ) -> None:
        """`index`: these edges' index when the caller derived it from one already validated
        (augment_roadmap); by default it is computed and the edges are checked for duplicate
        and one-way pairs."""
        self.nodes = nodes.cpu().to(torch.float32)
        self.edge_from = edge_from.cpu().to(torch.long).contiguous()
        self.edge_to = edge_to.cpu().to(torch.long).contiguous()
        self.sample_blocks = edge_ticks if isinstance(edge_ticks, EdgeSamples) else EdgeSamples(
            ((edge_ticks.cpu().to(torch.float32), False),)
        )
        self.sampling_config = sampling_config
        with phase("roadmap/index/validate"):
            assert self.edge_from.shape == self.edge_to.shape == self.sample_blocks.shape[:1]
            assert self.sample_blocks.shape[2] == self.dof
            assert not self.num_edges or (
                int(torch.minimum(self.edge_from.min(), self.edge_to.min())) >= 0
                and int(torch.maximum(self.edge_from.max(), self.edge_to.max())) < self.num_nodes
            ), "roadmap edge endpoint is outside the node array"
        if index is None:
            index = self._index()
        assert index.reverse_edge.shape == (self.num_edges,) and index.csr_indptr.shape == (self.num_nodes + 1,)
        self.reverse_edge = index.reverse_edge
        edge_ids = torch.arange(self.num_edges)
        self.undirected_edge_ids = edge_ids[edge_ids < self.reverse_edge]
        self._csr_edge_ids = index.csr_edge_ids
        self._csr_to = self.edge_to.numpy()[self._csr_edge_ids]
        self._csr_indptr = index.csr_indptr
        self._components: Optional[list[int]] = None

    def _index(self) -> RoadmapIndex:
        """Check the edges (no duplicate pair, every edge's reverse present) and index them."""
        with phase("roadmap/index/validate"):
            codes = self.edge_from.numpy() * self.num_nodes + self.edge_to.numpy()
            code_order = np.argsort(codes, kind="stable")
            sorted_codes = codes[code_order]
            assert not len(codes) or bool(np.all(sorted_codes[1:] != sorted_codes[:-1])), (
                "roadmap cannot contain duplicate directed node pairs"
            )
        with phase("roadmap/index/reverse"):
            reverse_codes = self.edge_to.numpy() * self.num_nodes + self.edge_from.numpy()
            reverse_positions = np.searchsorted(sorted_codes, reverse_codes)
            reverse_exists = reverse_positions < len(codes)
            reverse_exists[reverse_exists] &= (
                sorted_codes[reverse_positions[reverse_exists]]
                == reverse_codes[reverse_exists]
            )
            assert bool(reverse_exists.all()), (
                "every (u, v) edge needs its (v, u) reverse: dijkstra cost-to-go"
                " and components() require a symmetric graph"
            )
            reverse_edge = torch.from_numpy(code_order[reverse_positions].copy())
        with phase("roadmap/index/csr"):
            sources = self.edge_from.numpy()
            counts = np.bincount(sources, minlength=self.num_nodes)
            return RoadmapIndex(reverse_edge, np.argsort(sources, kind="stable"),
                                np.concatenate(([0], np.cumsum(counts))))

    @cached_property
    def out_edges(self) -> list[list[int]]:
        with phase("roadmap/index/python-rows"):
            edge_ids = self._csr_edge_ids.tolist()
            return [
                edge_ids[self._csr_indptr[node] : self._csr_indptr[node + 1]]
                for node in range(self.num_nodes)
            ]

    @property
    def num_nodes(self) -> int:
        return int(self.nodes.shape[0])

    @property
    def num_edges(self) -> int:
        return int(self.edge_from.shape[0])

    @property
    def ticks_per_edge(self) -> int:
        return int(self.sample_blocks.shape[1])

    def edge_samples(self, edge_ids: int | slice | torch.Tensor) -> torch.Tensor:
        return self.sample_blocks.gather(edge_ids)

    @property
    def edge_ticks(self) -> torch.Tensor:
        """Materialize all samples for diagnostics; planning uses edge_samples."""
        return self.edge_samples(slice(None))

    @property
    def dof(self) -> int:
        return int(self.nodes.shape[1])

    def dijkstra(self, sources: Sequence[int], edge_costs: torch.Tensor) -> torch.Tensor:
        """Return cost to the nearest source in this symmetric roadmap."""
        assert edge_costs.shape == (self.num_edges,)
        if not sources:
            return torch.full((self.num_nodes,), math.inf)
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra

        data = edge_costs.cpu().numpy()[self._csr_edge_ids].astype(np.float64)
        graph = csr_matrix(
            (data, self._csr_to, self._csr_indptr),
            shape=(self.num_nodes, self.num_nodes),
        )
        dist = dijkstra(
            graph,
            directed=True,
            indices=np.asarray(sources, dtype=np.int64),
            min_only=True,
        )
        return torch.from_numpy(np.asarray(dist)).to(torch.float32)

    def components(self) -> list[int]:
        """Connected-component label per node (graph is symmetric)."""
        if self._components is not None:
            return self._components
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import connected_components

        graph = csr_matrix(
            (
                np.ones(self.num_edges, dtype=np.bool_),
                self._csr_to,
                self._csr_indptr,
            ),
            shape=(self.num_nodes, self.num_nodes),
        )
        count, label = connected_components(graph, directed=False)
        minimum = np.full(count, self.num_nodes, dtype=np.int64)
        np.minimum.at(minimum, label, np.arange(self.num_nodes))
        self._components = minimum[label].tolist()
        return self._components

    def reachable(
        self, sources: Sequence[int], edge_enabled: torch.Tensor
    ) -> list[bool]:
        """Directed reachability through enabled edges."""
        enabled = edge_enabled.cpu().tolist()
        assert len(enabled) == self.num_edges
        targets = self.edge_to.tolist()
        reached = [False] * self.num_nodes
        stack = list(sources)
        for source in stack:
            reached[source] = True
        while stack:
            node = stack.pop()
            for edge_id in self.out_edges[node]:
                to = targets[edge_id]
                if enabled[edge_id] and not reached[to]:
                    reached[to] = True
                    stack.append(to)
        return reached


def edge_tick_samples_inclusive(
    q_from: torch.Tensor, q_to: torch.Tensor, ticks: int
) -> torch.Tensor:
    """Sample undirected edges inclusively so both directions share samples."""
    alphas = torch.arange(ticks + 1, dtype=torch.float32) / ticks
    out = q_from.unsqueeze(1) + alphas.view(1, -1, 1) * (q_to - q_from).unsqueeze(1)
    out[:, 0] = q_from
    out[:, -1] = q_to
    return out


def mirrored_edges(
    pair_from: torch.Tensor, pair_to: torch.Tensor,
    inclusive: torch.Tensor | tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, torch.Tensor, EdgeSamples]:
    """Register both directions without copying inclusive undirected samples."""
    edge_from = torch.cat([pair_from, pair_to])
    edge_to = torch.cat([pair_to, pair_from])
    blocks = (inclusive,) if isinstance(inclusive, torch.Tensor) else inclusive
    with phase("roadmap/mirror/register"):
        edge_ticks = EdgeSamples(
            tuple((q[:, 1:], False) for q in blocks)
            + tuple((q[:, :-1], True) for q in blocks)
        )
    return edge_from, edge_to, edge_ticks


def _knn_pairs(
    nodes: torch.Tensor, config: RoadmapConfig
) -> torch.Tensor:
    """Return unique undirected KNN pair codes."""
    distances = torch.cdist(nodes, nodes)
    distances.fill_diagonal_(math.inf)
    k = min(config.knn, nodes.shape[0] - 1)
    knn_distances, knn_ids = torch.topk(
        distances, k=k, largest=False, sorted=True
    )
    rows = torch.arange(nodes.shape[0]).unsqueeze(1).expand(-1, k).reshape(-1)
    cols = knn_ids.reshape(-1)
    keep = knn_distances.reshape(-1) <= config.max_edge_distance
    lo = torch.minimum(rows[keep], cols[keep])
    hi = torch.maximum(rows[keep], cols[keep])
    return torch.unique(lo * nodes.shape[0] + hi)


def build_roadmap(
    forced: torch.Tensor,
    samples: torch.Tensor,
    configs_valid: ValidityFn,
    config: RoadmapConfig,
) -> Roadmap:
    """Build a symmetric uniform-tick roadmap from forced nodes and samples.
    forced configurations become nodes 0..F-1 in order (callers address
    starts and stage anchors by these indices)."""
    forced = forced.cpu().to(torch.float32)
    samples = samples.cpu().to(torch.float32)
    if samples.shape[0]:
        with phase("roadmap/sample-validity"):
            valid = configs_valid(samples).cpu()
            samples = samples[valid]
    with phase("roadmap/knn"):
        nodes = torch.cat([forced, samples[: config.num_nodes]], dim=0)
        num_nodes = nodes.shape[0]
        pair_codes = _knn_pairs(nodes, config)
        lo = torch.div(pair_codes, num_nodes, rounding_mode="floor")
        hi = pair_codes % num_nodes

    # Reuse one inclusive sample sequence for both directions.
    ticks = config.ticks_per_edge
    with phase("roadmap/edge-sampling"):
        inclusive = edge_tick_samples_inclusive(
            nodes[lo], nodes[hi], ticks
        )
        flat = inclusive.reshape(-1, nodes.shape[1])
    with phase("roadmap/edge-validity"):
        valid = configs_valid(flat).cpu().reshape(-1, ticks + 1).all(dim=1)
    with phase("roadmap/assemble"):
        return Roadmap(
            nodes, *mirrored_edges(lo[valid], hi[valid], inclusive[valid])
        )


def build_roadmap_base(
    samples: torch.Tensor,
    configs_valid: ValidityFn,
    config: RoadmapConfig,
    *,
    edges_valid: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Roadmap:
    """Validate and certify the forced-node-independent roadmap catalog."""
    samples = samples.cpu().to(torch.float32)
    with phase("roadmap/sample-validity"):
        valid = configs_valid(samples).cpu()
        nodes = samples[valid][: config.num_nodes]
    if nodes.shape[0] < 2:
        raise ValueError("roadmap base needs at least two valid sampled nodes")

    with phase("roadmap/knn"):
        pair_codes = _knn_pairs(nodes, config)
        lo = torch.div(pair_codes, nodes.shape[0], rounding_mode="floor")
        hi = pair_codes % nodes.shape[0]

    ticks = config.ticks_per_edge
    with phase("roadmap/edge-sampling"):
        inclusive = edge_tick_samples_inclusive(nodes[lo], nodes[hi], ticks)
    with phase("roadmap/edge-validity"):
        pair_valid = (
            configs_valid(inclusive.reshape(-1, nodes.shape[1]))
            .cpu().reshape(-1, ticks + 1).all(dim=1)
            if edges_valid is None else edges_valid(inclusive).cpu()
        )
        assert pair_valid.shape == lo.shape and pair_valid.dtype == torch.bool
    return Roadmap(
        nodes, *mirrored_edges(lo[pair_valid], hi[pair_valid], inclusive[pair_valid]),
        sampling_config=config,
    )


def augment_roadmap(
    base: Roadmap,
    forced: torch.Tensor,
    configs_valid: ValidityFn,
    config: RoadmapConfig,
) -> Roadmap:
    """Append forced-to-base edges without changing the validated base graph."""
    fields = ("num_nodes", "knn", "max_edge_distance", "tick_step")
    if base.sampling_config is None or any(
        getattr(base.sampling_config, key) != getattr(config, key) for key in fields
    ):
        raise ValueError("roadmap base sampling configuration does not match")
    forced = forced.cpu().to(torch.float32)
    if not forced.shape[0]:
        raise ValueError("forced nodes must include the agent start")

    base_nodes = base.nodes
    forced_count = forced.shape[0]
    nodes = torch.cat([forced, base_nodes], dim=0)
    rows, cols, samples = attach_nodes(forced, base_nodes, configs_valid, config)
    pairs = base.num_edges // 2
    assert torch.equal(base.reverse_edge[:pairs], torch.arange(pairs, base.num_edges))
    with phase("roadmap/augment/concatenate"):
        forward = torch.cat((base.edge_from[:pairs] + forced_count, rows))
        target = torch.cat((base.edge_to[:pairs] + forced_count, cols + forced_count))
        blocks = (base.sample_blocks.section(0, pairs).blocks + ((samples[:, 1:], False),)
                  + base.sample_blocks.section(pairs, base.num_edges).blocks
                  + ((samples[:, :-1], True),))
        ticks = EdgeSamples(blocks)
    with phase("roadmap/augment/assemble"):
        rows, cols = rows.numpy(), cols.numpy()
        roadmap = Roadmap(nodes, torch.cat((forward, target)), torch.cat((target, forward)), ticks,
                          index=_augmented_index(base, forced_count, rows, cols))
        roadmap._components = _augmented_components(base.components(), forced_count, rows, cols)
        return roadmap


def _augmented_index(base: Roadmap, forced: int, rows: np.ndarray, cols: np.ndarray) -> RoadmapIndex:
    """augment_roadmap's index, from the base's: `forced` nodes go first, and the forced-to-base
    pairs (`rows`, `cols`) follow the base's pairs in each mirrored half. A base node's CSR row
    keeps its base edges (renumbered) and then takes its edges to forced nodes."""
    pairs, added = base.num_edges // 2, len(rows)
    half = pairs + added
    reverse_edge = torch.cat((torch.arange(half, 2 * half), torch.arange(half)))
    base_counts = np.diff(base._csr_indptr)
    counts = np.concatenate((np.bincount(rows, minlength=forced),
                             base_counts + np.bincount(cols, minlength=base.num_nodes)))
    indptr = np.concatenate(([0], np.cumsum(counts)))
    order = np.empty(2 * half, dtype=np.int64)
    order[:added] = pairs + np.argsort(rows, kind="stable")
    base_ids = base._csr_edge_ids
    shift = np.repeat(indptr[forced:-1] - base._csr_indptr[:-1], base_counts)
    order[np.arange(len(base_ids)) + shift] = np.where(base_ids < pairs, base_ids, base_ids + added)
    by_col = np.argsort(cols, kind="stable")
    sorted_cols = cols[by_col]
    rank = np.arange(added) - np.searchsorted(sorted_cols, sorted_cols)
    order[indptr[forced + sorted_cols] + base_counts[sorted_cols] + rank] = pairs + half + by_col
    return RoadmapIndex(reverse_edge, order, indptr)


def _augmented_components(base_labels: list[int], forced: int, rows: np.ndarray, cols: np.ndarray) -> list[int]:
    """components() of augment_roadmap's graph, from the base's: a forced node joins (and merges)
    the base components it attaches to, and the smallest forced id in a component labels it."""
    root = list(range(forced))

    def find(node: int) -> int:
        while root[node] != node:
            node = root[node]
        return node

    labels = np.asarray(base_labels)
    first = {}  # base component label -> the first forced node attached to it
    for node, label in zip(rows.tolist(), labels[cols].tolist()):
        a, b = find(node), find(first.setdefault(label, node))
        root[max(a, b)] = min(a, b)
    relabel = np.arange(len(labels)) + forced
    for label, node in first.items():
        relabel[label] = find(node)
    return [find(node) for node in range(forced)] + relabel[labels].tolist()


def attach_nodes(
    added: torch.Tensor, base: torch.Tensor, configs_valid: ValidityFn, config: RoadmapConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return validated added-to-base pairs and their inclusive samples."""
    with phase("roadmap/attach/knn"):
        distance, neighbors = torch.topk(
            torch.cdist(added, base), k=min(config.knn, len(base)), largest=False, sorted=True,
        )
        keep = distance <= config.max_edge_distance
        rows = torch.arange(len(added))[:, None].expand_as(neighbors)[keep]
        cols = neighbors[keep]
    samples = edge_tick_samples_inclusive(added[rows], base[cols], config.ticks_per_edge)
    with phase("roadmap/attach/validity"):
        valid = (configs_valid(samples.reshape(-1, added.shape[1])).cpu().reshape(
            len(rows), config.ticks_per_edge + 1,
        ).all(dim=1) if len(rows) else torch.empty(0, dtype=torch.bool))
    return rows[valid], cols[valid], samples[valid]


def connect_forced_tail(
    roadmap: Roadmap,
    base: int,
    configs_valid: ValidityFn,
    config: RoadmapConfig,
) -> Optional[Roadmap]:
    """Connect appended nodes to existing nodes, or return None on failure."""
    tail = list(range(base, roadmap.num_nodes))
    pf: list[int] = []
    pt: list[int] = []
    for v in tail:
        dist = (roadmap.nodes[:base] - roadmap.nodes[v]).norm(dim=1)
        near = dist.argsort()[: config.knn]
        near = near[dist[near] <= config.max_edge_distance]
        if near.numel() == 0:
            return None
        pf += [v] * near.numel()
        pt += near.tolist()
    pair_from = torch.tensor(pf, dtype=torch.long)
    pair_to = torch.tensor(pt, dtype=torch.long)
    inclusive = edge_tick_samples_inclusive(
        roadmap.nodes[pair_from], roadmap.nodes[pair_to], roadmap.ticks_per_edge
    )
    valid = configs_valid(inclusive.reshape(-1, roadmap.dof)).cpu()
    valid = valid.reshape(-1, roadmap.ticks_per_edge + 1).all(dim=1)
    if not all(bool(valid[pair_from == v].any()) for v in tail):
        return None
    new_from, new_to, new_ticks = mirrored_edges(
        pair_from[valid], pair_to[valid], inclusive[valid]
    )
    return Roadmap(
        roadmap.nodes,
        torch.cat([roadmap.edge_from, new_from]),
        torch.cat([roadmap.edge_to, new_to]),
        roadmap.sample_blocks.concatenate(new_ticks),
    )


def repair_forced_nodes(
    roadmap: Roadmap,
    forced_count: int,
    configs_valid: ValidityFn,
    config: RoadmapConfig,
    joint_low: torch.Tensor,
    joint_high: torch.Tensor,
    seed: int = 0,
    *,
    forced_nodes: Optional[Sequence[int]] = None,
    generator: Optional[torch.Generator] = None,
) -> Roadmap:
    """Reconnect forced nodes outside node 0's component when possible."""
    with phase("roadmap/repair/components"):
        label = roadmap.components()
    main = label[0]
    forced_nodes = range(forced_count) if forced_nodes is None else forced_nodes
    disconnected = [v for v in forced_nodes if label[v] != main]
    record_detail("roadmap/connectivity", forced_count=len(forced_nodes),
                  disconnected=disconnected, nodes=roadmap.num_nodes,
                  directed_edges=roadmap.num_edges)
    if not disconnected:
        return roadmap

    nodes = roadmap.nodes
    generator = torch.Generator().manual_seed(seed) if generator is None else generator
    main_ids = torch.tensor([v for v in range(roadmap.num_nodes) if label[v] == main])
    main_nodes = nodes[main_ids]
    new_nodes: list[torch.Tensor] = []
    new_pairs: list[tuple[int, int]] = []

    with phase("roadmap/repair"):
        start_valid = configs_valid(nodes[disconnected]).cpu().reshape(-1)
        direct_entries: list[tuple[int, torch.Tensor]] = []
        direct_segments: list[tuple[torch.Tensor, torch.Tensor]] = []
        for index, node in enumerate(disconnected):
            if not bool(start_valid[index]):
                continue
            q_start = nodes[node]
            order = (main_nodes - q_start).norm(dim=1).argsort()
            near_ids = main_ids[order[: config.repair_attempt_neighbors]]
            targets = nodes[near_ids]  # [K, dof], nearest first
            direct_entries.append((node, near_ids))
            direct_segments.append(
                (q_start.unsqueeze(0).expand_as(targets), targets)
            )

        with phase("roadmap/repair/connect"):
            direct_by_node = {
                node: (near_ids, valid)
                for (node, near_ids), valid in zip(
                    direct_entries,
                    _segments_valid_many(
                        direct_segments, configs_valid, roadmap.ticks_per_edge
                    ),
                    strict=True,
                )
            }
        for index, node in enumerate(disconnected):
            if not bool(start_valid[index]):
                continue
            q_start = nodes[node]
            near_ids, direct = direct_by_node[node]
            targets = nodes[near_ids]
            hits = direct.nonzero(as_tuple=True)[0]
            if hits.numel():
                _splice(
                    node, [], int(near_ids[hits[0]]),
                    new_nodes, new_pairs, roadmap, config,
                )
                continue
            detail = {} if phase_detail_enabled() else None
            with phase("roadmap/repair/rrt", detail, "seconds"):
                waypoints, root = _rrt_connect(
                    q_start, targets, configs_valid, config,
                    joint_low, joint_high, generator,
                )
            if detail is not None:
                record_detail("roadmap/rrt", node=node,
                              connected=waypoints is not None,
                              waypoints=0 if waypoints is None else len(waypoints),
                              **detail)
            if waypoints is not None:
                _splice(
                    node, waypoints, int(near_ids[root]),
                    new_nodes, new_pairs, roadmap, config,
                )

    with phase("roadmap/repair/append"):
        return _append_splices(roadmap, new_nodes, new_pairs)


def connect_node(
    roadmap: Roadmap,
    source: int,
    targets: Sequence[int],
    configs_valid: ValidityFn,
    config: RoadmapConfig,
    joint_low: torch.Tensor,
    joint_high: torch.Tensor,
    generator: torch.Generator,
    edges_valid: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> Optional[Roadmap]:
    """`roadmap` with a path from node `source` to one of nodes `targets`: a direct edge to one
    of the nearest targets, else RRT-Connect waypoints to them (repair_forced_nodes' steps,
    sampled with `configs_valid`). Every new node passes `configs_valid` and every new edge
    `edges_valid` (stored ticks [E, T, dof] -> [E] bool; default: configs_valid at each tick).
    None if no path passes."""
    q_start = roadmap.nodes[source]
    targets = torch.as_tensor(list(targets), dtype=torch.long)
    near = targets[(roadmap.nodes[targets] - q_start).norm(dim=1).argsort()[: config.repair_attempt_neighbors]]
    new_nodes: list[torch.Tensor] = []
    new_pairs: list[tuple[int, int]] = []
    joined = set(roadmap.edge_to[roadmap.edge_from == source].tolist())  # an existing edge is not added again
    unjoined = torch.tensor([int(t) not in joined for t in near], dtype=torch.bool)
    direct = (_segments_valid(q_start.expand(len(near), -1), roadmap.nodes[near], configs_valid,
                              roadmap.ticks_per_edge) & unjoined).nonzero(as_tuple=True)[0]
    if direct.numel():
        _splice(source, [], int(near[direct[0]]), new_nodes, new_pairs, roadmap, config)
    else:
        with phase("roadmap/connect/rrt"):
            waypoints, root = _rrt_connect(q_start, roadmap.nodes[near], configs_valid, config,
                                           joint_low, joint_high, generator)
        if waypoints is None:
            return None
        _splice(source, waypoints, int(near[root]), new_nodes, new_pairs, roadmap, config)
    grown = _append_splices(roadmap, new_nodes, new_pairs)
    ticks = grown.edge_samples(slice(roadmap.num_edges, grown.num_edges))  # as stored, split if long
    if edges_valid is None:
        edges_valid = lambda t: configs_valid(t.reshape(-1, t.shape[-1])).cpu().reshape(t.shape[:2]).all(dim=1)  # noqa: E731
    nodes_ok = bool(configs_valid(grown.nodes[roadmap.num_nodes:]).all()) if new_nodes else True
    return grown if nodes_ok and bool(edges_valid(ticks).all()) else None


def link_nodes(
    roadmap: Roadmap,
    pairs: Sequence[tuple[int, int]],
    configs_valid: ValidityFn,
    config: RoadmapConfig,
) -> Roadmap:
    """`roadmap` with a straight chain of edges (split as connect_node splits long ones) for
    each node pair (a, b) whose segment passes `configs_valid` at every tick the chain stores; a
    pair of one node, one already joined by an edge, or one that is not clear, adds nothing."""
    joined = set(zip(roadmap.edge_from.tolist(), roadmap.edge_to.tolist()))
    pairs = sorted({(min(int(a), int(b)), max(int(a), int(b))) for a, b in pairs})  # edges are undirected
    pairs = [(a, b) for a, b in pairs if a != b and (a, b) not in joined]
    if not pairs:
        return roadmap
    ticks = roadmap.ticks_per_edge
    samples = []
    for a, b in pairs:
        q_a, q_b = roadmap.nodes[a], roadmap.nodes[b]
        segments = max(1, math.ceil(float((q_b - q_a).norm()) / config.max_edge_distance))
        samples.append(edge_tick_samples_inclusive(q_a[None], q_b[None], segments * ticks)[0])
    with phase("roadmap/link/validity"):
        valid = configs_valid(torch.cat(samples)).cpu()
    clear = [bool(line.all()) for line in valid.split([len(line) for line in samples])]
    new_nodes: list[torch.Tensor] = []
    new_pairs: list[tuple[int, int]] = []
    for (a, b), ok in zip(pairs, clear):
        if ok:
            _splice(a, [], b, new_nodes, new_pairs, roadmap, config)
    return _append_splices(roadmap, new_nodes, new_pairs)


def _append_splices(
    roadmap: Roadmap,
    new_nodes: Sequence[torch.Tensor],
    new_pairs: Sequence[tuple[int, int]],
) -> Roadmap:
    """Append waypoint-chain nodes and edges produced by ``_splice``."""
    if not new_pairs:
        return roadmap
    all_nodes = (
        torch.cat([roadmap.nodes] + [q.unsqueeze(0) for q in new_nodes])
        if new_nodes
        else roadmap.nodes
    )
    pair_from = torch.tensor([p[0] for p in new_pairs], dtype=torch.long)
    pair_to = torch.tensor([p[1] for p in new_pairs], dtype=torch.long)
    inclusive = edge_tick_samples_inclusive(
        all_nodes[pair_from], all_nodes[pair_to], roadmap.ticks_per_edge
    )
    new_from, new_to, new_ticks = mirrored_edges(pair_from, pair_to, inclusive)
    with phase("roadmap/append/concatenate"):
        edge_from = torch.cat([roadmap.edge_from, new_from])
        edge_to = torch.cat([roadmap.edge_to, new_to])
        edge_ticks = roadmap.sample_blocks.concatenate(new_ticks)
    return Roadmap(all_nodes, edge_from, edge_to, edge_ticks)


def _segments_valid(
    q_from: torch.Tensor, q_to: torch.Tensor, configs_valid: ValidityFn, ticks: int
) -> torch.Tensor:
    """Check the configurations that a roadmap edge will store."""
    samples = edge_tick_samples_inclusive(q_from, q_to, ticks)
    valid = configs_valid(samples.reshape(-1, q_from.shape[1])).cpu()
    return valid.reshape(samples.shape[:2]).all(dim=1)


def _segments_valid_many(
    segments: Sequence[tuple[torch.Tensor, torch.Tensor]],
    configs_valid: ValidityFn,
    ticks: int,
) -> list[torch.Tensor]:
    """Check several batches of stored roadmap edges in one call."""
    if not segments:
        return []
    sampled = [
        edge_tick_samples_inclusive(q_from, q_to, ticks)
        for q_from, q_to in segments
    ]
    flat = torch.cat([samples.reshape(-1, samples.shape[-1]) for samples in sampled])
    valid = configs_valid(flat).cpu().reshape(-1)
    out: list[torch.Tensor] = []
    cursor = 0
    for samples in sampled:
        rows, steps = samples.shape[:2]
        count = rows * steps
        out.append(valid[cursor : cursor + count].reshape(rows, steps).all(dim=1))
        cursor += count
    assert cursor == valid.numel(), "validity callback changed the row count"
    return out


def _rrt_connect(
    q_start: torch.Tensor,
    targets: torch.Tensor,
    configs_valid: ValidityFn,
    config: RoadmapConfig,
    joint_low: torch.Tensor,
    joint_high: torch.Tensor,
    generator: torch.Generator,
) -> tuple[Optional[list[torch.Tensor]], int]:
    """Run batched two-tree RRT-Connect from q_start to any target."""
    span = joint_high - joint_low
    tree_q = [q_start.unsqueeze(0), targets]
    parents: list[list[int]] = [[-1], [-1] * targets.shape[0]]
    for iteration in range(config.repair_max_iterations):
        active = iteration % 2
        grown = tree_q[active]
        rand = joint_low + span * torch.rand(
            (config.repair_batch, q_start.shape[0]), generator=generator
        )
        near = torch.cdist(rand, grown).argmin(dim=1)
        q_near = grown[near]
        delta = rand - q_near
        length = delta.norm(dim=1, keepdim=True).clamp_min(1e-9)
        q_new = q_near + delta * (config.repair_step / length).clamp(max=1.0)
        ok = (length.reshape(-1) > 1e-9) & _segments_valid(
            q_near, q_new, configs_valid, config.ticks_per_edge
        )
        if not bool(ok.any()):
            continue
        q_new, near = q_new[ok], near[ok]
        base = grown.shape[0]
        tree_q[active] = torch.cat([grown, q_new])
        parents[active].extend(int(p) for p in near)
        other = tree_q[1 - active]
        nn = torch.cdist(q_new, other).argmin(dim=1)
        connected = _segments_valid(
            q_new, other[nn], configs_valid, config.ticks_per_edge
        )
        hits = connected.nonzero(as_tuple=True)[0]
        if not hits.numel():
            continue
        m = int(hits[0])
        meet_a, meet_b = (base + m, int(nn[m])) if active == 0 else (int(nn[m]), base + m)
        chain_a = _chain(tree_q[0], parents[0], meet_a)  # q_start -> meet
        chain_b = _chain(tree_q[1], parents[1], meet_b)  # target root -> meet
        return chain_a[1:] + list(reversed(chain_b[1:])), _root_of(parents[1], meet_b)
    return None, -1


def _chain(tree: torch.Tensor, parents: list[int], idx: int) -> list[torch.Tensor]:
    """Return parent-chain configurations from root to idx."""
    path = [idx]
    while parents[path[-1]] >= 0:
        path.append(parents[path[-1]])
    path.reverse()
    return [tree[i] for i in path]


def _root_of(parents: list[int], idx: int) -> int:
    while parents[idx] >= 0:
        idx = parents[idx]
    return idx


def _splice(
    node: int,
    waypoints: list[torch.Tensor],
    target: int,
    new_nodes: list[torch.Tensor],
    new_pairs: list[tuple[int, int]],
    roadmap: Roadmap,
    config: RoadmapConfig,
) -> None:
    """Append a waypoint chain as distance-capped undirected pairs."""
    prev_id, prev_q = node, roadmap.nodes[node]
    for q in waypoints:
        new_nodes.append(q)
        new_id = roadmap.num_nodes + len(new_nodes) - 1
        new_pairs.extend(_split_pairs(prev_id, new_id, prev_q, q, new_nodes, roadmap, config))
        prev_id, prev_q = new_id, q
    new_pairs.extend(
        _split_pairs(prev_id, target, prev_q, roadmap.nodes[target], new_nodes, roadmap, config)
    )


def _split_pairs(
    from_id: int,
    to_id: int,
    q_from: torch.Tensor,
    q_to: torch.Tensor,
    new_nodes: list[torch.Tensor],
    roadmap: Roadmap,
    config: RoadmapConfig,
) -> list[tuple[int, int]]:
    """Return distance-capped pairs, appending intermediate waypoints."""
    length = float((q_to - q_from).norm())
    if length <= config.max_edge_distance:
        return [(from_id, to_id)]
    segments = math.ceil(length / config.max_edge_distance)
    pairs = []
    prev_id, prev_q = from_id, q_from
    for step in range(1, segments):
        waypoint = q_from + (step / segments) * (q_to - q_from)
        new_nodes.append(waypoint)
        new_id = roadmap.num_nodes + len(new_nodes) - 1
        pairs.append((prev_id, new_id))
        prev_id, prev_q = new_id, waypoint
    pairs.append((prev_id, to_id))
    return pairs
