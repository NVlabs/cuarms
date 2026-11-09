# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Which roadmap nodes and edges a robot may use in each object mode.

A mode places every object (resting somewhere, or held by a robot). For each mode, the
masks mark the nodes and edges where the robot, and any object it holds, stay clear of the
resting objects. The fixed scene is covered once, by static_validity. Held objects are checked
along their sweep between ticks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from cuarms.overlap import overlap_any, overlap_swept
from cuarms.problem import SphereSource, Validity
from cuarms.profiling import phase
from cuarms.roadmap import Roadmap
from cuarms.spheres import held_spheres_at, pad_sphere_sets

if TYPE_CHECKING:
    from cuarms.static_validity import StaticValidity


@dataclass(frozen=True)
class HeldSceneValidity:
    """Held-object clearance from the fixed scene, factored by operation."""

    node: dict[int, torch.Tensor]
    edge: dict[int, torch.Tensor]


def roadmap_validity(roadmap: Roadmap) -> Validity:
    """One mode containing every fixed-scene-certified roadmap row."""
    return Validity(
        torch.ones((roadmap.num_nodes, 1), dtype=torch.bool),
        torch.ones((roadmap.num_edges, 1), dtype=torch.bool),
    )


def build_held_scene_validity(
    source: SphereSource,
    held_by_mode: dict[int, Optional[int]],
    static: "StaticValidity",
) -> HeldSceneValidity:
    """Check each carried operation once, then reuse it across its modes and across
    operations that share its sphere pools (source.held_owner) and its obstacles."""
    edges, ticks = source.num_edges, source.ticks_per_edge
    node: dict[int, torch.Tensor] = {}
    edge: dict[int, torch.Tensor] = {}
    checked: dict[tuple, int] = {}  # (pool owner, obstacles) -> the op checked with them
    for op in sorted({op for op in held_by_mode.values() if op is not None}):
        if op not in source.held_node or op not in source.held_edge:
            raise ValueError(f"held operation {op} has no sphere pools")
        key = (source.held_owner.get(op, op), static.held_obstacles(op))
        if key in checked:
            node[op], edge[op] = node[checked[key]], edge[checked[key]]
            continue
        checked[key] = op
        node[op] = static.held(op, source.held_node[op]).cpu()
        flat = source.held_edge[op].reshape(edges * ticks, -1, 4)
        edge[op] = static.held(op, flat).view(edges, ticks).all(dim=1).cpu()
    return HeldSceneValidity(node=node, edge=edge)


class ModeChecks:
    """A robot's checks in one mode, as build_mode_validity judges its roadmap: configurations
    clear of the fixed scene and of the objects resting in the mode (`members`), with the object
    it holds then (`held`: op, grasp pose, object spheres) too; edges by their stored ticks, the
    held object along its sweep between them."""

    def __init__(self, static: StaticValidity, fk: Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
                 members: Sequence[torch.Tensor], held: Optional[tuple[int, torch.Tensor, torch.Tensor]],
                 allowed_object_penetration: float) -> None:
        self.static, self.fk, self.held = static, fk, held
        self.sets = pad_sphere_sets(list(members)) if members else None
        self.margin = -allowed_object_penetration

    def configs(self, q: torch.Tensor) -> torch.Tensor:
        """q [N, dof] -> [N] bool."""
        return self._ticks(q.unsqueeze(1))[0][:, 0]

    def edges(self, ticks: torch.Tensor) -> torch.Tensor:
        """Stored edge ticks [E, T, dof] -> [E] bool."""
        clear, payload = self._ticks(ticks)
        clear = clear.all(dim=1)
        if payload is not None and self.sets is not None:
            clear &= ~overlap_swept(payload, self.sets.to(payload.device), self.margin).any(dim=1)
        return clear

    def _ticks(self, ticks: torch.Tensor) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Per tick [E, T] whether it is clear, and the held object's spheres [E, T, S, 4]."""
        edges, count = ticks.shape[:2]
        q = ticks.reshape(edges * count, -1)
        spheres, tools = self.fk(q)
        clear = self.static(q).to(spheres.device)
        payload = None
        if self.held is not None:
            op, grasp_pose, object_spheres = self.held
            payload = held_spheres_at(tools, grasp_pose, object_spheres)
            clear &= self.static.held(op, payload).to(clear.device)
            spheres = torch.cat([spheres, payload], dim=1)
        if self.sets is not None:
            clear &= ~overlap_any(spheres.unsqueeze(1), self.sets.to(spheres.device).unsqueeze(1), self.margin).any(dim=1)
        return clear.view(edges, count), None if payload is None else payload.view(edges, count, *payload.shape[1:])


def clear_mask(
    spheres: torch.Tensor, member: torch.Tensor, margin: float
) -> torch.Tensor:
    """Return which sphere rows clear one member."""
    member = member.to(spheres.device)
    hits = overlap_any(
        spheres.unsqueeze(1), member.reshape(1, 1, -1, 4), margin
    )
    return ~hits.squeeze(1)


@dataclass
class TraversalExemption:
    """Roadmap verdicts preserved for the incumbent rebuild traversal."""

    node: torch.Tensor  # [Kn, 2] (node, mode)
    edge: torch.Tensor  # [Ke, 2] (edge, mode)

    def apply(self, validity: Validity) -> int:
        """Force the masks true and return how many verdicts changed."""
        changed = 0
        for mask, pairs in ((validity.node, self.node), (validity.edge, self.edge)):
            if pairs.shape[0]:
                changed += int((~mask[pairs[:, 0], pairs[:, 1]]).sum())
                mask[pairs[:, 0], pairs[:, 1]] = True
        return changed


def build_validity(
    source: SphereSource,
    members: list[torch.Tensor],
    mode_members: list[list[int]],
    held_by_mode: dict[int, Optional[int]],
    allowed_object_penetration: float,
    held_scene: Optional[HeldSceneValidity] = None,
) -> Validity:
    """Build boolean node and edge masks for every mode: which roadmap nodes and edges are
    clear of the objects resting in that mode.

    Phases: validity/setup pads the object sphere sets and records which objects rest in each
    mode (`present`); validity/arm counts, per node and edge, the hits of the robot's own spheres
    against every object and sums them per mode (one matmul with `present`); validity/held adds
    the hits of the object the robot holds in a mode, once per group of ops that share held-sphere
    pools (source.held_owner) and only in the modes that hold it; validity/masks keeps the nodes
    and edges with no hits."""
    if allowed_object_penetration < 0.0:
        raise ValueError("allowed_object_penetration must be nonnegative")
    margin = -allowed_object_penetration
    num_nodes = source.node_spheres.shape[0]
    edges, ticks = source.num_edges, source.ticks_per_edge
    num_modes = len(mode_members)
    if not members:
        validity = Validity(
            node=torch.ones((num_nodes, num_modes), dtype=torch.bool),
            edge=torch.ones((edges, num_modes), dtype=torch.bool),
        )
        return _with_held_scene(validity, held_by_mode, held_scene)

    with phase("validity/setup"):
        device = source.device
        padded = pad_sphere_sets([member.to(device) for member in members])
        present = torch.zeros(
            (len(members), num_modes), dtype=torch.float32, device=device
        )
        rows = [member for ids in mode_members for member in ids]
        cols = [mode for mode, ids in enumerate(mode_members) for _ in ids]
        if rows:
            present[
                torch.tensor(rows, device=device),
                torch.tensor(cols, device=device),
            ] = 1.0

    def hit(pool: torch.Tensor, sets: torch.Tensor) -> torch.Tensor:
        return overlap_any(pool.unsqueeze(1), sets.unsqueeze(1), margin)

    def edge_hit(pool: torch.Tensor, sets: torch.Tensor) -> torch.Tensor:
        hits = hit(pool, sets).view(pool.shape[0] // ticks, ticks, sets.shape[0])
        return hits.any(dim=1).float()

    with phase("validity/arm"):
        node_hits = hit(source.node_spheres, padded).float() @ present
        edge_hits = torch.empty(edges, num_modes, device=device)
        for section, block in source.edge_chunks():
            edge_hits[section] = edge_hit(block.spheres.flatten(0, 1), padded) @ present

    with phase("validity/held"):
        modes_of: dict[int, list[int]] = {}  # held op -> the modes it is held in
        for mode, op in held_by_mode.items():
            if op is not None:
                modes_of.setdefault(op, []).append(mode)
        modes_by_owner: dict[int, list[int]] = {}  # ops sharing sphere pools are hit once
        for op in sorted(modes_of):
            modes_by_owner.setdefault(source.held_owner.get(op, op), []).extend(modes_of[op])
        for owner, modes in modes_by_owner.items():
            member_ids = sorted({m for mode in modes for m in mode_members[mode]})
            if not member_ids:
                continue
            ids = torch.tensor(member_ids, dtype=torch.long, device=device)
            active = torch.zeros_like(present[ids])  # each mode holds one op: the owner's modes
            active[:, modes] = present[ids][:, modes]
            node_hits += hit(source.held_node[owner], padded[ids]).float() @ active
            edge_hits += overlap_swept(source.held_edge[owner], padded[ids], margin).float() @ active

    with phase("validity/masks"):
        validity = Validity(node=node_hits == 0, edge=edge_hits == 0)
    return _with_held_scene(validity, held_by_mode, held_scene)


def _with_held_scene(
    validity: Validity,
    held_by_mode: dict[int, Optional[int]],
    held_scene: Optional[HeldSceneValidity],
) -> Validity:
    if held_scene is not None:
        for mode, op in held_by_mode.items():
            if op is not None:
                validity.node[:, mode] &= held_scene.node[op]
                validity.edge[:, mode] &= held_scene.edge[op]
    return validity


def build_mode_validity(
    source: SphereSource,
    members: Sequence[torch.Tensor],
    mode_members: list[list[int]],
    held_by_mode: dict[int, Optional[int]],
    static: StaticValidity,
    allowed_object_penetration: float,
) -> Validity:
    """Build movable-object and held-object masks for one agent."""
    with phase("build/validity"):
        held_scene = build_held_scene_validity(source, held_by_mode, static)
        validity = build_validity(
            source,
            list(members),
            mode_members,
            held_by_mode,
            allowed_object_penetration,
            held_scene=held_scene,
        )
        return validity
