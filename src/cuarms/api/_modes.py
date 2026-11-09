# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Object modes of a compiled skeleton: where each object is, and who holds it.

A mode assigns every object to a resting place, to the robot holding it, or to nowhere (a
feeder part not yet supplied). Only ops that move an object change the mode, so modes are
enumerated over those ops, for every combination of per-robot progress the ordering allows.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional

import torch

from cuarms.problem import Member, ModeMap, SingleModeMap

from cuarms.api.kinematics import transform_spheres
from cuarms.api.scene import Scene, object_spheres


@dataclass(frozen=True)
class Modes:
    modes: ModeMap
    members: list[Member]
    mode_members: list[list[int]]  # mode -> resting members present
    held_by_mode: list[dict[int, Optional[int]]]  # agent -> mode -> holding op
    ignore_members: dict[int, frozenset]  # op -> members it may touch


class EffectModeMap(ModeMap):
    """Mode lookup through each agent's count of completed object-moving ops."""

    def __init__(self, effect_prefix: list[list[int]], mode_of_prefix: dict, held: dict) -> None:
        super().__init__(num_modes=len(set(mode_of_prefix.values())), mode_of_stages={}, held=held)
        self.effect_prefix = effect_prefix
        self.mode_of_prefix = mode_of_prefix

    def stage_modes(self, agent: int, stages: int) -> list[frozenset[int]]:
        """Per stage of `agent` (of `stages`), the modes it can occur in: those where the agent
        has done the object-moving ops before it, with any progress of the others the order
        allows."""
        counts = self.effect_prefix[agent]
        return [frozenset(mode for prefix, mode in self.mode_of_prefix.items() if prefix[agent] == counts[stage])
                for stage in range(stages)]

    def mode_of(self, stages: tuple[int, ...]) -> int:
        mode = self.mode_of_stages.get(stages)
        if mode is None:
            prefix = tuple(counts[min(s, len(counts) - 1)]
                           for counts, s in zip(self.effect_prefix, stages, strict=True))
            if prefix not in self.mode_of_prefix:
                raise KeyError(f"stages {stages} complete object-moving ops in an order the skeleton forbids")
            mode = self.mode_of_stages[stages] = self.mode_of_prefix[prefix]
        return mode


def build_modes(world, scene: Scene, ops: list, num_agents: int) -> Modes:
    if not scene.objects:
        return Modes(SingleModeMap(), [], [[]], [{} for _ in range(num_agents)],
                     {op.index: frozenset() for op in ops})

    def spheres_at(obj, pose):
        return transform_spheres(torch.as_tensor(pose, dtype=torch.float32)[None], object_spheres(world, obj))[0]

    moving = [op for op in ops if op.moves_object]
    first_pick = {}
    for op in moving:
        if op.kind == "pick":
            first_pick.setdefault(op.obj, op.index)
    present = [s for s in scene.objects if not s.feeder]  # feeder parts appear in a gripper
    members = [Member(spheres=spheres_at(s.id, s.pose), removed_by=first_pick.get(s.id)) for s in present]
    member_of_initial = {s.id: i for i, s in enumerate(present)}
    member_of_place = {}
    for op in moving:
        if op.kind == "place":
            later = next((o.index for o in moving if o.kind == "pick" and o.obj == op.obj and o.index > op.index), None)
            members.append(Member(spheres=spheres_at(op.obj, op.rest_pose), produced_by=op.index, removed_by=later))
            member_of_place[op.index] = len(members) - 1

    # An op may touch its own object's members and the members of what that object touches.
    member_now = dict(member_of_initial)  # object -> its current resting member
    ignore = {}
    for op in ops:
        touchable = set()
        if op.obj is not None:
            if op.obj in member_of_initial:
                touchable.add(member_of_initial[op.obj])
            touchable.update(member_of_place[o.index] for o in moving if o.kind == "place" and o.obj == op.obj)
            touchable.update(member_now[name] for name in op.contacts if name in member_now)
        ignore[op.index] = frozenset(touchable)
        if op.kind == "place":
            member_now[op.obj] = member_of_place[op.index]

    per_agent = [[op for op in ops if a in op.participants] for a in range(num_agents)]
    effect_prefix = [list(itertools.accumulate((op.moves_object_for(a) for op in agent_ops), initial=0))
                     + [sum(op.moves_object_for(a) for op in agent_ops)]
                     for a, agent_ops in enumerate(per_agent)]
    agent_effects = [[op for op in agent_ops if op.moves_object_for(a)] for a, agent_ops in enumerate(per_agent)]
    mode_of_prefix, mode_members, held_map = {}, [], {}
    held_by_mode = [dict() for _ in range(num_agents)]
    mode_ids: dict[frozenset, int] = {}
    for prefix in _ordered_prefixes(ops, per_agent, agent_effects):
        completed = sorted((op for a in range(num_agents) for op in agent_effects[a][:prefix[a]]),
                           key=lambda op: op.index)
        where = {s.id: ("member", member_of_initial[s.id]) if s.id in member_of_initial else ("absent",)
                 for s in scene.objects}
        for op in completed:
            where[op.obj] = (("hand", op.agent, op.index) if op.kind in ("pick", "transfer")
                             else ("member", member_of_place[op.index]))
        key = frozenset(where.items())
        if key not in mode_ids:
            mode_ids[key] = len(mode_members)
            mode_members.append(sorted(e[1] for e in where.values() if e[0] == "member"))
            for entry in where.values():
                if entry[0] == "hand":
                    held_by_mode[entry[1]][mode_ids[key]] = entry[2]
                    held_map[(entry[1], mode_ids[key])] = entry[2]
        mode_of_prefix[prefix] = mode_ids[key]
    return Modes(EffectModeMap(effect_prefix, mode_of_prefix, held_map), members, mode_members,
                 held_by_mode, ignore)


def _ordered_prefixes(ops: list, per_agent: list[list], agent_effects: list[list]) -> list[tuple[int, ...]]:
    """Effect-count tuples reachable when every op starts only after its requirements and
    its participants' earlier ops (a superset of what the planner can visit)."""
    before = {}  # op index -> bitmask of the ops that must complete first
    previous = {}
    for op in sorted(ops, key=lambda o: o.index):  # index order is a topological order
        mask = 0
        deps = set(op.requires) | {previous[a] for a in op.participants if a in previous}
        for dep in deps:
            mask |= before.get(dep, 0) | (1 << dep)
        before[op.index] = mask
        for a in op.participants:
            previous[a] = op.index
    need = [[[sum(1 for e in agent_effects[b] if before[op.index] >> e.index & 1) for b in range(len(per_agent))]
             for op in effects] for effects in agent_effects]
    start = (0,) * len(per_agent)
    seen, frontier = {start}, [start]
    while frontier:
        prefix = frontier.pop()
        for a, effects in enumerate(agent_effects):
            if prefix[a] == len(effects):
                continue
            if all(prefix[b] >= n for b, n in enumerate(need[a][prefix[a]]) if b != a):
                advanced = prefix[:a] + (prefix[a] + 1,) + prefix[a + 1:]
                if advanced not in seen:
                    seen.add(advanced)
                    frontier.append(advanced)
    return sorted(seen)
