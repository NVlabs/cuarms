# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Compile a Skeleton into the ops cuarms plans, checking the physical-state contract.

The compiler orders actions, replays their effects on the objects, and rejects
(SkeletonError) skeletons that are physically inconsistent:
  - a grasp meets the object where it currently is (resting, or held by the
    giver of a handover);
  - every option of an action has the same effect;
  - actions on one object are totally ordered; a robot holds one object at a time.
A released object stays where it is released. `before` pairs become requirements: the later
action's first op waits for the earlier action's last op. An action's options are alternative
traces for it (the planner uses one). If every option of an action starts where every option of
its robot's previous action ends, no motion is planned between the two: the action is a chained
op, and the robot waits there until the action may start.

Op kinds: dwell (no effect), pick, place, transfer (a handover take), carry (moves
while holding, no ownership change). A dwell or carry keeps the object its robot
holds. Two special actions map onto core structures:
  - carry: a two-robot action is one pair op on both robots' chains. The
    lower-index robot owns the object in the mode model; the other's grip must
    imply the same object pose at every tick (closed chain). The pair actions on
    a held object, from its lift, are chained (no travel in between) and
    scheduled as one unit.
  - handover: an exchange of the giver's Release and the receiver's Grasp becomes
    the core's exchange choreography: present (giver brings the object and
    holds), take (receiver approaches and grasps), release (giver opens and
    retracts; chained), depart (receiver holds until the giver is clear;
    chained). The two hands may touch only within that exchange.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch

from cuarms.problem import Event

from cuarms.api._modes import Modes, build_modes
from cuarms.api.geometry import densify_trace
from cuarms.api.kinematics import arm_fk, compose_pose, invert_pose, pose_distance
from cuarms.api.scene import Scene, supports
from cuarms.api.skeleton import Action, Grasp, Release, Skeleton

# Two grips (or a grip and a resting object) agree within cuRobo's IK acceptance gate.
POSITION_TOLERANCE = 5e-3  # m
ORIENTATION_TOLERANCE = 0.05  # rad


class SkeletonError(ValueError):
    """The skeleton violates the API or the physical-state contract."""


@dataclass
class Op:
    """One planner operation; `index` follows schedule (topological) order."""

    index: int
    action: Action
    agent: int  # the acting robot; for pair ops, the lower-index (owning) robot
    kind: str
    traces: list[tuple[torch.Tensor, tuple[Event, ...]]]  # per option: dense [T, dof] trace, events
    requires: set[int] = field(default_factory=set)
    obj: Optional[str] = None
    grasp: Optional[torch.Tensor] = None  # [7] tool_from_object of the owning robot
    contacts: tuple[str, ...] = ()  # what holds the object up where it is picked or placed
    rest_pose: Optional[torch.Tensor] = None  # place: [7] world pose after release
    exchange: frozenset = frozenset()  # handover counterpart ops
    chained: bool = False  # starts where the previous op of each participant ended
    participants: tuple[int, ...] = ()  # pair ops: (owner, partner); trace columns in this order
    dofs: tuple[int, ...] = ()  # pair ops: joint columns per participant

    def __post_init__(self) -> None:
        self.participants = self.participants or (self.agent,)

    @property
    def moves_object(self) -> bool:
        return self.kind in ("pick", "place", "transfer")

    def moves_object_for(self, agent: int) -> bool:
        return self.moves_object and agent == self.agent

    def block(self, trace: torch.Tensor, agent: int) -> torch.Tensor:
        """`agent`'s joint columns of one of this op's traces."""
        if len(self.participants) == 1:
            return trace
        i = self.participants.index(agent)
        start = sum(self.dofs[:i])
        return trace[:, start:start + self.dofs[i]]


@dataclass(frozen=True)
class AgentConfigs:
    """One agent's part of a skeleton, as cuarms.skeletons.SkeletonProblems reads it."""

    forced_confs: list[torch.Tensor]  # start, (entry, exit) per option per op, end


@dataclass(frozen=True)
class Compiled:
    ops: list[Op]
    agent_ops: list[list[Op]]  # per agent, its ops (pair ops on both)
    agents: list[AgentConfigs]  # per agent, the configurations its roadmap must contain
    modes: Modes


def compile_skeleton(world, scene: Scene, skeleton: Skeleton, tick_step: float, atol: float) -> Compiled:
    """The skeleton's ops per agent; `atol` (rad): how close two configurations are the same."""
    _check_references(scene, skeleton)
    dofs = {r.id: len(world.get_arm_joints(arm)) for r, arm in zip(scene.robots, world.arms, strict=True)}
    for action in skeleton.actions:
        for i, option in enumerate(action.options):
            for robot, rows in option.trace.items():
                if rows.shape[1] != dofs[robot]:
                    raise SkeletonError(f"{action.id} option {i}: {robot} has {dofs[robot]} joints, "
                                        f"but its trace rows have {rows.shape[1]} values")
    ops = _Replay(world, scene, tick_step, atol).run(_schedule_order(skeleton, [r.id for r in scene.robots]),
                                               dict(skeleton.exchanges))
    _require_before(ops, skeleton)
    agent_ops, agents = [], []
    for agent, robot in enumerate(scene.robots):
        mine = [op for op in ops if agent in op.participants]
        start = torch.tensor(robot.start, dtype=torch.float32)
        configs = [start]
        for op in mine:
            for trace, _ in op.traces:
                configs += [op.block(trace, agent)[0], op.block(trace, agent)[-1]]
        end = skeleton.end.get(robot.id)
        configs.append(start if end is None else torch.as_tensor(end, dtype=torch.float32))
        agent_ops.append(mine)
        agents.append(AgentConfigs(configs))
    return Compiled(ops, agent_ops, agents, build_modes(world, scene, ops, len(scene.robots)))


def _require_before(ops: list[Op], skeleton: Skeleton) -> None:
    """(a, b) in `before`: b's first op requires a's last op. A carry continuing the pair action
    before it is scheduled with it as one unit; that chain's start carries the order. A one-robot
    op that continues its robot's previous action holds still and waits itself."""
    first, last, predecessor, previous = {}, {}, {}, {}
    for op in ops:
        first.setdefault(op.action.id, op)
        last[op.action.id] = op
        predecessor[op.index] = previous.get(op.agent)  # a chain continues its owner's previous op
        for agent in op.participants:
            previous[agent] = op
    for earlier, later in skeleton.before:
        op = first[later]
        while op.chained and len(op.participants) > 1 and predecessor[op.index] is not None:
            op = predecessor[op.index]
        if op.index != last[earlier].index:
            op.requires.add(last[earlier].index)


def _check_references(scene: Scene, skeleton: Skeleton) -> None:
    robots = {r.id for r in scene.robots}
    objects = {s.id for s in scene.objects}
    for action in skeleton.actions:
        if set(action.robots) - robots:
            raise SkeletonError(f"{action.id}: unknown robots {sorted(set(action.robots) - robots)}")
        if len(action.robots) > 2:
            raise SkeletonError(f"{action.id}: an action takes one or two robots")
        if action.effect is not None and action.effect.obj not in objects:
            raise SkeletonError(f"{action.id}: unknown object {action.effect.obj}")
    actions = {a.id: a for a in skeleton.actions}
    for take, give in skeleton.exchanges:
        t, g = actions[take], actions[give]
        if not (isinstance(t.effect, Grasp) and isinstance(g.effect, Release)):
            raise SkeletonError(f"exchange ({take}, {give}): the first must Grasp, the second Release")
        if t.effect.obj != g.effect.obj or len(t.robots) != 1 or t.robots == g.robots:
            raise SkeletonError(f"exchange ({take}, {give}): one object, two different single robots")
        if len(t.options) != 1 or len(g.options) != 1:
            raise SkeletonError(f"exchange ({take}, {give}): handover actions take a single option")
    if set(skeleton.end) - robots:
        raise SkeletonError(f"end configurations for unknown robots {sorted(set(skeleton.end) - robots)}")


def _schedule_order(skeleton: Skeleton, robots: list[str]) -> list[Action]:
    """Topological order of per-robot sequences plus `before`; ties keep list order.
    The two actions of an exchange are one unit (the giver's first), and so are a pair's
    lift and the pair actions continuing it (in list order), so nothing runs between them."""
    actions = {a.id: a for a in skeleton.actions}
    position = {a.id: i for i, a in enumerate(skeleton.actions)}
    unit = {a: a for a in actions}
    for take, give in skeleton.exchanges:
        unit[take] = unit[give] = give
    for continuation, lift in _pair_chains(skeleton):
        unit[continuation] = unit[lift]
    members: dict[str, list[str]] = {}
    for a in sorted(actions, key=lambda a: (position[unit[a]], unit[a] != a, position[a])):
        members.setdefault(unit[a], []).append(a)
    edges = {(unit[e], unit[l]) for e, l in skeleton.before if unit[e] != unit[l]}
    for robot in robots:
        sequence = [unit[a.id] for a in skeleton.actions if robot in a.robots]
        edges |= {(e, l) for e, l in zip(sequence, sequence[1:]) if e != l}
    after = {u: {l for e, l in edges if e == u} for u in members}
    indegree = {u: sum(u in later for later in after.values()) for u in members}
    ready, ordered = sorted((u for u in members if not indegree[u]), key=position.get), []
    while ready:
        current = ready.pop(0)
        ordered.append(current)
        for later in after[current]:
            indegree[later] -= 1
            if not indegree[later]:
                ready.append(later)
        ready.sort(key=position.get)
    if len(ordered) != len(members):
        raise SkeletonError(f"dependencies are cyclic among {sorted(set(members) - set(ordered), key=position.get)}")
    reachable = {u: set() for u in members}
    for current in reversed(ordered):
        for later in after[current]:
            reachable[current] |= {later} | reachable[later]
    by_object: dict[str, list[str]] = {}
    for u in ordered:
        for obj in {actions[a].effect.obj for a in members[u] if actions[a].effect is not None}:
            by_object.setdefault(obj, []).append(u)
    for obj, sequence in by_object.items():
        for earlier, later in zip(sequence, sequence[1:]):
            if later not in reachable[earlier]:
                raise SkeletonError(f"{earlier} and {later} both act on {obj} but are unordered; add a dependency")
    return [actions[a] for u in ordered for a in members[u]]


def _pair_chains(skeleton: Skeleton) -> list[tuple[str, str]]:
    """(continuation, previous) pairs: a two-robot action without a Grasp whose robots'
    previous actions are both the same two-robot action continues it."""
    robots = {a.id: set(a.robots) for a in skeleton.actions}
    previous, chains = {}, []  # robot -> the id of its latest action
    for action in skeleton.actions:
        before = {previous.get(r) for r in action.robots}
        if len(action.robots) == 2 and not isinstance(action.effect, Grasp) and len(before) == 1:
            (earlier,) = before
            if earlier is not None and robots[earlier] == robots[action.id]:
                chains.append((action.id, earlier))
        for r in action.robots:
            previous[r] = action.id
    return chains


class _Replay:
    """Walks the ordered actions, tracking every object, and emits ops."""

    def __init__(self, world, scene: Scene, tick_step: float, atol: float) -> None:
        self.world, self.scene, self.tick_step, self.atol = world, scene, tick_step, atol
        self.agent = {r.id: i for i, r in enumerate(scene.robots)}
        self.arm = {r.id: arm for r, arm in zip(scene.robots, world.arms, strict=True)}
        self.fk: dict = {}  # robot -> arm_fk, made when its first action needs it
        self.link = {robot: world.get_tool_link(arm) for robot, arm in self.arm.items()}
        self.resting = {s.id: torch.tensor(s.pose, dtype=torch.float32) for s in scene.objects}
        self.holders: dict[str, dict[str, torch.Tensor]] = {}  # object -> robot -> grasp
        self.producer: dict[str, int] = {}  # object -> op that last placed it
        self.ops: list[Op] = []
        self.last: dict[int, Op] = {}  # agent -> its latest op

    def run(self, order: list[Action], exchange_of: dict) -> list[Op]:
        give_of = {give: take for take, give in exchange_of.items()}
        by_id = {a.id: a for a in order}
        for action in order:
            if action.id in exchange_of:
                continue  # emitted with its giver
            if action.id in give_of:
                self._handover(action, by_id[give_of[action.id]])
            elif len(action.robots) == 2:
                self._pair(action)
            else:
                self._single(action)
        return self.ops

    # Object state.

    def _holding(self, robot: str) -> Optional[str]:
        return next((o for o, hands in self.holders.items() if robot in hands), None)

    def _take(self, action: Action, obj: str, grasps: dict[str, torch.Tensor]) -> None:
        busy = [(r, self._holding(r)) for r in grasps if self._holding(r)]
        if busy:
            raise SkeletonError(f"{action.id}: {busy[0][0]} already holds {busy[0][1]}")
        self.holders.setdefault(obj, {}).update(grasps)
        self.resting.pop(obj, None)

    def _release(self, obj: str, robots, pose: Optional[torch.Tensor], op: Op) -> None:
        for r in robots:
            del self.holders[obj][r]
        if not self.holders[obj]:
            del self.holders[obj]
            self.resting[obj], self.producer[obj] = pose, op.index

    def _contacts(self, obj: str, pose: torch.Tensor) -> tuple[str, ...]:
        """What `obj` rests on at `pose`: what its pick or place may touch (a feeder part,
        supplied at its pose, touches nothing)."""
        if self.scene.shape(obj).feeder:
            return ()
        return supports(self.scene, obj, pose.tolist(), self.resting)

    def _tool_pose(self, robot: str, q) -> torch.Tensor:
        if robot not in self.fk:
            self.fk[robot] = arm_fk(self.world, self.arm[robot])
        _, tools = self.fk[robot](torch.as_tensor(q, dtype=torch.float32)[None])
        return tools[0].cpu()

    def _object_pose(self, robot: str, q, grasp: torch.Tensor) -> torch.Tensor:
        return compose_pose(self._tool_pose(robot, q), grasp)

    def _check_meets(self, action: Action, obj: str, pose: torch.Tensor, target: torch.Tensor, what: str) -> None:
        position, angle = pose_distance(pose, target)
        if position > POSITION_TOLERANCE or angle > ORIENTATION_TOLERANCE:
            raise SkeletonError(f"{action.id}: the grasp misses {obj} {what} by {position * 1e3:.1f} mm,"
                                f" {math.degrees(angle):.1f} deg")

    # Ops.

    def _add(self, action: Action, agent: int, kind: str, rows: list[torch.Tensor], events=None, **fields) -> Op:
        op = Op(len(self.ops), action, agent, kind, [], **fields)
        op.traces = [_dense(r, e, self.tick_step) for r, e in zip(rows, events or [()] * len(rows), strict=True)]
        self.ops.append(op)
        for participant in op.participants:
            self.last[participant] = op
        return op

    def _events(self, effect, robot: str, tick: int, partners=()) -> tuple[Event, ...]:
        """Gripper (timed) and ownership events; `partners` are the other hands of a carry."""
        grip = "close" if isinstance(effect, Grasp) else "open"
        hands = tuple(Event(tick, grip, {"arm": r}, effect.duration) for r in (robot, *[p for p, _ in partners]))
        payload = {"obj": effect.obj, "link": self.link[robot], "partners": list(partners)}
        if isinstance(effect, Grasp):
            return hands + (Event(tick, "attach", {**payload, "ee_T_obj": effect.ee_T_obj}),)
        return (Event(tick, "detach", payload),) + hands

    def _starts_where_previous_ended(self, action: Action, agent: int) -> bool:
        """Whether every option of `action` starts where every option of the robot's previous
        action ends: then the op is chained, and the robot waits there instead of moving away
        and back."""
        previous = self.last.get(agent)
        if previous is None:
            return False
        ends = torch.stack([previous.block(trace, agent)[-1] for trace, _ in previous.traces])
        starts = torch.stack([torch.as_tensor(o.trace[action.robots[0]][0], dtype=torch.float32)
                              for o in action.options])
        return float((starts[:, None] - ends[None]).abs().max()) <= self.atol

    def _single(self, action: Action) -> None:
        robot, effect = action.robots[0], action.effect
        rows = [torch.as_tensor(o.trace[robot], dtype=torch.float32) for o in action.options]
        agent = self.agent[robot]
        chained = self._starts_where_previous_ended(action, agent)
        if effect is None:
            held = self._holding(robot)
            self._add(action, agent, "dwell", rows, obj=held, grasp=self.holders[held][robot] if held else None,
                      chained=chained)
            return
        obj = effect.obj
        events = [self._events(effect, robot, o.effect_tick) for o in action.options]
        if isinstance(effect, Grasp):
            if obj not in self.resting:
                raise SkeletonError(f"{action.id}: {obj} is held by {sorted(self.holders[obj])}, not resting")
            grasp = torch.tensor(effect.ee_T_obj, dtype=torch.float32)
            for o in action.options:
                self._check_meets(action, obj, self._object_pose(robot, o.trace[robot][o.effect_tick], grasp),
                                  self.resting[obj], "where it rests")
            contacts = self._contacts(obj, self.resting[obj])
            self._add(action, agent, "pick", rows, events, obj=obj, grasp=grasp, contacts=contacts,
                      requires={self.producer[obj]} if obj in self.producer else set(), chained=chained)
            self._take(action, obj, {robot: grasp})
            return
        if set(self.holders.get(obj, {})) != {robot}:
            raise SkeletonError(f"{action.id}: {robot} does not hold {obj} alone")
        grasp = self.holders[obj][robot]
        poses = [self._object_pose(robot, o.trace[robot][o.effect_tick], grasp) for o in action.options]
        if any(pose_distance(p, poses[0])[0] > POSITION_TOLERANCE for p in poses[1:]):
            raise SkeletonError(f"{action.id}: options release {obj} at different poses")
        contacts = self._contacts(obj, poses[0])
        op = self._add(action, agent, "place", rows, events, obj=obj, grasp=grasp, contacts=contacts,
                       rest_pose=poses[0], requires={self.producer[c] for c in contacts if c in self.producer},
                       chained=chained)
        self._release(obj, [robot], poses[0], op)

    def _pair(self, action: Action) -> None:
        owner, partner = sorted(action.robots, key=self.agent.get)
        effect = action.effect
        obj = effect.obj if effect is not None else self._holding(owner)
        if obj is None:
            raise SkeletonError(f"{action.id}: a two-robot action must grasp, carry, or release an object")
        option = action.options[0]
        rows = [torch.cat([torch.as_tensor(o.trace[r], dtype=torch.float32) for r in (owner, partner)], dim=1)
                for o in action.options]
        dofs = tuple(len(option.trace[r][0]) for r in (owner, partner))
        participants = (self.agent[owner], self.agent[partner])
        previous = self.last.get(participants[0])
        if isinstance(effect, Grasp):
            if obj not in self.resting:
                raise SkeletonError(f"{action.id}: {obj} is not resting")
            tick = option.effect_tick
            given = torch.tensor(effect.ee_T_obj, dtype=torch.float32)
            self._check_meets(action, obj, self._object_pose(effect.robot, option.trace[effect.robot][tick], given),
                              self.resting[obj], "where it rests")
            grasps = {r: compose_pose(invert_pose(self._tool_pose(r, option.trace[r][tick])), self.resting[obj])
                      for r in (owner, partner)}
            kind, chained, contacts = "pick", False, self._contacts(obj, self.resting[obj])
            requires = {self.producer[obj]} if obj in self.producer else set()
        else:
            if set(self.holders.get(obj, {})) != {owner, partner}:
                raise SkeletonError(f"{action.id}: {owner} and {partner} do not hold {obj} together")
            if previous is None or previous.participants != participants or self.last[participants[1]] is not previous:
                raise SkeletonError(f"{action.id}: must directly follow the pair action holding {obj}")
            grasps = self.holders[obj]
            kind, chained, contacts, requires = "carry", True, (), set()
        for i, o in enumerate(action.options):
            if chained:
                for r in (owner, partner):
                    end = previous.block(previous.traces[0][0], self.agent[r])[-1]
                    if float((torch.as_tensor(o.trace[r][0], dtype=torch.float32) - end).abs().max()) > self.atol:
                        raise SkeletonError(f"{action.id}: {r} must start where the previous pair action ended")
            first = o.effect_tick if isinstance(effect, Grasp) else 0
            last = o.effect_tick if isinstance(effect, Release) else len(o.trace[owner]) - 1
            for t in range(first, last + 1):  # closed chain
                a = self._object_pose(owner, o.trace[owner][t], grasps[owner])
                b = self._object_pose(partner, o.trace[partner][t], grasps[partner])
                if pose_distance(a, b)[0] > POSITION_TOLERANCE:
                    raise SkeletonError(f"{action.id} option {i}: the two grips disagree on {obj} at tick {t}")
        rest_pose = None
        if isinstance(effect, Release):
            rest_pose = self._object_pose(owner, option.trace[owner][option.effect_tick], grasps[owner])
            contacts = self._contacts(obj, rest_pose)
            kind, requires = "place", {self.producer[c] for c in contacts if c in self.producer}
        partners = ((partner, tuple(grasps[partner].tolist())),)
        events = [self._events(effect, owner, o.effect_tick, partners) if effect is not None else ()
                  for o in action.options]
        op = self._add(action, self.agent[owner], kind, rows, events, obj=obj, grasp=grasps[owner],
                       contacts=contacts, rest_pose=rest_pose, chained=chained, requires=requires,
                       participants=participants, dofs=dofs)
        if isinstance(effect, Grasp):
            self._take(action, obj, dict(grasps))
        elif isinstance(effect, Release):
            self._release(obj, [owner, partner], rest_pose, op)

    def _handover(self, give: Action, take: Action) -> None:
        giver, receiver, obj = give.robots[0], take.robots[0], give.effect.obj
        if set(self.holders.get(obj, {})) != {giver}:
            raise SkeletonError(f"{give.id}: {giver} does not hold {obj} alone")
        give_grasp = self.holders[obj][giver]
        take_grasp = torch.tensor(take.effect.ee_T_obj, dtype=torch.float32)
        self._take(take, obj, {receiver: take_grasp})  # the receiver's hand must be free
        k, j = give.options[0].effect_tick, take.options[0].effect_tick
        give_rows = torch.as_tensor(give.options[0].trace[giver], dtype=torch.float32)
        take_rows = torch.as_tensor(take.options[0].trace[receiver], dtype=torch.float32)
        self._check_meets(take, obj, self._object_pose(receiver, take_rows[j], take_grasp),
                          self._object_pose(giver, give_rows[k], give_grasp), f"held by {giver}")
        g, r = self.agent[giver], self.agent[receiver]
        present = self._add(give, g, "carry", [give_rows[:k + 1]], obj=obj, grasp=give_grasp)
        taken = self._add(take, r, "transfer", [take_rows[:j + 1]], [self._events(take.effect, receiver, j)],
                          obj=obj, grasp=take_grasp, requires={present.index})
        held_then_rest = torch.cat([give_rows[k:k + 1], give_rows[k:]])  # a hold for the release to elapse on
        released = self._add(give, g, "carry", [held_then_rest], [self._events(give.effect, giver, 1)],
                             obj=obj, grasp=give_grasp, requires={taken.index}, chained=True)
        depart = self._add(take, r, "carry", [take_rows[j:j + 1]], obj=obj, grasp=take_grasp,
                           requires={released.index}, chained=True)
        if j + 1 < len(take_rows):  # the receiver's motion after the exchange
            self._add(take, r, "carry", [take_rows[j:]], obj=obj, grasp=take_grasp)
        taken.exchange = frozenset({released.index})
        released.exchange = frozenset({taken.index, depart.index})
        depart.exchange = frozenset({released.index})
        del self.holders[obj][giver]


# Traces.


def _dense(rows: torch.Tensor, events: tuple, tick_step: float):
    """Densify a trace and remap its events. A one-row trace becomes a hold, and each
    timed event, and a release at the first row, gets a repeated row to elapse on (a
    preflight requirement: the object is held for at least one tick)."""
    timed = sorted({e.tick for e in events if e.duration > 0.0 or (e.kind == "detach" and e.tick == 0)})
    for tick in reversed(timed):
        rows = torch.cat([rows[:tick + 1], rows[tick:]])
    events = tuple(dataclasses.replace(e, tick=e.tick + sum(t < e.tick for t in timed) + (e.tick in timed))
                   for e in events)
    if rows.shape[0] == 1:
        rows = rows.repeat(2, 1)
    dense, mapping = densify_trace(rows, tick_step)
    return dense, tuple(dataclasses.replace(e, tick=mapping[e.tick]) for e in events)
