# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Turn compiled skeletons into Problems on the scene's shared roadmaps.

`cuarms.skeletons` builds the roadmaps and reuses them across skeletons; this module maps the
compiled ops onto them. Each op becomes manipulation primitives and task stages, and a two-robot
op becomes one primitive on both robots. A skill trace (an option's trace) comes from the
application's skill sampler, which checks it against the obstacles, joint limits, and
self-collision (Geometry.trace_clear); here it is checked only against the other robots and the
resting objects it does not touch.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

import torch

from cuarms.skeletons import SkeletonProblems, PreparedProblem
from cuarms.preflight import PreflightError, unreachable_stages
from cuarms.problem import AgentSpec, Problem, ManipPrimitive, Stage
from cuarms.profiling import phase
from cuarms.roadmap_builder import make_agent_cost
from cuarms.spheres import build_held_pools
from cuarms.validity import ModeChecks, build_mode_validity

from cuarms.api._compile import Compiled, Op
from cuarms.api._modes import EffectModeMap
from cuarms.api.skeleton import DeadEnd
from cuarms.api.scene import Scene, object_spheres

HOLD_SECONDS = 0.05  # preflight rejects zero-cost manipulations: a motionless one takes this long


class DeadEndError(PreflightError):
    """Preflight found steps of the skeleton that no roadmap path covers."""

    def __init__(self, dead_ends: tuple[DeadEnd, ...]) -> None:
        super().__init__("; ".join(map(str, dead_ends))
                         + ": no roadmap path there is free of obstacles and of the objects resting then")
        self.dead_ends = dead_ends


@dataclass(frozen=True)
class _DeadStage:
    """A dead end, where it is: the robot's agent index, its stage, and the roadmap nodes the
    stage starts from (the previous stage's ends)."""

    dead_end: DeadEnd
    agent: int
    stage: int
    sources: tuple[int, ...]


@dataclass
class CompiledSkeletonProblems(SkeletonProblems):
    """Compiled skeletons of one scene (`skeletons`), built into Problems on demand.
    `config` is the current solve's: set it before each `build`."""

    scene: Scene = field(kw_only=True)
    _costs: dict = field(default_factory=dict, init=False)  # config.cost -> agent -> CostModel

    def solo_world(self, index: int):
        """Robot `index` alone with the static obstacles (built once)."""
        if index not in self.single_arm_worlds:
            self.single_arm_worlds[index] = self.build_solo(index)
        return self.single_arm_worlds[index]

    def build(self, index: int) -> PreparedProblem:
        self._before_roadmaps()
        return super().build(index)

    def sample_roadmaps(self) -> None:
        self._before_roadmaps()
        super().sample_roadmaps()

    def _before_roadmaps(self) -> None:
        for agent in range(len(self.world.arms)):  # built first: they must not shift the roadmaps' samples
            self.solo_world(agent)
        if not self._builders:
            torch.manual_seed(self.config.search.seed)  # right before the roadmaps are sampled

    def _cost_models(self) -> dict:
        if self.config.cost not in self._costs:
            self._costs[self.config.cost] = {
                agent: make_agent_cost(self.world, self.solo_world(agent), arm, self.config)
                for agent, arm in enumerate(self.world.arms)}
        return self._costs[self.config.cost]

    def _build(self, index: int) -> PreparedProblem:
        compiled: Compiled = self.skeletons[index]
        nodes, end = {}, {}  # (op, option, agent) -> (entry, exit) on that agent's roadmap
        for agent, agent_ops in enumerate(compiled.agent_ops):
            forced, cursor = self.forced_index[index][agent], 1
            exits, links = [forced[0]], []  # the direct transits: each anchor to the next ones
            for op in agent_ops:
                anchors = [(forced[cursor + 2 * o], forced[cursor + 2 * o + 1]) for o in range(len(op.traces))]
                nodes.update({(op.index, o, agent): anchor for o, anchor in enumerate(anchors)})
                links += [(a, entry) for a in exits for entry, _ in anchors]
                exits, cursor = [exit_ for _, exit_ in anchors], cursor + 2 * len(anchors)
            end[agent] = forced[cursor]
            self._builders[agent].link(links + [(a, end[agent]) for a in exits])
            self.geometry[agent] = self._builders[agent].geometry
        modes = compiled.modes
        handover = {op.action.id for op in compiled.ops if op.exchange}
        prims = {op.index: [self._primitive(op, o, nodes, modes.ignore_members[op.index],
                                            timed=op.action.id not in handover)
                            for o in range(len(op.traces))] for op in compiled.ops}
        built = [self._agent_spec(index, agent, nodes, end, prims) for agent in range(len(self.geometry))]
        if isinstance(modes.modes, EffectModeMap):  # scenes without objects have a single mode
            dead = self._dead_ends(compiled, [spec for spec, _ in built])
            repaired = set()
            for dead_stage in dead:
                spec, static = built[dead_stage.agent]
                if self._repair(dead_stage, spec, static, modes, prims):
                    repaired.add(dead_stage.agent)
            for agent in repaired:
                self.geometry[agent] = self._builders[agent].geometry
                built[agent] = self._agent_spec(index, agent, nodes, end, prims)
            if repaired:
                dead = self._dead_ends(compiled, [spec for spec, _ in built])
            if dead:
                raise DeadEndError(tuple(dead_stage.dead_end for dead_stage in dead))
        specs, statics = [spec for spec, _ in built], [static for _, static in built]
        problem = Problem(agents=specs, modes=modes.modes, config=self.config, members=modes.members)
        return problem, self.fk_spheres, statics

    def _agent_spec(self, index: int, agent: int, nodes: dict, end: dict, prims: dict):
        """One robot's AgentSpec for skeleton `index` on its current roadmap, and its static validity."""
        compiled: Compiled = self.skeletons[index]
        modes, geometry = compiled.modes, self.geometry[agent]
        source = geometry.spheres.skeleton_view()
        count = len(compiled.agent_ops[agent]) + 1
        stage_modes = (modes.modes.stage_modes(agent, count) if isinstance(modes.modes, EffectModeMap)
                       else [None] * count)
        stages = []
        for stage, op in enumerate(compiled.agent_ops[agent]):
            if op.kind in ("pick", "transfer") and agent == op.agent:
                build_held_pools(source, op.index, prims[op.index][0].grasp_pose, prims[op.index][0].held_spheres,
                                 self.config.table.held_geometry_tolerance)
            goals = frozenset(nodes[(op.index, o, agent)][0] for o in range(len(op.traces)))
            stages.append(Stage(goals=goals, manips=tuple(prims[op.index]), requires=frozenset(op.requires),
                                deadline=op.action.due, chained=op.chained, modes=stage_modes[stage]))
        stages.append(Stage(goals=frozenset((end[agent],)), modes=stage_modes[-1]))
        static = dataclasses.replace(
            geometry.static, held_objects={op.index: op.obj for op in compiled.ops if op.obj is not None})
        validity = build_mode_validity(source, [m.spheres for m in modes.members], modes.mode_members,
                                       modes.held_by_mode[agent], static,
                                       self.config.preflight.allowed_object_penetration)
        spec = AgentSpec(agent=agent, roadmap=geometry.roadmap, start_node=self.forced_index[index][agent][0],
                         stages=tuple(stages), cost=self._cost_models()[agent], spheres=source, validity=validity)
        return spec, static

    def _dead_ends(self, compiled: Compiled, specs: list) -> list[_DeadStage]:
        """Every robot's steps that no roadmap path covers (each checked on its own)."""
        out = []
        for spec, robot in zip(specs, (r.id for r in self.scene.robots), strict=True):
            names = [op.action.id for op in compiled.agent_ops[spec.agent]] + [None]  # None: the final configuration
            out += [_DeadStage(DeadEnd(robot, names[index], names[index - 1] if index else None),
                               spec.agent, index, tuple(sources))
                    for index, sources in unreachable_stages(spec)]
        return out

    def _repair(self, dead: _DeadStage, spec: AgentSpec, static, modes, prims: dict) -> bool:
        """Connect a dead stage to the end of the previous one on its robot's roadmap, in one of
        the modes it can occur in, as that mode's validity judges it (ModeChecks). Modes with
        more objects resting go first: a path clear of them is clear in every mode resting a
        subset of them (in an assembly, the earlier ones). False if no mode yields a path."""
        stage = spec.stages[dead.stage]
        for mode in sorted(stage.modes, key=lambda m: -len(modes.mode_members[m])):
            usable, enabled = spec.usable([mode])
            usable = usable.tolist()
            sources = [node for node in dead.sources if usable[node]]
            goals = [goal for goal in stage.goals if usable[goal]]
            if not sources or not goals:
                continue  # an endpoint itself collides in this mode
            near_goals = [node for node, reached in enumerate(spec.roadmap.reachable(goals, enabled)) if reached]
            op = modes.held_by_mode[spec.agent].get(mode)  # absent: holds nothing
            held = None if op is None else (op, prims[op][0].grasp_pose, prims[op][0].held_spheres)
            checks = ModeChecks(static, lambda q: self.fk_spheres(spec.agent, q),
                                [modes.members[m].spheres for m in modes.mode_members[mode]], held,
                                self.config.preflight.allowed_object_penetration)
            with phase("build/dead-end-repair"):
                if any(self._builders[spec.agent].connect(node, near_goals, checks.configs, checks.edges)
                       for node in sources):
                    return True
        return False

    def _primitive(self, op: Op, option: int, nodes: dict, ignore, timed: bool) -> ManipPrimitive:
        """`timed`: the op is its action's only op, so the action's min_duration applies to it."""
        trace, events = op.traces[option]
        kwargs = {}
        if op.obj is not None:
            attach = next((e.tick for e in events if e.kind == "attach"), None)
            detach = next((e.tick for e in events if e.kind == "detach"), None)
            kwargs = dict(held_spheres=object_spheres(self.world, op.obj), grasp_pose=op.grasp,
                          held_range=(attach if attach is not None else 0,
                                      detach if detach is not None else trace.shape[0]),
                          ignore_members=ignore)
        if len(op.participants) > 1:
            kwargs.update(participants=op.participants, participant_dofs=op.dofs,
                          participant_entries=tuple(nodes[(op.index, option, a)][0] for a in op.participants),
                          participant_exits=tuple(nodes[(op.index, option, a)][1] for a in op.participants))
        min_duration = op.action.min_duration if timed else 0.0
        paced = op.action.paced and timed
        if bool((trace == trace[0]).all()):
            min_duration, paced = max(min_duration, HOLD_SECONDS, sum(e.duration for e in events)), False
        entry, exit_ = nodes[(op.index, option, op.agent)]
        return ManipPrimitive(agent=op.agent, op=op.index, entry_node=entry, exit_node=exit_, q_trace=trace,
                              min_duration=min_duration, paced=paced, events=events, exchange_ops=op.exchange,
                              **kwargs)

