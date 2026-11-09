# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The rebuild refiner: re-solve on a small roadmap built around the current plan.

The roadmap keeps the nodes the plan visits and adds shortcuts harvested from it. An
optimizing LaCAM search on it can find better coordination than local edits can.
"""
from __future__ import annotations

import dataclasses
import math
from itertools import groupby
from typing import Optional

import torch

from cuarms.preflight import PreflightError
from cuarms.problem import (
    AgentSpec,
    FkFn,
    Problem,
    ManipPrimitive,
    SphereSource,
    Validity,
)
from cuarms.profiling import phase
from cuarms.refine.loop import Loop, Step, StepResult, run_refiners
from cuarms.refine.moves.base import travel_windows
from cuarms.refine.moves.shortcut import enumerate_chords
from cuarms.refine.state import RefineState
from cuarms.refine.stats import (
    SOLVE_GIVE_UP,
    RefineStats,
    bump,
    plan_cost,
    refine_enabled,
    solve_time_limit,
)
from cuarms.roadmap import (
    Roadmap,
    ValidityFn,
    edge_tick_samples_inclusive,
    mirrored_edges,
)
from cuarms.segments import (
    Hold,
    ManipSeg,
    Segment,
    segment_end_node,
    sequence_boundaries,
)
from cuarms.solve import Result, solve
from cuarms.spheres import build_held_pools
from cuarms.table import _PrebuiltSlotStore
from cuarms.validity import (
    TraversalExemption,
    build_held_scene_validity,
    build_validity,
)


_PlansWithShortcuts = list[
    tuple[list[Segment], list[tuple[int, torch.Tensor, int]]]
]


def _window_endpoint_nodes(problem, robot, sequence, first, last):
    """Return roadmap endpoints for one travel window."""
    spec = problem.agents[robot]
    bounds = sequence_boundaries(problem, robot, sequence)
    prev_node, next_node = spec.start_node, None
    for segment, seg_first, seg_last in zip(sequence, bounds, bounds[1:]):
        if seg_last <= first and isinstance(segment, ManipSeg):
            prev_node = segment.prim.exit_of(robot)
        if seg_first >= last:
            if isinstance(segment, ManipSeg):
                next_node = segment.prim.entry_of(robot)
            break
    if next_node is None:  # window runs to the plan end
        next_node = segment_end_node(sequence[-1], spec)
        if next_node is None:
            return None, None
    return prev_node, next_node


def _harvest_shortcuts(problem, state, robot):
    """Seed each travel window with its best-saving chord's endpoints."""
    sequence = state.sequences[robot]
    out = []
    windows = travel_windows(problem, robot, sequence)
    for chords in enumerate_chords(problem, state, robot, windows, {}):
        if chords.t_i.numel() == 0:
            continue
        from_node, to_node = _window_endpoint_nodes(
            problem, robot, sequence, chords.first, chords.last
        )
        if from_node is None:
            continue
        best = int(chords.saving.argmax())
        path = state.plan.paths[robot][chords.first : chords.last]
        waypoints = path[
            torch.tensor(
                [int(chords.t_i[best]), int(chords.t_j[best])], dtype=torch.long
            )
        ]
        out.append((from_node, waypoints, to_node))
    return out


def _manip_stage(spec, prim) -> int:
    """The stage a primitive realizes, keyed by operation."""
    return next(s for s, stage in enumerate(spec.stages) if stage.op == prim.op)


def _stage_steps(problem, sequences):
    """The committed plan's joint stage counts as a tick step function
    [(first_tick, counts)]: a manip advances its agent's count the tick AFTER
    its completion (assemble_segments' completion tick + 1, the member-window
    convention); travel stages never change the world mode, so manip
    completions are the only breakpoints."""
    events = []
    for agent, sequence in enumerate(sequences):
        spec = problem.agents[agent]
        bounds = sequence_boundaries(problem, agent, sequence)
        for segment, last in zip(sequence, bounds[1:]):
            if isinstance(segment, ManipSeg):
                events.append((last, agent, _manip_stage(spec, segment.prim) + 1))
    counts = [0] * len(problem.agents)
    steps = [(0, tuple(counts))]
    for tick, same_tick in groupby(sorted(events), key=lambda event: event[0]):
        for _, agent, count in same_tick:
            counts[agent] = max(counts[agent], count)
        steps.append((tick, tuple(counts)))
    return steps


def _modes_between(problem, robot, steps, first, last, own):
    """Return mapped world modes over ticks [first, last]."""
    out = set()
    for at, (tick, counts) in enumerate(steps):
        until = steps[at + 1][0] if at + 1 < len(steps) else last + 1
        if tick > last or until <= first:
            continue
        probe = list(counts)
        if own is not None:
            probe[robot] = own
        mode = problem.modes.mode_of_or_none(tuple(probe))
        if mode is not None:
            out.add(mode)
    return out


def visited_node_path(problem, robot, sequence, steps=None):
    """(nodes, traveled, modes, occupied) the committed plan visits, or None
    on off-roadmap segments (a prior Free splice) — the rebuild needs full
    node provenance. traveled[i] flags hop i as motion the plan PERFORMS
    (Edge/Hold); manip entry/exit hops are new straight-chord geometry, not
    committed motion. modes[i] is the set of world modes the plan traverses
    hop i in and occupied[i] the modes it STANDS at nodes[i] in, both read
    off the joint schedule (steps = _stage_steps: peer manips flip the world
    mode mid-plan) at the hop's own ticks; steps=None skips attribution
    (provenance-only callers)."""
    spec = problem.agents[robot]
    bounds = sequence_boundaries(problem, robot, sequence)
    own = 0

    def modes_at(first, last):
        if steps is None:
            return set()
        return _modes_between(problem, robot, steps, first, last, own)

    path = [[spec.start_node, False, set(), modes_at(0, 0)]]
    for segment, first, last in zip(sequence, bounds, bounds[1:]):
        if isinstance(segment, ManipSeg):
            path.append(
                [segment.prim.entry_of(robot), False, set(), modes_at(first, first)]
            )
            own = (
                None if len(segment.prim.participants) > 1
                else _manip_stage(spec, segment.prim) + 1
            )
            path.append([segment.prim.exit_of(robot), False, set(),
                         modes_at(first + segment.prim.ticks - 1, last - 1)])
        else:
            node = segment_end_node(segment, spec)
            if node is None:  # off-roadmap Hold or Free
                return None
            span = modes_at(first, last - 1)
            still = span if isinstance(segment, Hold) else modes_at(last - 1, last - 1)
            path.append([node, True, span, still])
    keep = [path[0]]
    for entry in path[1:]:
        if entry[0] == keep[-1][0]:
            keep[-1][3] |= entry[3]  # revisit without motion: union occupancy
        else:
            keep.append(entry)
    return ([n for n, _, _, _ in keep], [t for _, t, _, _ in keep],
            [m for _, _, m, _ in keep], [o for _, _, _, o in keep])


def _hops_fn(slot: float, max_d: float, spec):
    """The edge subdivision rule: equal pieces <= max_d radians, or — slot > 0
    — equal-TIME pieces <= slot seconds of the agent's own velocity-limited
    segment time, so the re-solve's rounds currency tracks retimed seconds."""
    if slot > 0.0:
        return lambda qa, qb: max(
            1, int(math.ceil(float(spec.cost.segment_time(qa, qb)) / slot))
        )
    return lambda qa, qb: max(1, int(math.ceil(float((qb - qa).norm()) / max_d)))


class _SubroadmapBuilder:
    """Build a remapped roadmap with subdivided edges. exempt maps each
    committed-plan hop to the world modes the incumbent traverses it in at
    the plan's own tick schedule (empty set = statics-only exemption);
    exempt_nodes maps the hops' interior subdivision nodes to the same modes,
    and committed endpoint nodes to the modes the plan stands at them in (a
    parent verdict can carry app-side contact exemptions a bare
    re-derivation loses)."""

    def __init__(self, source_nodes: torch.Tensor, hops_fn) -> None:
        self.configs: list[torch.Tensor] = []
        self.remap: dict[int, int] = {}
        self.pairs: set[tuple[int, int]] = set()
        self.exempt: dict[tuple[int, int], set[int]] = {}
        self.exempt_nodes: dict[int, set[int]] = {}
        self.max_hop = 0.0
        self._source = source_nodes
        self._hops = hops_fn

    def node(self, old_id: int) -> int:
        if old_id not in self.remap:
            self.remap[old_id] = len(self.configs)
            self.configs.append(self._source[old_id])
        return self.remap[old_id]

    def _link(self, a: int, b: int, exempt: bool, modes: set[int]) -> None:
        if a != b:
            pair = (min(a, b), max(a, b))
            self.pairs.add(pair)
            if exempt:
                self.exempt.setdefault(pair, set()).update(modes)

    def add_subdivided_edge(
        self, u: int, v: int, exempt: bool = False, modes: set[int] = frozenset()
    ) -> None:
        qa, qb = self.configs[u], self.configs[v]
        hops = self._hops(qa, qb)
        self.max_hop = max(self.max_hop, float((qb - qa).norm()) / hops)
        prev = u
        for k in range(1, hops):
            self.configs.append(qa + (qb - qa) * (k / hops))
            interior = len(self.configs) - 1
            if exempt and modes:
                self.exempt_nodes.setdefault(interior, set()).update(modes)
            self._link(prev, interior, exempt, modes)
            prev = interior
        self._link(prev, v, exempt, modes)

    def add_waypoint(self, q: torch.Tensor) -> int:
        self.configs.append(q)
        return len(self.configs) - 1


def _build_subgraph(problem, robot, sequence, shortcuts, hops_fn, steps):
    """Build the robot's committed path and shortcut subgraph."""
    spec = problem.agents[robot]
    visited = visited_node_path(problem, robot, sequence, steps)
    if visited is None:
        return None
    node_path, traveled, modes, occupied = visited
    builder = _SubroadmapBuilder(spec.roadmap.nodes, hops_fn)
    builder.node(node_path[0])  # single-node paths never enter the hop loop
    for node, occ in zip(node_path, occupied):
        if occ:
            builder.exempt_nodes.setdefault(builder.node(node), set()).update(occ)
    for u, v, plan_motion, hop_modes in zip(
        node_path, node_path[1:], traveled[1:], modes[1:]
    ):
        builder.add_subdivided_edge(
            builder.node(u), builder.node(v), exempt=plan_motion, modes=hop_modes
        )
    for from_node, waypoints, to_node in shortcuts:
        prev = builder.node(from_node)
        for w in waypoints:
            w_idx = builder.add_waypoint(w)
            builder.add_subdivided_edge(prev, w_idx)
            prev = w_idx
        builder.add_subdivided_edge(prev, builder.node(to_node))
    return builder


def _finish_roadmap(builder, ticks, validity):
    """(Roadmap, remap), or None when validation empties the graph. New edges
    validate at their tick samples; committed hops (builder.exempt) are kept
    unchecked — re-validating them at new sample offsets can flip a verdict
    and drop the incumbent out of its own subproblem. Member verdicts get the
    mode-scoped analogue in _fill_small_pools."""
    nodes = torch.stack(builder.configs)
    if not builder.pairs:
        empty = torch.zeros(0, dtype=torch.long)
        edge_ticks = torch.zeros(0, ticks, nodes.shape[1], dtype=torch.float32)
        return Roadmap(nodes, empty, empty.clone(), edge_ticks), builder.remap
    pairs = sorted(builder.pairs)
    p_from = torch.tensor([u for u, v in pairs], dtype=torch.long)
    p_to = torch.tensor([v for u, v in pairs], dtype=torch.long)
    inclusive = edge_tick_samples_inclusive(nodes[p_from], nodes[p_to], ticks)
    ok = torch.tensor([p in builder.exempt for p in pairs], dtype=torch.bool)
    fresh = ~ok
    if bool(fresh.any()):
        samples = inclusive[fresh]
        ok[fresh] = (
            validity(samples.reshape(-1, nodes.shape[1]))
            .cpu()
            .reshape(samples.shape[0], -1)
            .all(dim=1)
        )
    if not bool(ok.any()):
        return None
    p_from, p_to, inclusive = p_from[ok], p_to[ok], inclusive[ok]
    return Roadmap(nodes, *mirrored_edges(p_from, p_to, inclusive)), builder.remap


def _remap_prim(prim, remaps, clones, meta):
    """Clone one primitive onto the subproblem roadmaps, every participant's
    endpoints through its OWN node remap; None when an endpoint is off its
    remap (a pair drop is a counted skip — the id-keyed memo makes the clone
    ONE object aliased into every participant's remapped chain, preserving
    the eq=False identity coupling)."""
    if id(prim) in clones:
        return clones[id(prim)]
    endpoints = [
        (remaps[a].get(prim.entry_of(a)), remaps[a].get(prim.exit_of(a)))
        for a in prim.participants
    ]
    if any(node is None for pair in endpoints for node in pair):
        if len(prim.participants) > 1 and meta is not None:
            bump(meta, "coupled_rebuild_skips")
        clone = None
    else:
        multi = dict(
            participant_entries=tuple(e for e, _ in endpoints),
            participant_exits=tuple(x for _, x in endpoints),
        ) if prim.participant_dofs else {}
        clone = dataclasses.replace(
            prim, entry_node=endpoints[0][0], exit_node=endpoints[0][1], **multi
        )
    clones[id(prim)] = clone
    return clone


def _traversal_exemption(builder, roadmap) -> TraversalExemption:
    """Collect one robot's member-validity exemptions — the committed hops'
    (edge, mode) pairs plus the exempt nodes (hop interiors and occupied
    endpoints) — in the FINAL roadmap numbering (fresh-pair filtering shifts
    edge ids; the mirrored second half repeats the undirected order)."""
    node = [(n, mode) for n, modes in sorted(builder.exempt_nodes.items())
            for mode in sorted(modes)]
    undirected = roadmap.num_edges // 2
    edge = []
    for j in range(undirected):
        pair = (int(roadmap.edge_from[j]), int(roadmap.edge_to[j]))
        for mode in sorted(builder.exempt.get(pair, ())):
            edge.extend([(j, mode), (j + undirected, mode)])

    def pairs(entries: list) -> torch.Tensor:
        return torch.tensor(entries, dtype=torch.long).reshape(-1, 2)

    return TraversalExemption(node=pairs(node), edge=pairs(edge))


def _remap_stages(spec, remaps, clones, meta=None):
    """Remap one agent's stages onto the subproblem roadmaps (pass 2 of
    _rebuild_problem: every remap is in scope for shared pair prims)."""
    remap = remaps[spec.agent]
    stages = []
    for stage in spec.stages:
        if stage.manips:
            prims = tuple(
                clone for prim in stage.manips
                if (clone := _remap_prim(prim, remaps, clones, meta)) is not None
            )
            if not prims:
                return None
            stages.append(dataclasses.replace(
                stage, goals=frozenset(p.entry_of(spec.agent) for p in prims),
                manips=prims, manip=None,
            ))
        else:
            visited = [g for g in stage.goals if g in remap]
            if not visited:
                return None
            stages.append(dataclasses.replace(
                stage, goals=frozenset(remap[g] for g in visited),
            ))
    return tuple(stages)


def _rebuild_problem(problem, sequences, plans_shortcuts, validity,
                     slot_seconds=None, max_edge=None, meta=None):
    """Build a roadmap restricted to the incumbent path and shortcuts. Two
    passes: every robot's roadmap + node remap first, THEN stage remapping —
    a shared pair prim's clone needs every participant's remap in scope.
    Losing a pair participant rejects the whole attempt (counted skip),
    never a partial-team rebuild."""
    base_cfg = problem.config
    refine_cfg = base_cfg.refine
    slot = refine_cfg.rebuild_slot_seconds if slot_seconds is None else slot_seconds
    max_d = refine_cfg.rebuild_max_edge_distance if max_edge is None else max_edge
    steps = _stage_steps(problem, sequences)
    builders = []
    for robot, (sequence, shortcuts) in enumerate(plans_shortcuts):
        builder = _build_subgraph(
            problem, robot, sequence, shortcuts,
            _hops_fn(slot, max_d, problem.agents[robot]), steps,
        )
        if builder is None:  # node provenance lost (off-roadmap segment)
            if meta is not None and problem.agents[robot].in_pair:
                bump(meta, "coupled_rebuild_skips")
            return None
        builders.append(builder)
    if slot > 0.0:
        # One problem shares ticks_per_edge, so size it for the longest hop.
        max_edge_distance = max(
            max(b.max_hop for b in builders), base_cfg.roadmap.tick_step
        )
    else:
        max_edge_distance = max_d
    small_road_cfg = dataclasses.replace(
        base_cfg.roadmap, max_edge_distance=max_edge_distance
    )
    roadmaps, remaps, exemptions = [], [], []
    for robot in range(problem.num_agents):
        built = _finish_roadmap(
            builders[robot], small_road_cfg.ticks_per_edge, validity[robot]
        )
        if built is None:
            return None
        roadmaps.append(built[0])
        remaps.append(built[1])
        exemptions.append(_traversal_exemption(builders[robot], built[0]))
    clones: dict[int, Optional[ManipPrimitive]] = {}
    specs = []
    for robot, spec in enumerate(problem.agents):
        stages = _remap_stages(spec, remaps, clones, meta)
        if stages is None:
            return None
        specs.append(
            AgentSpec(
                agent=robot,
                roadmap=roadmaps[robot],
                start_node=remaps[robot][spec.start_node],
                stages=stages,
                cost=spec.cost,
                spheres=None,  # pools + validity: _fill_small_pools
                validity=None,
                yield_node=(
                    None
                    if spec.yield_node is None
                    else remaps[robot].get(spec.yield_node)
                ),
            )
        )
    small = Problem(
        agents=specs,
        modes=problem.modes,
        config=dataclasses.replace(base_cfg, roadmap=small_road_cfg),
        members=problem.members,
        extra_requires=problem.extra_requires,
    )
    return small, remaps, exemptions


def _fill_small_pools(small, source_problem, fk, validity, exempt=None) -> int:
    """Build sphere pools and validity for each subproblem roadmap; return
    how many member verdicts the traversal exemptions forced TRUE.

    Mode membership comes from the SOURCE problem: the subproblem's stages are
    remapped and cannot reconstruct it. exempt (per robot, None = skip) keeps
    the incumbent traversable: fresh member verdicts at resubdivided probe
    positions may flip motion the plan already performs — the member analogue
    of _finish_roadmap's static exempt-hop rule."""
    mode_members = (
        source_problem.mode_members() if source_problem.members else None
    )
    num_modes = source_problem.modes.num_modes
    overridden = 0
    for robot, spec in enumerate(small.agents):
        roadmap = spec.roadmap
        ticks = roadmap.ticks_per_edge
        flat = torch.cat(
            [roadmap.nodes, roadmap.edge_samples(slice(None)).reshape(-1, roadmap.dof)]
        )
        with phase("rebuild/pools/fk"):
            spheres, tools = fk(robot, flat)
        v = roadmap.num_nodes
        source = SphereSource(
            node_spheres=spheres[:v],
            edge_spheres=spheres[v:].reshape(
                roadmap.num_edges, ticks, spheres.shape[1], 4
            ),
            node_tool=tools[:v],
            edge_tool=tools[v:].reshape(roadmap.num_edges, ticks, 7),
        )
        held_by_mode = {
            mode: op
            for (agent, mode), op in source_problem.modes.held.items()
            if agent == robot
        }
        carried_ops = {op for op in held_by_mode.values() if op is not None}
        built: dict = {}  # op -> the prim whose grasp composed its pools
        with phase("rebuild/pools/held"):
            for stage in spec.stages:
                for prim in stage.manips:
                    if prim.op in carried_ops and prim.held_spheres is not None:
                        first = built.setdefault(prim.op, prim)
                        assert torch.equal(prim.grasp_pose, first.grasp_pose), (
                            f"op {prim.op}: alternative realizations disagree"
                            " on the grasp"
                        )
                        if first is prim:
                            build_held_pools(
                                source,
                                prim.op,
                                prim.grasp_pose,
                                prim.held_spheres,
                                small.config.table.held_geometry_tolerance,
                            )
        spec.spheres = source
        with phase("rebuild/pools/validity"):
            held_scene = None
            if carried_ops:
                if getattr(validity[robot], "held", None) is None:
                    raise PreflightError(
                        f"agent {robot} rebuild has held operations but no fixed-scene query"
                    )
                held_scene = build_held_scene_validity(
                    source, held_by_mode, validity[robot]
                )
            spec.validity = build_validity(
                source,
                [member.spheres for member in source_problem.members],
                mode_members or [[] for _ in range(num_modes)],
                held_by_mode,
                source_problem.config.preflight.allowed_object_penetration,
                held_scene=held_scene,
            )
        if exempt is not None and exempt[robot] is not None:
            overridden += exempt[robot].apply(spec.validity)
    return overridden


def _subproblem_search_config(small, config, seed: int, time_limit) -> Problem:
    """Apply rebuild-specific search settings to a subproblem."""
    search = dataclasses.replace(
        small.config.search,
        seed=seed,
        time_limit=1e9 if time_limit is None else time_limit,
        horizon=config.rebuild_horizon,
        prebuilt_table=True,
        select=dataclasses.replace(
            small.config.search.select, k_top=config.rebuild_k_top
        ),
    )
    if config.rebuild_rank:
        search = dataclasses.replace(
            search,
            rank=dataclasses.replace(search.rank, policy=config.rebuild_rank),
        )
    if config.rebuild_optimize:
        search = dataclasses.replace(
            search, optimize=True,
            optimize_weight=config.rebuild_optimize_weight,
        )
    return dataclasses.replace(
        small, config=dataclasses.replace(small.config, search=search)
    )


@dataclasses.dataclass(frozen=True)
class _PreparedRebuild:
    state: RefineState
    plans_shortcuts: _PlansWithShortcuts
    slot_seconds: float
    max_edge: float
    problem: Problem
    member_exempt: int
    prebuilt_slots: _PrebuiltSlotStore


class RebuildRefiner:
    """Rebuild the roadmap to (committed paths + harvested shortcuts), then
    re-solve it with LaCAM; an accepted pass swaps the subproblem in as the
    working problem so later passes refine its fine waypoints."""

    label = "rebuild"
    log_stem = "rebuild"
    needs_times = False
    eager_moves = ("rebuild",)

    def __init__(
        self, problem: Problem, fk: FkFn, validity: list[ValidityFn],
    ) -> None:
        assert fk is not None and validity is not None
        self.config = problem.config.refine
        self.fk = fk
        self.validity = validity
        self.solve_seed = problem.config.search.seed
        self.misses = 0
        self.slot_seconds = self.config.rebuild_slot_seconds
        self.max_edge = self.config.rebuild_max_edge_distance
        self._last_search_finished = False
        self._harvest_cache: Optional[
            tuple[RefineState, _PlansWithShortcuts, int]
        ] = None
        self._prepared: Optional[_PreparedRebuild] = None

    def _harvest(self, state: RefineState) -> tuple[_PlansWithShortcuts, int]:
        """Reuse shortcuts while repeated passes share one incumbent."""
        cached = self._harvest_cache
        if cached is not None and cached[0] is state:
            return cached[1], cached[2]
        plans_shortcuts = []
        shortcut_count = 0
        for robot in range(state.problem.num_agents):
            shortcuts = _harvest_shortcuts(state.problem, state, robot)
            shortcut_count += len(shortcuts)
            plans_shortcuts.append((state.sequences[robot], shortcuts))
        self._harvest_cache = (state, plans_shortcuts, shortcut_count)
        return plans_shortcuts, shortcut_count

    def _anneal(self) -> None:
        """Halve active granularity down to its configured floor."""
        floor = self.config.rebuild_anneal
        if self.slot_seconds > 0.0:
            finer = max(floor, self.slot_seconds / 2)
            changed = finer < self.slot_seconds
            self.slot_seconds = finer
        else:
            finer = max(floor, self.max_edge / 2)
            changed = finer < self.max_edge
            self.max_edge = finer
        if changed:
            self.misses = 0
            self._prepared = None

    def _can_anneal(self) -> bool:
        floor = self.config.rebuild_anneal
        if floor <= 0.0:
            return False
        active = self.slot_seconds if self.slot_seconds > 0.0 else self.max_edge
        return active > floor

    def header(self) -> dict:
        return {"algo": "rebuild"}

    def bound_is_certificate(self) -> bool:
        return True

    def exhausted(self, loop: Loop) -> bool:
        return False

    def on_accept(self, loop: Loop, step: Step, own: bool) -> None:
        self.misses = 0
        self._harvest_cache = None
        self._prepared = None

    def _prepare(
        self,
        state: RefineState,
        working: Problem,
        sequences: list[list[Segment]],
        plans_shortcuts: _PlansWithShortcuts,
        meta: dict,
    ) -> Optional[_PreparedRebuild]:
        cached = self._prepared
        if (
            cached is not None
            and cached.state is state
            and cached.plans_shortcuts is plans_shortcuts
            and cached.slot_seconds == self.slot_seconds
            and cached.max_edge == self.max_edge
        ):
            return cached
        self._prepared = None
        assert state.problem is working
        with phase("rebuild/build"):
            built = _rebuild_problem(
                working, sequences, plans_shortcuts, self.validity,
                slot_seconds=self.slot_seconds, max_edge=self.max_edge,
                meta=meta,
            )
        if built is None:
            return None
        small, _, exemptions = built
        with phase("rebuild/pools"):
            exempted = _fill_small_pools(
                small, working, self.fk, self.validity, exempt=exemptions,
            )
        with phase("rebuild/prebuilt"):
            prebuilt_slots = _PrebuiltSlotStore.prepare(
                small.agents, small.config.table
            )
        prepared = _PreparedRebuild(
            state,
            plans_shortcuts,
            self.slot_seconds,
            self.max_edge,
            small,
            exempted,
            prebuilt_slots,
        )
        self._prepared = prepared
        return prepared

    def step(self, loop: Loop) -> StepResult:
        incumbent = loop.incumbent
        working, sequences = incumbent.problem, incumbent.sequences
        if self.misses and self._last_search_finished and self._can_anneal():
            self._anneal()
        with phase("rebuild/harvest"):
            plans_shortcuts, shortcut_count = self._harvest(incumbent.state)
        if (shortcut_count == 0 and self.misses >= SOLVE_GIVE_UP
                and not self._can_anneal()):
            return StepResult("rebuild", proposed=shortcut_count, exhausted=True)
        build_meta: dict = {}  # conditional keys (coupled_rebuild_skips)
        prepared = self._prepare(
            incumbent.state, working, sequences, plans_shortcuts, build_meta
        )
        if prepared is None:
            return StepResult("rebuild", proposed=shortcut_count, exhausted=True,
                              meta=build_meta)
        self.solve_seed += 1
        small = _subproblem_search_config(
            prepared.problem, self.config, self.solve_seed,
            solve_time_limit(self.config, loop.started),
        )
        with phase("rebuild/solve"):
            try:
                fresh = solve(
                    small,
                    fk_spheres=None,
                    verbose=False,
                    prebuilt_slots=prepared.prebuilt_slots,
                )
            except PreflightError as error:
                loop.log.write({"type": "preflight_miss", "iteration": loop.iteration,
                                "error": str(error)})
                return StepResult("rebuild", proposed=shortcut_count, exhausted=True)
        self.misses += 1
        self._last_search_finished = fresh.stats.termination != "timeout"
        step = None
        if fresh.stats.solved:
            step = Step(
                problem=small,
                sequences=[list(seq) for seq in fresh.segments],
                plan=fresh.plan,
                cost=plan_cost(small, fresh.plan),
                rounds=fresh.rounds,
                solve_stats=fresh.stats,
            )
        meta = {
            "termination": fresh.stats.termination,
            "search_seconds": round(fresh.stats.search_seconds, 4),
            "last_improvement_seconds": round(
                fresh.stats.last_improvement_seconds, 4
            ),
            **build_meta,
        }
        if prepared.member_exempt:
            meta["member_exempt"] = prepared.member_exempt
        if self.config.rebuild_anneal > 0:
            meta["granularity"] = round(
                self.slot_seconds if self.slot_seconds > 0 else self.max_edge, 4)
        return StepResult(
            "rebuild", step=step, proposed=shortcut_count,
            certified=int(fresh.stats.solved), meta=meta,
        )


def rebuild_supported(problem: Problem, fk, validity, verbose: bool) -> bool:
    """Return whether rebuild has the required callbacks and mode map."""
    if problem.members and not problem.modes.mode_of_stages:
        if verbose:
            print(
                "rebuild) member domain with an unreconstructable mode map"
                " (override ModeMap) — skipped"
            )
        return False
    return fk is not None and validity is not None


def refine_rebuild(
    problem: Problem,
    result: Result,
    fk: Optional[FkFn] = None,
    validity: Optional[list[ValidityFn]] = None,
    run_id: str = "",
    verbose: bool = True,
) -> tuple[Result, RefineStats]:
    """Run the rebuild refiner directly."""
    config = problem.config.refine
    if not refine_enabled(config, result):
        return result, RefineStats()
    if not rebuild_supported(problem, fk, validity, verbose):
        return result, RefineStats()
    return run_refiners(problem, result, [RebuildRefiner(problem, fk, validity)],
                        fk=fk, validity=validity, run_id=run_id, verbose=verbose)
