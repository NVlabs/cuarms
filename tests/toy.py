# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Toy planar world for behavioral tests.

Robots are single spheres of radius RADIUS whose (x, y) position IS the
configuration (dof = 2). Node/edge/manip spheres derive from configs by the
same rule, so every collision the table should catch is independently
checkable on the final paths with plain geometry.
"""
from __future__ import annotations

import torch

from cuarms.config import (
    BeamConfig,
    CostConfig,
    Config,
    RoadmapConfig,
    SearchConfig,
    SelectConfig,
)
from cuarms.cost import CostModel
from cuarms.problem import (
    AgentSpec,
    Problem,
    ManipPrimitive,
    ModeMap,
    SphereSource,
    Stage,
    Validity,
)
from cuarms.roadmap import Roadmap, build_roadmap
from cuarms.spheres import build_held_pools

RADIUS = 0.1
GRASP_DY = 0.2  # the held object rides this far above the robot sphere


def config_spheres(configs: torch.Tensor) -> torch.Tensor:
    """[..., 2] configs -> [..., 1, 4] spheres at (x, y, 0, RADIUS)."""
    centers = torch.cat([configs, torch.zeros(*configs.shape[:-1], 1)], dim=-1)
    radii = torch.full((*configs.shape[:-1], 1), RADIUS)
    return torch.cat([centers, radii], dim=-1).unsqueeze(-2)


def identity_tool_poses(configs: torch.Tensor) -> torch.Tensor:
    """[..., 2] configs -> [..., 7] poses at the config position, identity rot."""
    position = torch.cat([configs, torch.zeros(*configs.shape[:-1], 1)], dim=-1)
    quat = torch.zeros(*configs.shape[:-1], 4)
    quat[..., 0] = 1.0
    return torch.cat([position, quat], dim=-1)


def toy_fk(agent: int, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return config_spheres(q), identity_tool_poses(q)


def line_with_siding(num_line: int = 6, siding_at: int = 3) -> tuple[Roadmap, int]:
    """Nodes on a line (spacing 0.3) plus one siding above siding_at."""
    xs = torch.arange(num_line, dtype=torch.float32) * 0.3
    line = torch.stack([xs, torch.zeros(num_line)], dim=1)
    siding = torch.tensor([[0.3 * siding_at, 0.35]])
    forced = torch.cat([line, siding], dim=0)
    roadmap = build_roadmap(
        forced,
        torch.zeros((0, 2)),
        lambda q: torch.ones(q.shape[0], dtype=torch.bool),
        toy_roadmap_config(),
    )
    return roadmap, num_line  # siding node id == num_line


def toy_roadmap_config(**search_overrides) -> RoadmapConfig:
    return RoadmapConfig(num_nodes=0, knn=3, max_edge_distance=0.36, tick_step=0.09)


def toy_config(**search_overrides) -> Config:
    select = dict(k_top=8)
    search = dict(horizon=2, time_limit=10.0)
    for key, value in search_overrides.items():
        (select if key in ("k_top", "k_per_end") else search)[key] = value
    return Config(
        roadmap=toy_roadmap_config(),
        search=SearchConfig(
            beam=BeamConfig(width=16), select=SelectConfig(**select), **search
        ),
        # Toy tests plant exact makespan numbers: pin the mk-only regime so
        # their arithmetic is independent of the shipped default weights.
        cost=CostConfig(weights=(1.0, 0.0, 0.0)),
    )


def sphere_source(roadmap: Roadmap) -> SphereSource:
    return SphereSource(
        node_spheres=config_spheres(roadmap.nodes),
        edge_spheres=config_spheres(roadmap.edge_ticks),
        node_tool=identity_tool_poses(roadmap.nodes),
        edge_tool=identity_tool_poses(roadmap.edge_ticks),
    )


def all_valid(roadmap: Roadmap, num_modes: int = 1) -> Validity:
    return Validity(
        node=torch.ones((roadmap.num_nodes, num_modes), dtype=torch.bool),
        edge=torch.ones((roadmap.num_edges, num_modes), dtype=torch.bool),
    )


def agent_spec(roadmap: Roadmap, start: int, stages, config: Config,
               num_modes: int = 1, agent: int = 0) -> AgentSpec:
    return AgentSpec(
        agent=agent,
        roadmap=roadmap,
        start_node=start,
        stages=tuple(stages),
        cost=CostModel(config.cost, torch.ones(2)),
        spheres=sphere_source(roadmap),
        validity=all_valid(roadmap, num_modes),
    )


def find_edge(roadmap: Roadmap, source: int, target: int) -> int:
    return next(
        edge for edge in roadmap.out_edges[source] if int(roadmap.edge_to[edge]) == target
    )


def edge_seg(roadmap: Roadmap, source: int, target: int):
    """The source -> target roadmap edge as a plan segment."""
    from cuarms.candidates import Edge

    return Edge(find_edge(roadmap, source, target), target)


def held_grasp() -> tuple[torch.Tensor, torch.Tensor]:
    """Grasp pose (tool_from_object [7]) + object spheres ([1, 4]): a second
    robot-sized sphere GRASP_DY above the tool."""
    pose = torch.tensor([0.0, GRASP_DY, 0.0, 1.0, 0.0, 0.0, 0.0])
    spheres = torch.tensor([[0.0, 0.0, 0.0, RADIUS]])
    return pose, spheres


def lift_primitive(roadmap: Roadmap, anchor: int, op: int = 0, agent: int = 0,
                   min_duration: float = 0.0, events=()) -> ManipPrimitive:
    """3-tick lift-and-return at `anchor` (up 0.2, back down), nothing held."""
    anchor_q = roadmap.nodes[anchor]
    lift = anchor_q + torch.tensor([0.0, 0.2])
    return ManipPrimitive(
        agent=agent,
        op=op,
        entry_node=anchor,
        exit_node=anchor,
        q_trace=torch.stack([anchor_q, lift, anchor_q]),
        min_duration=min_duration,
        events=tuple(events),
    )


def static_validity(problem) -> list:
    """Per-agent app validity callbacks that accept every config."""
    class AllValid:
        def __call__(self, q):
            return torch.ones(q.shape[0], dtype=torch.bool)

        def held(self, _op, spheres):
            return torch.ones(spheres.shape[0], dtype=torch.bool)

        def held_obstacles(self, _op):
            return ()

    return [AllValid() for _ in range(problem.num_agents)]


def expand_node(search, config, stages, agent_order=None):
    """Expanded root HLNode at (config, stages) — the direct-LaCAM probe."""
    from cuarms.lacam import HLNode

    node = HLNode(
        config=config, stages=stages, parent=None, chosen_from_parent=None,
        priorities=[0.0] * len(config),
        agent_order=agent_order if agent_order is not None else list(range(len(config))),
    )
    search.ensure_expanded(node)
    return node


def pick_primitive(roadmap: Roadmap, anchor: int, op: int, agent: int = 0) -> ManipPrimitive:
    """Still 3-tick pick at `anchor`: the object attaches at tick 1 and is
    carried for the rest of the trace (min_duration keeps the cost positive)."""
    pose, spheres = held_grasp()
    return ManipPrimitive(
        agent=agent,
        op=op,
        entry_node=anchor,
        exit_node=anchor,
        q_trace=roadmap.nodes[anchor].unsqueeze(0).repeat(3, 1),
        min_duration=0.2,
        held_spheres=spheres,
        grasp_pose=pose,
        held_range=(1, 3),
    )


def add_held_pool(spec: AgentSpec, op: int) -> None:
    pose, spheres = held_grasp()
    build_held_pools(spec.spheres, op, pose, spheres)


def carry_prim(roadmap: Roadmap, routes, op: int = 0, min_duration: float = 0.2,
               participants: tuple[int, ...] = (0, 1), events=()) -> ManipPrimitive:
    """Pair prim from per-participant node routes (equal lengths); the
    on-manifold trace is the participant-major column-block concat."""
    traces = [torch.stack([roadmap.nodes[n] for n in nodes]) for nodes in routes]
    return ManipPrimitive(
        agent=participants[0], op=op,
        entry_node=routes[0][0], exit_node=routes[0][-1],
        q_trace=torch.cat(traces, dim=1), min_duration=min_duration,
        events=tuple(events),
        participants=participants, participant_dofs=(2, 2),
        participant_entries=tuple(r[0] for r in routes),
        participant_exits=tuple(r[-1] for r in routes),
    )


def pair_problem(config: Config, roadmap: Roadmap, prims, starts, homes, third=None,
                 requires=frozenset(), num_modes: int = 1, modes=None) -> Problem:
    """Agents 0,1 = the pair (mirrored pair stage -> home travel); optional
    third = (start, stages) independent robot."""
    prims = prims if isinstance(prims, tuple) else (prims,)
    specs = [
        agent_spec(
            roadmap, starts[a],
            [Stage(goals=frozenset(p.entry_of(a) for p in prims), manips=prims,
                   requires=requires),
             Stage(goals=frozenset([homes[a]]))],
            config, num_modes=num_modes, agent=a)
        for a in (0, 1)
    ]
    counts = [2, 2]
    if third is not None:
        specs.append(agent_spec(roadmap, third[0], third[1], config,
                                num_modes=num_modes, agent=2))
        counts.append(len(third[1]))
    return Problem(
        agents=specs,
        modes=modes if modes is not None else trivial_modes(len(specs), counts),
        config=config,
    )


def carry_modes(stage_counts: list[int], op: int, carrier: int = 0, pick_stage: int = 1) -> ModeMap:
    """Two modes: the carrier holds `op` from pick_stage onward (mode 1)."""
    import itertools

    combos = {
        combo: (1 if combo[carrier] >= pick_stage else 0)
        for combo in itertools.product(*[range(c + 1) for c in stage_counts])
    }
    return ModeMap(num_modes=2, mode_of_stages=combos, held={(carrier, 1): op})


def trivial_modes(num_agents: int, stage_counts: list[int]) -> ModeMap:
    """Single mode, every stage combination legal, nothing held."""
    import itertools

    combos = {
        combo: 0
        for combo in itertools.product(*[range(c + 1) for c in stage_counts])
    }
    return ModeMap(num_modes=1, mode_of_stages=combos, held={})


def min_separation(paths: list[torch.Tensor]) -> float:
    """Minimum pairwise robot distance over lockstep tick paths."""
    best = float("inf")
    for i in range(len(paths)):
        for j in range(i + 1, len(paths)):
            dist = (paths[i] - paths[j]).norm(dim=-1).min()
            best = min(best, float(dist))
    return best


def reference_flat_pool(source, held_op=None) -> torch.Tensor:
    """The materialized flat pool, kept as the seam tests' independent
    oracle: edge ticks then nodes, held spheres on the sphere axis.
    Production gathers piece-wise and never builds this tensor."""
    edges, ticks, s_arm, _ = source.edge_spheres.shape
    pool = torch.cat(
        [source.edge_spheres.reshape(edges * ticks, s_arm, 4), source.node_spheres],
        dim=0,
    )
    if held_op is not None:
        held = torch.cat(
            [
                source.held_edge[held_op].reshape(edges * ticks, -1, 4),
                source.held_node[held_op],
            ],
            dim=0,
        )
        pool = torch.cat([pool, held], dim=1)
    return pool
