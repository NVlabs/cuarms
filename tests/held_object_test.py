# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Held-object machinery on the toy world: a second sphere composed through
the grasp pose joins the collision geometry — travel pools selected by
ModeMap.held while carrying, post-manip corridors gathered from the
SUCCESSOR mode's held pool. Every assertion is checkable with plain
geometry: the object rides GRASP_DY above the arm sphere."""
import torch

from cuarms.candidates import Candidate, Edge, Manip, build_sphere_plan
from cuarms.lacam import HLNode, LaCAM
from cuarms.preflight import run_preflight
from cuarms.problem import Problem, Stage
from toy import (
    GRASP_DY,
    add_held_pool,
    agent_spec,
    carry_modes,
    config_spheres,
    find_edge,
    line_with_siding,
    pick_primitive,
    toy_fk,
    toy_config,
)


def test_carried_object_blocks_a_corridor_the_empty_arm_clears():
    # Agent 1 parks on the siding 0.35 above node 3: an empty-handed pass
    # underneath clears (0.35 > 2r + margin) while the carried sphere at
    # GRASP_DY does not (0.15 gap). Same corridor, held pool only.
    roadmap, siding = line_with_siding()
    config = toy_config()
    prim = pick_primitive(roadmap, anchor=5, op=3)
    specs = [
        agent_spec(
            roadmap, 0,
            [Stage(goals=frozenset([5]), manip=prim), Stage(goals=frozenset([0]))],
            config, num_modes=2,
        ),
        agent_spec(roadmap, siding, [Stage(goals=frozenset([siding]))], config, num_modes=2, agent=1),
    ]
    add_held_pool(specs[0], op=3)
    problem = Problem(agents=specs, modes=carry_modes([2, 1], op=3), config=config)
    run_preflight(problem, toy_fk)
    search = LaCAM(problem, config)

    def blocked_under_the_siding(node_config, stages):
        node = HLNode(
            config=node_config, stages=stages, parent=None,
            chosen_from_parent=None, priorities=[0.0, 0.0], agent_order=[0, 1],
        )
        search.ensure_expanded(node)
        cands = node.round_state.candidates[0]

        def visits(cand, target):
            return any(getattr(slot, "node", None) == target for slot in cand.slots)

        through = [
            index for index, c in enumerate(cands) if visits(c, 3) and not visits(c, siding)
        ]
        assert through, "no corridor candidate passes under the siding"
        wait = next(i for i, c in enumerate(node.round_state.candidates[1]) if c.is_pure_wait)
        return [node.round_state.table.collides(0, 1, index, wait) for index in through]

    # Empty-handed (mode 0): 2 -> 5 through node 3 clears the parked agent.
    assert not any(blocked_under_the_siding((2, siding), (0, 0)))
    # Carrying (mode 1): back through the same node, every pass conflicts.
    assert all(blocked_under_the_siding((4, siding), (1, 0)))


def test_post_manip_corridor_gathers_the_successor_held_pool():
    # A pick's post-manip Edge slot must gather from the SUCCESSOR mode's
    # held pool: the fused swept set contains the carried sphere at every
    # post-manip tick; without successor_held the carry tail protrudes.
    roadmap, _ = line_with_siding()
    config = toy_config()
    prim = pick_primitive(roadmap, anchor=3, op=3)
    spec = agent_spec(
        roadmap, 3,
        [Stage(goals=frozenset([3]), manip=prim), Stage(goals=frozenset([4]))],
        config, num_modes=2,
    )
    add_held_pool(spec, op=3)
    problem = Problem(agents=[spec], modes=carry_modes([2], op=3), config=config)
    run_preflight(problem, toy_fk)
    edge = find_edge(roadmap, 3, 4)
    cand = Candidate(
        slots=(Manip(prim, 1), Edge(edge, 4)),
        end_node=4,
        end_h=0.0,
    )
    carried = config_spheres(
        roadmap.edge_ticks[edge] + torch.tensor([0.0, GRASP_DY])
    ).reshape(-1, 4)

    def max_protrusion(successor_held):
        plan = build_sphere_plan(
            spec, [cand], None, successor_held, config.search.horizon, config.table, {}
        )
        assert plan.candidate_sources == [("swept", 0)]
        swept = plan.swept[0]
        swept = swept[swept[:, 3] > 0]
        gap = (
            (carried[:, None, :3] - swept[None, :, :3]).norm(dim=-1)
            + carried[:, None, 3]
            - swept[None, :, 3]
        )
        return float(gap.min(dim=1).values.max())

    assert max_protrusion(successor_held=3) <= 1e-5  # geometric containment
    assert max_protrusion(successor_held=None) > 0.05  # the successor pool did it
