# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Replan one robot with SIPP against the others' fixed paths, caching its cost-to-go."""
from __future__ import annotations

from typing import Optional
import weakref

from cuarms.heuristic import SequenceHeuristic
from cuarms.profiling import phase
from cuarms.refine.sipp import sipp
from cuarms.refine.sit import build_sit
from cuarms.refine.stats import bump
from cuarms.segments import Hold, Segment


class HeuristicCache:
    """Cache one sequence heuristic per roadmap and stage chain."""

    def __init__(self) -> None:
        self._entries: dict[tuple[int, int, int], tuple] = {}

    def get(self, robot: int, spec) -> SequenceHeuristic:
        key = robot, id(spec.roadmap), id(spec.stages)
        hit = self._entries.get(key)
        if hit is not None and hit[0]() is spec.roadmap and hit[1] is spec.stages:
            return hit[2]
        roadmap = weakref.ref(
            spec.roadmap, lambda _ref, key=key: self._entries.pop(key, None)
        )
        heuristic = SequenceHeuristic(spec)
        self._entries[key] = roadmap, spec.stages, heuristic
        return heuristic


def replan(problem, robot, sequences, plan, seed, meta, deadline, *,
           heuristics, cache) -> Optional[list[Segment]]:
    """Replan one robot against the frozen team."""
    first = sequences[robot][0]
    if not (isinstance(first, Hold) and first.node is not None):
        meta["skip"] = "off_roadmap_start"
        return None
    with phase("sipp/table"):
        table = build_sit(problem, robot, sequences, plan, cache=cache,
                          deadline=deadline)
    if table is None:
        meta["skip"] = "table_deadline"
        return None
    heuristic = heuristics.get(robot, problem.agents[robot])
    with phase("sipp/search"):
        path, search = sipp(problem, robot, sequences, plan, table, seed=seed,
                            max_expansions=problem.config.refine.sipp_max_expansions,
                            heuristic=heuristic, deadline=deadline)
    bump(meta, "expansions", search.expansions)
    meta["search"] = search.reason
    return None if path is None else path.segments
