# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Build Problems for a sequence of task skeletons on shared per-arm roadmaps.

A task planner may offer many skeletons for one task. `SkeletonProblems` prepares them
lazily: each arm's roadmap is built once, every skeleton adds only its own endpoints, and a
skeleton whose endpoints collide with the fixed scene is rejected before search.
`PreparedPool` supplies the skeletons in batches as they are needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Generic, List, Optional, Sequence, TypeVar

import torch

from cuarms.config import Config
from cuarms.preflight import PreflightError
from cuarms.problem import Problem
from cuarms.roadmap_builder import AgentGeometry, RoadmapBuilder, ensure_single_arm_worlds, snap_forced


T = TypeVar("T")


class PreparedPool(Generic[T]):
    """Materialize an ordered pool in explicitly requested batches."""

    def __init__(self, count: int | Callable[[], int],
                 build_batch: Callable[[list[int]], dict[int, T]]) -> None:
        self.count = count
        self.build_batch = build_batch
        self.prepared: dict[int, T] = {}

    def __len__(self) -> int:
        return self.count() if callable(self.count) else self.count

    def prepare(self, start: int, count: int) -> None:
        indices = [i for i in range(start, min(start + count, len(self))) if i not in self.prepared]
        if indices:
            values = self.build_batch(indices)
            assert set(values) == set(indices), "preparation must account for every requested index"
            self.prepared.update(values)

    def __getitem__(self, index: int) -> T:
        if not 0 <= index < len(self):
            raise IndexError(index)
        self.prepare(index, 1)
        return self.prepared[index]


def skeleton_forced_config_errors(
    arms: Sequence[str],
    forced_by_agent: Sequence[Sequence[Sequence[torch.Tensor]]],
    validators: Sequence[Callable[[torch.Tensor], torch.Tensor]],
) -> list[Optional[str]]:
    """Return per-skeleton static-collision errors, batched once per arm."""
    if not forced_by_agent:
        return []
    count = len(forced_by_agent[0])
    errors: list[Optional[str]] = [None] * count
    for arm, forced_by_skeleton, configs_valid in zip(
        arms, forced_by_agent, validators, strict=True
    ):
        if len(forced_by_skeleton) != count:
            raise ValueError("every arm must provide the same skeleton count")
        snapped = [
            snap_forced(list(configs))[0] for configs in forced_by_skeleton
        ]
        offsets = [0]
        for configs in snapped:
            offsets.append(offsets[-1] + configs.shape[0])
        valid = configs_valid(torch.cat(snapped)).cpu()
        for index in range(count):
            skeleton_valid = valid[offsets[index] : offsets[index + 1]]
            bad = torch.nonzero(~skeleton_valid).reshape(-1).tolist()
            if bad:
                error = (
                    f"arm {arm}: forced configs {bad} collide with the static world"
                )
                errors[index] = (
                    error
                    if errors[index] is None
                    else f"{errors[index]}; {error}"
                )
    return errors


# Problem, FK callback, and per-agent static validators.
PreparedProblem = tuple[Problem, Callable, List[Callable]]


@dataclass
class SkeletonProblems:
    """Builds a Problem per task skeleton on demand. Each arm keeps one roadmap that
    grows by the endpoints later skeletons add, so skeletons share base geometry and
    only new nodes are validated and FK-sampled. Records preflight failures per skeleton.
    `roadmap_bases` (arm index -> sampled base roadmap) is filled on the first build; pass
    another instance's to start a new task on the same roadmaps without resampling them."""

    world: object
    config: Config
    skeletons: PreparedPool
    build_solo: Callable[[int], object]
    single_arm_worlds: dict = field(default_factory=dict)
    roadmap_bases: dict = field(default_factory=dict)
    geometry: List[AgentGeometry] = field(default_factory=list, init=False)
    forced_index: List[List[list]] = field(default_factory=list, init=False)
    preflight_errors: List[Optional[str]] = field(default_factory=list, init=False)
    _builders: List[RoadmapBuilder] = field(default_factory=list, init=False)
    _prepared: set[int] = field(default_factory=set, init=False)

    def __len__(self) -> int:
        return len(self.skeletons)

    def fk_spheres(self, agent: int, q: torch.Tensor):
        return self._ensure_builders()[agent].fk(q)

    def build(self, index: int) -> PreparedProblem:
        if not 0 <= index < len(self):
            raise IndexError(index)
        self.prepare(index, 1)
        if self.preflight_errors[index] is not None:
            raise PreflightError(self.preflight_errors[index])
        return self._build(index)

    def prepare(self, start: int, count: int) -> None:
        indices = [i for i in range(start, min(start + count, len(self))) if i not in self._prepared]
        if not indices:
            return
        forced = [[agent.forced_confs for agent in self.skeletons[i].agents] for i in indices]
        self._ensure_builders()
        missing = len(self) - len(self.preflight_errors)
        self.forced_index.extend([[[] for _ in self.world.arms] for _ in range(missing)])
        self.preflight_errors.extend([None] * missing)
        errors = skeleton_forced_config_errors(
            self.world.arms,
            [[confs[agent] for confs in forced] for agent in range(len(self._builders))],
            [builder.static for builder in self._builders],
        )
        for index, error in zip(indices, errors, strict=True):
            self.preflight_errors[index] = error
        valid = [local for local, error in enumerate(errors) if error is None]
        if valid:
            geometry = []
            for agent, builder in enumerate(self._builders):
                current = builder.extend([q for local in valid for q in forced[local][agent]], validated=True)
                self.roadmap_bases[agent] = builder.base
                offset = 0
                for local in valid:
                    count = len(forced[local][agent])
                    self.forced_index[indices[local]][agent] = current.forced_index[offset:offset + count]
                    offset += count
                geometry.append(current)
            self.geometry = geometry
        self._prepared.update(indices)

    def sample_roadmaps(self) -> None:
        """Sample every arm's roadmap now; the first build would otherwise."""
        for agent, builder in enumerate(self._ensure_builders()):
            self.roadmap_bases[agent] = builder.sample_base()

    def _ensure_builders(self) -> List[RoadmapBuilder]:
        if not self._builders:
            worlds = ensure_single_arm_worlds(len(self.world.arms), self.single_arm_worlds, self.build_solo)
            self._builders = [RoadmapBuilder(self.world, solo, arm, self.config, base=self.roadmap_bases.get(agent))
                              for agent, (arm, solo) in enumerate(zip(self.world.arms, worlds, strict=True))]
        return self._builders

    def _build(self, index: int) -> PreparedProblem:
        raise NotImplementedError
