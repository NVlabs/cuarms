# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Skeleton problems: preparation of the skeleton pool and forced-config preflight."""
from types import SimpleNamespace

import pytest
import torch

from cuarms.skeletons import SkeletonProblems, skeleton_forced_config_errors
from cuarms.preflight import PreflightError


def test_pool_prepares_requested_prefix_only(monkeypatch):
    from cuarms.skeletons import PreparedPool

    calls = []
    skeletons = PreparedPool(32, lambda indices: {
        index: SimpleNamespace(agents=[SimpleNamespace(forced_confs=[index])])
        for index in indices
    })

    class Builder:
        def __init__(self, *args, base=None):
            self.base = base
            self.static = lambda q: torch.ones(len(q), dtype=torch.bool)

        def extend(self, forced, *, validated):
            calls.append([[forced]])
            return SimpleNamespace(forced_index=[100 + q for q in forced])

    monkeypatch.setattr("cuarms.skeletons.RoadmapBuilder", Builder)
    monkeypatch.setattr("cuarms.skeletons.skeleton_forced_config_errors", lambda arms, forced, validators: [None] * len(forced[0]))
    problems = SkeletonProblems(
        SimpleNamespace(arms=["arm"]), object(), skeletons, lambda i: object(),
    )
    assert calls == [] and skeletons.prepared == {}
    problems.prepare(0, 1)
    first_geometry = problems.geometry[0]
    assert calls == [[[[0]]]] and set(skeletons.prepared) == {0}
    problems.prepare(1, 31)
    assert len(calls) == 2 and len(calls[1][0][0]) == 31
    assert problems.geometry[0] is not first_geometry
    assert problems.forced_index[0] == [[100]] and problems.forced_index[31] == [[131]]
    problems.prepare(0, 32)
    assert len(calls) == 2
    skeletons.count = 33
    problems.prepare(32, 1)
    assert len(calls) == 3
    assert problems.forced_index[0] == [[100]] and problems.forced_index[32] == [[132]]
    assert len(problems.preflight_errors) == 33


def test_skeleton_preflight_rejections_survive_later_preparation(monkeypatch):
    from cuarms.skeletons import PreparedPool

    inputs = [-1.0, 0.5]
    calls = []

    class Builder:
        def __init__(self, *args, base=None):
            self.base = base
            self.static = lambda q: q[:, 0] >= 0

        def extend(self, forced, *, validated):
            calls.append([float(q[0]) for q in forced])
            return SimpleNamespace(forced_index=list(range(len(forced))))

    skeletons = PreparedPool(lambda: len(inputs), lambda indices: {
        i: SimpleNamespace(agents=[SimpleNamespace(forced_confs=[torch.tensor([inputs[i]])])])
        for i in indices
    })
    monkeypatch.setattr("cuarms.skeletons.RoadmapBuilder", Builder)
    problems = SkeletonProblems(SimpleNamespace(arms=["arm"]), object(), skeletons, lambda i: object())
    problems.prepare(0, 1)
    assert calls == [] and problems.geometry == []
    with pytest.raises(PreflightError, match="forced configs"):
        problems.build(0)
    problems.prepare(1, 1)
    assert calls == [[0.5]] and problems.forced_index == [[[]], [[0]]]
    first = problems.geometry[0]
    inputs.append(-2.0)
    problems.prepare(0, 3)
    assert calls == [[0.5]] and problems.geometry[0] is first
    assert problems.preflight_errors[0] and problems.preflight_errors[2]
    assert problems.preflight_errors[1] is None


def test_skeleton_forced_config_errors_keeps_failures_separate():
    calls = []

    def configs_valid(configs):
        calls.append(configs.clone())
        return configs[:, 0] >= 0

    errors = skeleton_forced_config_errors(
        ["arm0"],
        [
            [
                [torch.tensor([0.0]), torch.tensor([1.0])],
                [torch.tensor([2.0]), torch.tensor([-1.0])],
                [torch.tensor([3.0]), torch.tensor([3.0])],
            ],
        ],
        [configs_valid],
    )

    assert len(calls) == 1
    assert errors == [
        None,
        "arm arm0: forced configs [1] collide with the static world",
        None,
    ]

def test_prepared_pool_tracks_an_append_only_input_list():
    from cuarms.skeletons import PreparedPool

    inputs = ["a"]
    pool = PreparedPool(lambda: len(inputs), lambda ids: {i: inputs[i] for i in ids})
    pool.prepare(0, 2)
    assert len(pool) == 1 and pool[0] == "a"
    inputs.append("b")
    pool.prepare(1, 2)
    assert len(pool) == 2 and pool[1] == "b"
