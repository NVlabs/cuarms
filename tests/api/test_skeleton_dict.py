# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Skeleton JSON: from_dict inverts to_dict, through json text, for every field."""
from __future__ import annotations

import json
import math

import numpy as np

import cuarms

HOME = np.zeros(7, dtype=np.float32)


def through_json(skeleton: cuarms.Skeleton) -> cuarms.Skeleton:
    return cuarms.Skeleton.from_dict(json.loads(json.dumps(skeleton.to_dict(), allow_nan=False)))


def test_every_field_survives_json():
    rows = np.linspace(0.0, 1.0, 21, dtype=np.float32).reshape(3, 7)
    give = cuarms.Action("give", ("a0",), (cuarms.Option({"a0": rows}, effect_tick=2),),
                         cuarms.Release("cube", "a0", duration=0.3))
    take = cuarms.Action("take", ("a1",), (cuarms.Option({"a1": rows[::-1]}, 0), cuarms.Option({"a1": HOME}, 0)),
                         cuarms.Grasp("cube", "a1", (0.0, 0.0, 0.1, 0.0, 1.0, 0.0, 0.0), duration=0.2), due=4.5)
    carry = cuarms.Action("carry", ("a0", "a1"), (cuarms.Option({"a0": rows, "a1": rows + 0.1}),),
                          min_duration=1.25, paced=True)
    skeleton = cuarms.Skeleton((give, take, carry), before=(("give", "carry"),), exchanges=(("take", "give"),),
                               end={"a0": np.full(7, 0.5)})
    loaded = through_json(skeleton)
    assert loaded.to_dict() == skeleton.to_dict()
    assert (loaded.before, loaded.exchanges) == (skeleton.before, skeleton.exchanges)
    for a, b in zip(loaded.actions, skeleton.actions, strict=True):
        assert (a.id, a.robots, a.effect, a.min_duration, a.paced, a.due) == (b.id, b.robots, b.effect, b.min_duration,
                                                                               b.paced, b.due)
        for p, q in zip(a.options, b.options, strict=True):
            assert p.effect_tick == q.effect_tick
            assert all(p.trace[r].dtype == np.float32 and np.array_equal(p.trace[r], q.trace[r]) for r in q.trace)
    assert loaded.actions[0].due == math.inf and "due" not in skeleton.to_dict()["actions"][0]
    np.testing.assert_array_equal(loaded.end["a0"], skeleton.end["a0"])
