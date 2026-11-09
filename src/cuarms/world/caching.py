# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Per-instance method memoization."""
from functools import wraps


def instance_cache(method):
    """functools.cache keyed WITHOUT the class-global key-on-self pin:
    @cache keys (self, *args) in a process-wide table, so every instance
    whose method was ever called stays reachable for the life of the
    process — Worlds, States, Skeletons, and LazyOutputs pinned this way
    leaked ~2 GiB of GPU memory per eval row. The memo here lives on the
    FIRST positional argument and dies with it. That argument is `self`
    for instance methods (the usual case), but any callable whose first
    argument owns the answer works — heuristics.get_preconditions memoizes
    onto the ActionInstance/Formula it inspects. The owner must expose a
    writable __dict__ (no __slots__); remaining arguments must be hashable
    (the same contract as @cache)."""
    slot = f"_{method.__name__}_memo"

    @wraps(method)
    def wrapper(owner, *args, **kwargs):
        memo = owner.__dict__.get(slot)
        if memo is None:
            memo = owner.__dict__[slot] = {}
        key = (args, frozenset(kwargs.items())) if kwargs else args
        if key not in memo:
            memo[key] = method(owner, *args, **kwargs)
        return memo[key]

    return wrapper
