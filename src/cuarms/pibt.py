# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""One PIBT round: pick a collision-free candidate for every robot by priority inheritance.

Robots choose in priority order. When a robot's best choice conflicts with a robot that has
not chosen yet, that robot inherits the priority and must move out of the way first. Robots
sharing an action (a carry or handover) commit their coupled candidates together.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Optional

from cuarms._pibt_native import RoundEngine
from cuarms.candidates import Candidate
from cuarms.table import CollisionTable


@dataclass
class GroupBindings:
    """Atomic leader-to-follower candidate assignments for one search node."""

    partners: dict[tuple[int, int], Optional[tuple[tuple[int, int], ...]]]
    followers: frozenset[tuple[int, int]]
    telemetry: dict[str, int]

    def forced_followers(self, agent: int, cand: int) -> Optional[tuple[tuple[int, int], ...]]:
        """Followers this candidate forces: () for non-group candidates, or
        None when it is uncommittable (a standalone follower candidate,
        or a leader pair candidate whose rendezvous is unmet)."""
        if (agent, cand) in self.followers:
            return None
        return self.partners.get((agent, cand), ())


@dataclass
class RoundState:
    candidates: list[list[Candidate]]
    table: CollisionTable
    # Candidate index per agent, None = open; run_round resets it.
    committed: list[int | None] = field(default_factory=list)
    # Group-commit bindings; None when the problem has no pair ops
    # (zero-cost fast path).
    group: Optional[GroupBindings] = None
    # Cached candidate end stage per agent, populated by LaCAM.
    end_stages: Optional[list[tuple[int, ...]]] = None
    _native_engine: RoundEngine | bool | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _native_blocked: object | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _native_table: object | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _native_signature: object | None = field(
        default=None, init=False, repr=False, compare=False
    )

    @property
    def num_agents(self) -> int:
        return len(self.candidates)

    def __getstate__(self) -> dict[str, object]:
        """Drop the process-local native buffer view when pickling."""
        state = self.__dict__.copy()
        state["_native_engine"] = None
        state["_native_blocked"] = None
        state["_native_table"] = None
        state["_native_signature"] = None
        return state

    def __setstate__(self, state: dict[str, object]) -> None:
        """Restore without the process-local native engine."""
        self.__dict__.update(state)
        self._native_engine = None
        self._native_blocked = None
        self._native_table = None
        self._native_signature = None


def _get_native_engine(state: RoundState) -> RoundEngine | bool:
    """Return a current canonical N=3/N=4 engine, or the fallback sentinel."""
    num_agents = state.num_agents
    if num_agents not in (3, 4):
        return False
    table = state.table
    if type(table) is not CollisionTable:
        return False
    blocked = getattr(table, "_np", None)
    try:
        counts = tuple(table.counts)
        candidate_counts = tuple(len(candidates) for candidates in state.candidates)
        shape = tuple(blocked.shape)
        dtype_kind = blocked.dtype.kind
        contiguous = blocked.flags.c_contiguous
    except (AttributeError, TypeError):
        counts = ()
        candidate_counts = ()
        shape = ()
        dtype_kind = None
        contiguous = False
    counts_valid = all(type(count) is int and count >= 0 for count in counts)
    signature = (counts, counts_valid, candidate_counts, shape, dtype_kind, contiguous)
    cached = state._native_engine
    if (
        cached is not None
        and state._native_table is table
        and state._native_blocked is blocked
        and state._native_signature == signature
    ):
        return cached
    compatible = (
        len(counts) == num_agents
        and counts == candidate_counts
        and counts_valid
        and len(shape) == 4
        and dtype_kind == "b"
        and contiguous
        and shape[:2] == (num_agents, num_agents)
        and shape[2] == shape[3] == max(counts, default=0)
    )
    state._native_table = table
    state._native_blocked = blocked
    state._native_signature = signature
    state._native_engine = RoundEngine(blocked, counts, shape[2]) if compatible else False
    return state._native_engine


def _run_prepared_round(
    state: RoundState,
    order: Sequence[int],
    priorities: list[float],
    prefill_agents: tuple[int, ...] = (),
    prefill_cands: tuple[int, ...] = (),
) -> bool:
    """Run a canonical LaCAM round prepared under its immutability contract."""
    native = state._native_engine
    if native is None:
        native = _get_native_engine(state)
    if not native:
        raise RuntimeError("prepared native PIBT engine is unavailable")
    committed: list[int | None] = [None] * state.num_agents
    result = native.try_run(
        order,
        priorities,
        prefill_agents,
        prefill_cands,
        committed,
    )
    if result < 0:
        raise ValueError("prepared PIBT inputs violate LaCAM's canonical contract")
    state.committed = committed
    return bool(result)


def run_round(
    state: RoundState,
    order: Sequence[int],
    priorities: list[float],
    prefill_agents: tuple[int, ...] = (),
    prefill_cands: tuple[int, ...] = (),
) -> bool:
    """Commit every agent to a mutually collision-free candidate, or fail.

    order: agent processing order (highest urgency first).
    prefill_agents/prefill_cands: paired LaCAM constraint assignments
    (agent -> candidate), committed before anything else runs — parallel
    tuples, not a dict: the caller holds them that way and this runs once
    per round attempt.
    """
    # Group bindings force partner candidates atomically -- the native
    # engines do not model them, so pair problems take the Python round.
    if state.group is None:
        if len(state.candidates) == 2 and len(order) == 2 and (
            (order[0] == 0 and order[1] == 1)
            or (order[0] == 1 and order[1] == 0)
        ):
            success = _run_two_agent_round(
                state, order, prefill_agents, prefill_cands
            )
            return success
        native = _get_native_engine(state)
        if native:
            committed: list[int | None] = [None] * state.num_agents
            native_result = native.try_run(
                order,
                priorities,
                prefill_agents,
                prefill_cands,
                committed,
            )
            if native_result >= 0:
                state.committed = committed
                return bool(native_result)
    # Locals over the RoundState attributes: this runs once per round
    # attempt, hundreds of thousands of times per optimizing solve.
    committed = state.committed = [None] * len(state.candidates)
    open_set = set(range(len(committed)))
    for agent, cand in zip(prefill_agents, prefill_cands):
        committed[agent] = cand
        open_set.discard(agent)
    for agent in order:
        if committed[agent] is None:
            if not _commit(agent, state, open_set, priorities):
                return False
    return True


def _run_two_agent_round(
    state: RoundState,
    order: Sequence[int],
    prefill_agents: tuple[int, ...],
    prefill_cands: tuple[int, ...],
) -> bool:
    committed = state.committed = [None, None]
    for agent, cand in zip(prefill_agents, prefill_cands):
        committed[agent] = cand

    open_0 = committed[0] is None
    open_1 = committed[1] is None
    if not open_0 and not open_1:
        return True
    collides = state.table.collides
    if open_0 != open_1:
        agent = 0 if open_0 else 1
        other = 1 - agent
        other_cand = committed[other]
        for cand in range(len(state.candidates[agent])):
            if not collides(agent, other, cand, other_cand):
                committed[agent] = cand
                return True
        return False

    first, second = order
    any_against = state.table.any_against
    for first_cand in range(len(state.candidates[first])):
        committed[first] = first_cand
        inherited = any_against(first, second, first_cand)
        for second_cand in range(len(state.candidates[second])):
            if not collides(second, first, second_cand, first_cand):
                committed[second] = second_cand
                return True
        if not inherited:
            return False
        committed[first] = None
    return False


def _conflicts_committed(state: RoundState, agent: int, cand: int) -> bool:
    collides = state.table.collides
    for other, other_cand in enumerate(state.committed):
        if other == agent or other_cand is None:
            continue
        if collides(agent, other, cand, other_cand):
            return True
    return False


def _partners_free(committed: list[int | None], open_set: set[int],
                   partners: tuple[tuple[int, int], ...]) -> bool:
    """A partner committed elsewhere, or uncommitted inside a mid-stack
    _commit frame (forcing would be overwritten when its candidate loop
    resumes), fails the leader's pair candidate."""
    for partner, forced in partners:
        already = committed[partner]
        if already is not None and already != forced:
            return False
        if already is None and partner not in open_set:
            return False
    return True


def _commit(
    agent: int,
    state: RoundState,
    open_set: set[int],
    priorities: list[float],
) -> bool:
    open_set.discard(agent)
    committed = state.committed
    committed_snapshot = list(committed)
    open_snapshot = set(open_set)
    if len(open_set) > 1:
        inheritance_order = sorted(open_set, key=lambda other: -priorities[other])
    else:
        inheritance_order = list(open_set)
    any_against = state.table.any_against
    group = state.group
    for cand in range(len(state.candidates[agent])):
        partners: tuple[tuple[int, int], ...] = ()
        if group is not None:
            partners = group.forced_followers(agent, cand)
            if partners is None:  # uncommittable (counted at node build)
                continue
            if partners and not _partners_free(committed, open_set, partners):
                group.telemetry["partner_preempted"] += 1
                continue
        if _conflicts_committed(state, agent, cand):
            continue
        committed[agent] = cand
        for partner, forced in partners:
            if committed[partner] is None:
                committed[partner] = forced
                open_set.discard(partner)
        success = True
        for other in inheritance_order:
            if committed[other] is not None:
                continue  # committed by a deeper inheritance chain
            if other not in open_set:
                continue  # backtracked out by a failed sibling
            if not any_against(agent, other, cand):
                continue  # no interference with this agent's options
            if not _commit(
                other, state, open_set, priorities,
            ):
                success = False
                break
        if success:
            if partners:
                group.telemetry["group_commits"] += 1
            return True
        committed[:] = committed_snapshot
        open_set.clear()
        open_set.update(open_snapshot)
    open_set.add(agent)
    return False
