# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""The planning problem: per-robot roadmaps, task stages, object modes, and collision data.

An application (or `cuarms.api`) builds a Problem once. Preflight, search, and refinement
then read its roadmaps, stages, validity masks, and sphere pools without calling back into
the application.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

import numpy as np
import torch

from cuarms.config import Config
from cuarms.cost import CostModel
from cuarms.roadmap import Roadmap

# Application FK: (agent, configurations) -> (spheres, tool poses).
FkFn = Callable[[int, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


@dataclass(frozen=True)
class Event:
    """Event anchored to a tick of a manipulation trace."""

    tick: int
    kind: Literal["open", "close", "attach", "detach"]
    payload: dict = field(default_factory=dict, compare=False)
    duration: float = 0.0


@dataclass(eq=False)
class ManipPrimitive:
    """Precomputed manipulation trace between roadmap nodes.

    Executing it advances a stage and changes the world mode. Preflight adds
    its round-long swept collision geometry; min_duration is a retiming floor.
    eq=False is load-bearing: membership tests and id(prim) cache keys rely
    on object identity, and tuple-eq comparison of q_trace tensors must
    never run (distinct realizations may share endpoints).
    """

    # Skeleton identity and endpoint trace. agent is the attribution leader
    # (== participants[0] == min participant); entry/exit/q_trace are its own
    # fields for single ops and the leader's view of a multi-participant op.
    agent: int
    # With members, operation ids must follow skeleton schedule order.
    op: int
    entry_node: int
    exit_node: int
    q_trace: torch.Tensor  # [T, dof]; multi-participant: [T, sum(dofs)] blocks
    min_duration: float = 0.0
    # min_duration deficit distribution at retime: True = pace (slow) the
    # trace's own motion uniformly; False = dwell at the range's end.
    paced: bool = False
    events: tuple[Event, ...] = ()
    participants: tuple[int, ...] = ()
    # Multi-participant structure, all aligned with participants and empty for
    # single ops. The trace is participant-major column blocks; the ONLY
    # sanctioned readers are trace_of/entry_of/exit_of — no caller slices
    # trace columns by positional convention.
    participant_dofs: tuple[int, ...] = ()
    participant_entries: tuple[int, ...] = ()
    participant_exits: tuple[int, ...] = ()
    # Held-object geometry and collision data.
    held_spheres: Optional[torch.Tensor] = None
    grasp_pose: Optional[torch.Tensor] = None
    held_range: Optional[tuple[int, int]] = None
    ignore_members: frozenset = frozenset()
    # Counterpart op ids; the exchange exemption applies only when mutual.
    exchange_ops: frozenset = frozenset()
    swept: Optional[torch.Tensor] = None
    # Members the exact trace (arm + held object) overlaps, set by preflight;
    # the TPG orders around these, not around the inflated swept volume.
    member_hits: Optional[frozenset[int]] = None

    def __post_init__(self) -> None:
        if not self.participants:
            self.participants = (self.agent,)
        assert self.q_trace.ndim == 2, "q_trace must be [T, dof]"
        assert self.min_duration >= 0.0, "min_duration must be non-negative"
        issues = participant_shape_issues(self)
        assert not issues, "; ".join(issues)

    @property
    def ticks(self) -> int:
        return int(self.q_trace.shape[0])

    @property
    def label(self) -> str:
        return f"op {self.op} (agent {self.agent})"

    def trace_of(self, agent: int) -> torch.Tensor:
        """This participant's [T, dof] column block (the whole trace for single ops)."""
        if not self.participant_dofs:
            return self.q_trace
        index = self.participants.index(agent)
        start = sum(self.participant_dofs[:index])
        return self.q_trace[:, start:start + self.participant_dofs[index]]

    def entry_of(self, agent: int) -> int:
        if not self.participant_dofs:
            return self.entry_node
        return self.participant_entries[self.participants.index(agent)]

    def exit_of(self, agent: int) -> int:
        if not self.participant_dofs:
            return self.exit_node
        return self.participant_exits[self.participants.index(agent)]


def participant_shape_issues(prim: ManipPrimitive) -> list[str]:
    """Return violations of the problem-independent participant contract."""
    label = prim.label
    out: list[str] = []
    if not prim.participants:
        return [f"{label} has no participants"]
    if prim.participants != tuple(sorted(set(prim.participants))):
        out.append(
            f"{label} participants {prim.participants} are not ascending and unique"
        )
    elif prim.agent != prim.participants[0]:
        out.append(f"{label} agent must be the attribution leader participants[0]")
    if len(prim.participants) > 1 and not prim.participant_dofs:
        out.append(f"{label} is multi-participant without participant_dofs")
    if prim.participant_dofs:
        lengths = (len(prim.participants), len(prim.participant_dofs),
                   len(prim.participant_entries), len(prim.participant_exits))
        if len(set(lengths)) != 1:
            out.append(f"{label} participant fields misaligned: lengths {lengths}")
        elif any(dof <= 0 for dof in prim.participant_dofs):
            out.append(f"{label} participant_dofs must be positive")
        elif sum(prim.participant_dofs) != prim.q_trace.shape[1]:
            out.append(f"{label} participant_dofs sum to {sum(prim.participant_dofs)}"
                       f" != trace width {prim.q_trace.shape[1]}")
        elif (prim.entry_node != prim.participant_entries[0]
              or prim.exit_node != prim.participant_exits[0]):
            out.append(f"{label} entry/exit_node must be the leader's participant entry/exit")
    elif prim.participant_entries or prim.participant_exits:
        out.append(f"{label} participant entries/exits require participant_dofs")
    return out


@dataclass(frozen=True)
class Stage:
    """One travel or manipulation entry in an agent's goal sequence.

    Manipulation alternatives realize one operation; every agent ends with a
    travel stage so completed stage tuples remain valid mode-map keys.
    chained pins the stage to the previous manipulation's exit: the agent may
    only wait there or execute this stage's manipulation (no travel between) —
    a long dwell split into slot-sized chunks stays contiguous at one node
    while the search prices every chunk round.
    """

    goals: frozenset[int]
    # Single-realization sugar; post-init normalizes to manips[0] when the
    # stage has exactly one realization, else None.
    manip: Optional[ManipPrimitive] = None
    requires: frozenset[int] = frozenset()
    deadline: float = float("inf")
    manips: tuple[ManipPrimitive, ...] = ()
    chained: bool = False
    # The object modes this stage can occur in (None: any); preflight's reachability and the
    # cost-to-go use only the edges valid in them.
    modes: Optional[frozenset[int]] = None

    def __post_init__(self) -> None:
        assert self.goals, "a stage needs at least one goal node"
        if self.manip is not None:
            assert not self.manips, "pass either manip (sugar) or manips, not both"
            object.__setattr__(self, "manips", (self.manip,))
        assert not self.chained or self.manips, (
            "a chained stage without a manipulation can never advance")
        if self.manips:
            # A multi-participant primitive sits on EVERY participant's chain;
            # goals must be some participant's entry nodes (node ids are
            # per-roadmap, so mirrored fixtures may satisfy several).
            assert any(
                self.goals == frozenset(p.entry_of(a) for p in self.manips)
                for a in self.manips[0].participants
            ), "stage goals must be one participant's manip entry nodes"
            assert len({p.op for p in self.manips}) == 1, (
                "a stage's manips are alternative realizations of ONE op"
            )
            object.__setattr__(
                self, "manip", self.manips[0] if len(self.manips) == 1 else None
            )

    @property
    def op(self) -> Optional[int]:
        """Return this stage's operation, if it has one."""
        return self.manips[0].op if self.manips else None


class ModeMap:
    """Map joint stage tuples to world modes and carried operations."""

    def __init__(
        self,
        num_modes: int,
        mode_of_stages: dict[tuple[int, ...], int],
        held: dict[tuple[int, int], int],
    ) -> None:
        self.num_modes = num_modes
        self.mode_of_stages = mode_of_stages
        self.held = held

    def mode_of(self, stages: tuple[int, ...]) -> int:
        return self.mode_of_stages[stages]

    def mode_of_or_none(self, stages: tuple[int, ...]) -> Optional[int]:
        """Return a mode for stages, or None when they are unmapped."""
        try:
            return self.mode_of(stages)
        except KeyError:
            return None

    def held_op(self, agent: int, mode: int) -> Optional[int]:
        return self.held.get((agent, mode))


class SingleModeMap(ModeMap):
    """Mode map with one mode for every stage tuple."""

    def __init__(self) -> None:
        super().__init__(num_modes=1, mode_of_stages={}, held={})

    def mode_of(self, stages: tuple[int, ...]) -> int:
        return 0


@dataclass(frozen=True)
class EdgeGeometryBlock:
    """Physical edge/tick views; reverse changes tick order, never edge order."""

    spheres: torch.Tensor
    tools: torch.Tensor
    reverse: bool = False


class SphereSource:
    """Node geometry and ordered, shareable directed-edge geometry blocks."""

    def __init__(
        self,
        node_spheres: torch.Tensor,
        edge_spheres: Optional[torch.Tensor],
        node_tool: torch.Tensor,
        edge_tool: Optional[torch.Tensor],
        *,
        edge_blocks: Optional[tuple[EdgeGeometryBlock, ...]] = None,
    ) -> None:
        self.node_spheres = node_spheres
        self.node_tool = node_tool
        if edge_blocks is None:
            assert edge_spheres is not None and edge_tool is not None
            edge_blocks = (EdgeGeometryBlock(edge_spheres, edge_tool),)
        else:
            assert edge_spheres is None and edge_tool is None
        assert edge_blocks, "an empty graph still needs a zero-edge geometry block"
        self.edge_blocks = tuple(edge_blocks)
        assert all(isinstance(block, EdgeGeometryBlock) for block in self.edge_blocks)
        self.ticks_per_edge = self.edge_blocks[0].spheres.shape[1]
        assert self.ticks_per_edge > 0
        self.num_edges = sum(block.spheres.shape[0] for block in self.edge_blocks)
        for block in self.edge_blocks:
            assert isinstance(block.reverse, bool)
            spheres, tools = block.spheres, block.tools
            assert spheres.shape[1:] == (
                self.ticks_per_edge, self.edge_blocks[0].spheres.shape[2], 4
            )
            assert tools.shape == (*spheres.shape[:2], 7)
            assert spheres.device == tools.device == node_spheres.device
            assert spheres.dtype == tools.dtype == node_spheres.dtype == torch.float32
        self._edge_addresses = None
        self.held_node: dict[int, torch.Tensor] = {}
        self.held_edge: dict[int, torch.Tensor] = {}
        self.held_owner: dict[int, int] = {}  # op -> the op whose held pools it shares (build_held_pools)
        self.held_shape: dict[int, torch.Tensor] = {}  # owner op -> its held spheres in the tool frame

    @property
    def device(self) -> torch.device:
        return self.node_spheres.device

    @property
    def edge_spheres(self) -> torch.Tensor:
        assert len(self.edge_blocks) == 1, "use edge_chunks for a segmented sphere source"
        block = self.edge_blocks[0]
        return block.spheres.flip(1) if block.reverse else block.spheres

    @edge_spheres.setter
    def edge_spheres(self, value: torch.Tensor) -> None:
        assert len(self.edge_blocks) == 1, "cannot replace a segmented geometry cache"
        self.edge_blocks = (EdgeGeometryBlock(value, self.edge_tool),)
        self.num_edges, self.ticks_per_edge = value.shape[:2]
        self._edge_addresses = None

    @property
    def edge_tool(self) -> torch.Tensor:
        assert len(self.edge_blocks) == 1, "use edge_chunks for a segmented sphere source"
        block = self.edge_blocks[0]
        return block.tools.flip(1) if block.reverse else block.tools

    @edge_tool.setter
    def edge_tool(self, value: torch.Tensor) -> None:
        assert len(self.edge_blocks) == 1, "cannot replace a segmented geometry cache"
        self.edge_blocks = (EdgeGeometryBlock(self.edge_spheres, value),)
        self._edge_addresses = None

    def edge_chunks(self):
        first = 0
        for block in self.edge_blocks:
            last = first + block.spheres.shape[0]
            yield slice(first, last), block
            first = last

    def edge_addresses(self) -> torch.Tensor:
        """First-row pointer and signed float-element tick stride per directed edge."""
        if self._edge_addresses is None:
            pointers = np.empty((self.num_edges, 2), dtype=np.int64)
            for section, block in self.edge_chunks():
                spheres = block.spheres
                assert spheres.stride(-1) == 1 and spheres.stride(-2) == 4
                stride = spheres.stride(1)
                offset = (self.ticks_per_edge - 1) * stride if block.reverse else 0
                pointers[section, 0] = spheres.data_ptr() + (
                    np.arange(spheres.shape[0], dtype=np.int64) * spheres.stride(0) + offset
                ) * spheres.element_size()
                pointers[section, 1] = -stride if block.reverse else stride
            self._edge_addresses = torch.from_numpy(pointers).to(self.device)
        return self._edge_addresses

    @property
    def storage_bytes(self) -> int:
        """Unique backing tensor storage, excluding skeleton-local held pools."""
        tensors = [self.node_spheres, self.node_tool]
        tensors.extend(t for block in self.edge_blocks for t in (block.spheres, block.tools))
        storages = {(t.device, t.untyped_storage().data_ptr()): t.untyped_storage()
                    for t in tensors}
        return sum(storage.nbytes() for storage in storages.values())

    def skeleton_view(self) -> "SphereSource":
        source = SphereSource(
            self.node_spheres, None, self.node_tool, None,
            edge_blocks=self.edge_blocks,
        )
        source._edge_addresses = self._edge_addresses
        return source


class Validity:
    """CPU node and edge validity masks for every roadmap mode."""

    def __init__(self, node: torch.Tensor, edge: torch.Tensor) -> None:
        self.node = node.cpu()
        self.edge = edge.cpu()


@dataclass
class AgentSpec:
    agent: int  # position in Problem.agents; asserted at problem construction
    roadmap: Roadmap
    start_node: int
    stages: tuple[Stage, ...]
    cost: CostModel
    spheres: SphereSource
    validity: Validity
    # Optional ranking target while the current stage is blocked.
    yield_node: Optional[int] = None

    def __post_init__(self) -> None:
        assert self.yield_node is None or 0 <= self.yield_node < self.roadmap.num_nodes

    def usable(self, modes=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The roadmap nodes [N] and edges [E] (with both ends) valid in some mode of `modes`
        (any mode if None): where the robot can be in those modes."""
        validity = self.validity
        modes = list(range(validity.node.shape[1])) if modes is None else sorted(modes)
        nodes = validity.node[:, modes]
        edges = validity.edge[:, modes] & nodes[self.roadmap.edge_from] & nodes[self.roadmap.edge_to]
        return nodes.any(dim=1), edges.any(dim=1)

    @property
    def in_pair(self) -> bool:
        """Whether this agent participates in any multi-participant primitive."""
        return any(
            len(prim.participants) > 1
            for stage in self.stages for prim in stage.manips
        )


@dataclass
class Member:
    """Resting placement checked against traces and roadmap geometry."""

    spheres: torch.Tensor  # [Sm, 4] world frame, device
    produced_by: Optional[int] = None
    removed_by: Optional[int] = None


@dataclass
class Problem:
    """Prepared joint-roadmap problem passed to the high-level search."""

    agents: list[AgentSpec]
    modes: ModeMap
    config: Config
    members: list[Member] = field(default_factory=list)
    # Geometry-derived precedence constraints; preflight/refine-OWNED
    # Applications never write it.
    extra_requires: dict[int, frozenset[int]] = field(default_factory=dict)
    def __post_init__(self) -> None:
        ticks = {spec.roadmap.ticks_per_edge for spec in self.agents}
        assert len(ticks) <= 1, (
            f"all agents must share ticks_per_edge (tick-aligned table), got {ticks}"
        )
        for index, spec in enumerate(self.agents):
            assert spec.agent == index, (
                f"AgentSpec.agent {spec.agent} must be its position {index} in agents"
            )

    @property
    def num_agents(self) -> int:
        return len(self.agents)

    def primitives(self) -> list[ManipPrimitive]:
        """Every primitive once: a multi-participant prim is aliased on each
        participant's chain (identity dedupe — eq=False hashes by object)."""
        return list(dict.fromkeys(
            prim
            for spec in self.agents
            for stage in spec.stages
            for prim in stage.manips
        ))

    def completed_ops(self, stages: tuple[int, ...]) -> frozenset[int]:
        """Return operations completed at the joint stage tuple."""
        done = set()
        for agent, spec in enumerate(self.agents):
            for stage in spec.stages[: stages[agent]]:
                if stage.manips:
                    done.add(stage.op)
        return frozenset(done)

    def mode_members(self) -> list[list[int]]:
        """Member indices resting in each mode (produced and not yet removed)."""
        representative: dict[int, frozenset] = {}
        for stages, mode in self.modes.mode_of_stages.items():
            if mode not in representative:
                representative[mode] = self.completed_ops(stages)
        out: list[list[int]] = [[] for _ in range(self.modes.num_modes)]
        for mode, done in representative.items():
            for index, member in enumerate(self.members):
                produced = member.produced_by is None or member.produced_by in done
                removed = member.removed_by is not None and member.removed_by in done
                if produced and not removed:
                    out[mode].append(index)
        return out

    def blocked(self, agent: int, stages: tuple[int, ...]) -> bool:
        """Return whether the current stage awaits cross-agent prerequisites."""
        stage_idx = stages[agent]
        spec = self.agents[agent]
        if stage_idx >= len(spec.stages):
            return False
        stage = spec.stages[stage_idx]
        requires = stage.requires
        if stage.manips:
            requires = requires | self.extra_requires.get(stage.op, frozenset())
        if not requires:
            return False
        return not requires <= self.completed_ops(stages)
