# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Sphere geometry: pose math, sphere-pool indexing, and swept-volume reduction.

Poses are [..., 7] tensors (xyz + wxyz quaternion); spheres are [..., S, 4] (xyz + radius).
A robot's sphere pool holds its spheres at every roadmap node and edge tick. Padding spheres
use PAD_RADIUS, which never overlaps anything, so the collision kernels can pad freely.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from cuarms.config import TableConfig
from cuarms.overlap import GATE_CLUSTERS
from cuarms.problem import SphereSource

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only torch install: no triton wheel.
    triton = None

PAD_RADIUS = -1.0e6
_POOL_COPY_BLOCK = 256


if triton is not None:
    @triton.jit(
        debug=True,
        do_not_specialize=[
            "num_rows", "boundary", "num_node_rows", "arm_width", "held_width",
            "arm_edge_sR", "arm_edge_sS", "arm_edge_sC",
            "arm_node_sR", "arm_node_sS", "arm_node_sC",
            "held_edge_sR", "held_edge_sS", "held_edge_sC",
            "held_node_sR", "held_node_sS", "held_node_sC",
        ]
    )
    def _pool_rows_kernel(
        arm_edge_ptr, arm_node_ptr, held_edge_ptr, held_node_ptr, rows_ptr, out_ptr,
        num_rows, boundary, num_node_rows, arm_width, held_width,
        arm_edge_sR, arm_edge_sS, arm_edge_sC,
        arm_node_sR, arm_node_sS, arm_node_sC,
        held_edge_sR, held_edge_sS, held_edge_sC,
        held_node_sR, held_node_sS, held_node_sC,
        HAS_HELD: tl.constexpr,
        ARM_BLOCKS: tl.constexpr,
        TICKS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Route flat-address rows while copying contiguous output tiles."""
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        num_rows = num_rows.to(tl.int64)
        arm_width = arm_width.to(tl.int64)
        held_width = held_width.to(tl.int64)
        width = arm_width + held_width
        row_width = width * 4
        live = offset < num_rows * row_width
        out_row = offset // row_width
        flat = offset % row_width
        sphere = flat // 4
        coord = flat % 4

        pool_row = tl.load(rows_ptr + out_row, mask=live, other=0).to(tl.int64)
        boundary = boundary.to(tl.int64)
        num_node_rows = num_node_rows.to(tl.int64)
        valid_edge = (pool_row >= 0) & (pool_row < boundary)
        valid_node = (pool_row >= boundary) & (pool_row < boundary + num_node_rows)
        tl.device_assert(
            valid_edge | valid_node,
            "pool row outside flat sphere pool",
            mask=live & (flat == 0),
        )
        edge_row = tl.where(valid_edge, pool_row, 0)
        from_arm = sphere < arm_width
        if ARM_BLOCKS:
            edge = edge_row // TICKS
            address = tl.load(
                arm_edge_ptr + edge * 2,
                mask=live & valid_edge, other=0,
            ).to(tl.pointer_type(tl.float32))
            tick_stride = tl.load(
                arm_edge_ptr + edge * 2 + 1, mask=live & valid_edge, other=0,
            )
            arm_address = address + (edge_row % TICKS) * tick_stride + sphere * 4 + coord
        else:
            arm_address = (
                arm_edge_ptr + edge_row * arm_edge_sR
                + sphere * arm_edge_sS + coord * arm_edge_sC
            )
        arm_edge_value = tl.load(
            arm_address,
            mask=live & valid_edge & from_arm,
            other=0.0,
        )
        node_row = tl.where(valid_node, pool_row - boundary, 0)
        arm_node_value = tl.load(
            arm_node_ptr
            + node_row * arm_node_sR
            + sphere * arm_node_sS
            + coord * arm_node_sC,
            mask=live & valid_node & from_arm,
            other=0.0,
        )
        if HAS_HELD:
            held_sphere = sphere - arm_width
            held_edge_value = tl.load(
                held_edge_ptr
                + edge_row * held_edge_sR
                + held_sphere * held_edge_sS
                + coord * held_edge_sC,
                mask=live & valid_edge & ~from_arm,
                other=0.0,
            )
            held_node_value = tl.load(
                held_node_ptr
                + node_row * held_node_sR
                + held_sphere * held_node_sS
                + coord * held_node_sC,
                mask=live & valid_node & ~from_arm,
                other=0.0,
            )
            edge_value = tl.where(from_arm, arm_edge_value, held_edge_value)
            node_value = tl.where(from_arm, arm_node_value, held_node_value)
        else:
            edge_value = arm_edge_value
            node_value = arm_node_value
        tl.store(
            out_ptr + offset,
            tl.where(valid_node, node_value, edge_value),
            mask=live,
        )

    @triton.jit(debug=True, do_not_specialize=["num_rows", "rows_total"])
    def _validate_pool_rows_kernel(
        rows_ptr, num_rows, rows_total, BLOCK: tl.constexpr
    ):
        """Validate a requested address range when pool rows have no payload."""
        offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        num_rows = num_rows.to(tl.int64)
        rows_total = rows_total.to(tl.int64)
        live = offset < num_rows
        row = tl.load(rows_ptr + offset, mask=live, other=0).to(tl.int64)
        tl.device_assert(
            (row >= 0) & (row < rows_total),
            "pool row outside flat sphere pool",
            mask=live,
        )


@dataclass(frozen=True)
class PoolLayout:
    """Row math for the flat pool row space: [E * n edge ticks][V nodes]."""

    num_edges: int
    ticks_per_edge: int
    num_nodes: int

    @property
    def rows_total(self) -> int:
        return self.num_edges * self.ticks_per_edge + self.num_nodes

    def node_row(self, node: int) -> int:
        return self.num_edges * self.ticks_per_edge + node

    def edge_row(self, edge: int, tick: int = 0) -> int:
        return edge * self.ticks_per_edge + tick

    def edge_rows(self, edge: int) -> torch.Tensor:
        first = edge * self.ticks_per_edge
        return torch.arange(first, first + self.ticks_per_edge, dtype=torch.long)


def pool_layout(source: SphereSource) -> PoolLayout:
    return PoolLayout(source.num_edges, source.ticks_per_edge, int(source.node_spheres.shape[0]))


def pool_rows(source: SphereSource, held_op: int | None, rows) -> torch.Tensor:
    """Gather flat-pool row ids (a LongTensor of any shape, or one int).

    The flat pool is an ADDRESS SPACE, never a materialized tensor (the cat
    doubled resident pool memory). CUDA routes each requested row inside one
    copy kernel; the reference CPU path gathers the two physical pieces.
    Rows outside the address space fail rather than wrapping or synthesizing
    collision geometry.
    """
    edges, ticks = source.num_edges, source.ticks_per_edge
    arm_width = source.node_spheres.shape[1]
    first = source.edge_blocks[0]
    first_block = first.spheres
    segmented = len(source.edge_blocks) > 1 or first.reverse or (
        first_block.shape[0] > 1 and first_block.stride(0) != ticks * first_block.stride(1)
    )
    assert first_block.shape[2] == arm_width, "mixed flat-row gathers require equal sphere widths"
    # Segmented gathers use addresses; never flatten a padded edge view into a copy.
    arm_edge = source.node_spheres if segmented else first_block.view(
        first_block.shape[0] * ticks, arm_width, 4,
    )
    arm_node = source.node_spheres
    held_edge = held_node = None
    if held_op is not None:
        held_edge = source.held_edge[held_op].reshape(edges * ticks, -1, 4)
        held_node = source.held_node[held_op]
        assert held_edge.shape[1:] == held_node.shape[1:]
    held_width = 0 if held_edge is None else held_edge.shape[1]
    width = arm_width + held_width
    boundary = edges * ticks
    rows_total = boundary + arm_node.shape[0]
    if not isinstance(rows, torch.Tensor):
        row = int(rows)
        if row < 0 or row >= rows_total:
            raise IndexError(
                f"pool row {row} outside flat sphere pool [0, {rows_total})"
            )
        rows = torch.tensor(row, dtype=torch.long)

    idx = torch.as_tensor(rows, dtype=torch.long, device=arm_edge.device)
    shape = idx.shape
    idx = idx.reshape(-1)
    if idx.numel() == 0:
        return torch.empty(
            (*shape, width, 4), device=arm_edge.device, dtype=arm_edge.dtype,
        )
    if not arm_edge.is_cuda:
        invalid = idx[(idx < 0) | (idx >= rows_total)]
        if invalid.numel():
            row = int(invalid[0])
            raise IndexError(
                f"pool row {row} outside flat sphere pool [0, {rows_total})"
            )
    if width == 0:
        if arm_edge.is_cuda:
            assert triton is not None, "CUDA sphere pools need triton (torch cu wheels ship it)"
            idx = idx.contiguous()
            grid = (triton.cdiv(idx.shape[0], _POOL_COPY_BLOCK),)
            _validate_pool_rows_kernel[grid](
                idx, idx.shape[0], rows_total,
                BLOCK=_POOL_COPY_BLOCK,
                num_warps=4,
            )
            idx.record_stream(torch.cuda.current_stream(arm_edge.device))
        return torch.empty(
            (*shape, 0, 4), device=arm_edge.device, dtype=arm_edge.dtype,
        )
    if arm_edge.is_cuda:
        assert triton is not None, "CUDA sphere pools need triton (torch cu wheels ship it)"
        assert arm_edge.dtype == arm_node.dtype == torch.float32, "pools are fp32"
        assert arm_edge.device == arm_node.device, "pool pieces must share one device"
        held_edge = arm_edge if held_edge is None else held_edge
        held_node = arm_node if held_node is None else held_node
        assert held_edge.dtype == held_node.dtype == torch.float32, "pools are fp32"
        assert held_edge.device == held_node.device == arm_edge.device, (
            "pool pieces must share one device"
        )
        idx = idx.contiguous()
        out = torch.empty(
            idx.shape[0], width, 4, device=arm_edge.device, dtype=arm_edge.dtype,
        )
        total = idx.shape[0] * width * 4
        grid = (triton.cdiv(total, _POOL_COPY_BLOCK),)
        _pool_rows_kernel[grid](
            source.edge_addresses() if segmented else arm_edge,
            arm_node, held_edge, held_node, idx, out,
            idx.shape[0], boundary, arm_node.shape[0], arm_width, held_width,
            arm_edge.stride(0), arm_edge.stride(1), arm_edge.stride(2),
            arm_node.stride(0), arm_node.stride(1), arm_node.stride(2),
            held_edge.stride(0), held_edge.stride(1), held_edge.stride(2),
            held_node.stride(0), held_node.stride(1), held_node.stride(2),
            HAS_HELD=held_op is not None,
            ARM_BLOCKS=segmented,
            TICKS=ticks,
            BLOCK=_POOL_COPY_BLOCK,
            num_warps=4,
        )
        # idx is commonly a temporary CPU->CUDA copy owned only by this call.
        # Triton launches asynchronously, so tell the caching allocator that
        # the current stream still reads it after this Python frame returns.
        idx.record_stream(torch.cuda.current_stream(arm_edge.device))
        return out.reshape(*shape, out.shape[1], 4)

    node_mask = idx >= boundary
    out = torch.empty(
        idx.shape[0], width, 4, device=arm_edge.device, dtype=arm_edge.dtype,
    )
    for section, block in source.edge_chunks():
        selected = (idx >= section.start * ticks) & (idx < section.stop * ticks)
        local = idx[selected] - section.start * ticks
        tick = local % ticks
        if block.reverse:
            tick = ticks - 1 - tick
        out[selected, :arm_width] = block.spheres[local // ticks, tick]
    out[node_mask, :arm_width] = arm_node[idx[node_mask] - boundary]
    if held_op is not None:
        assert held_edge is not None and held_node is not None
        out[~node_mask, arm_width:] = held_edge[idx[~node_mask]]
        out[node_mask, arm_width:] = held_node[idx[node_mask] - boundary]
    return out.reshape(*shape, out.shape[1], 4)


def all_sphere_rows(
    source: SphereSource, held_op: int | None
) -> tuple[torch.Tensor, ...]:
    """Return all edge and node rows, combining held-object geometry."""
    blocks = []
    for section, block in source.edge_chunks():
        spheres = block.spheres.flip(1) if block.reverse else block.spheres
        edge = spheres.flatten(0, 1)
        if held_op is not None:
            edge = torch.cat([edge, source.held_edge[held_op][section].flatten(0, 1)], dim=1)
        blocks.append(edge)
    node = source.node_spheres
    if held_op is not None:
        node = torch.cat([node, source.held_node[held_op]], dim=1)
    return (*blocks, node)


def pool_edge_rows(
    source: SphereSource, held_op: int | None, edge: int
) -> torch.Tensor:
    """Sphere rows along one edge."""
    num_edges = source.num_edges
    assert 0 <= edge < num_edges, f"edge {edge} outside [0, {num_edges})"
    for section, block in source.edge_chunks():
        if section.start <= edge < section.stop:
            arm = block.spheres[edge - section.start]
            if block.reverse:
                arm = arm.flip(0)
            break
    if held_op is None:
        return arm
    return torch.cat([arm, source.held_edge[held_op][edge]], dim=1)


def pool_node_row(
    source: SphereSource, held_op: int | None, node: int
) -> torch.Tensor:
    """Sphere row at one node."""
    assert 0 <= node < source.node_spheres.shape[0], (
        f"node {node} outside [0, {source.node_spheres.shape[0]})"
    )
    arm = source.node_spheres[node]
    if held_op is None:
        return arm
    return torch.cat([arm, source.held_node[held_op][node]], dim=0)


def pad_rows(ticks: int, spheres: int, device: torch.device) -> torch.Tensor:
    """[ticks, spheres, 4] of inert PAD spheres (limit <= 0, never a hit)."""
    rows = torch.zeros((ticks, spheres, 4), device=device)
    rows[..., 3] = PAD_RADIUS
    return rows


def pad_to_width(chunks: list[torch.Tensor]) -> torch.Tensor:
    """Concatenate sphere rows, padding each chunk to the widest."""
    if len(chunks) == 1:
        return chunks[0]
    width = max(int(chunk.shape[1]) for chunk in chunks)
    device = chunks[0].device
    return torch.cat([
        chunk.to(device) if chunk.shape[1] == width
        else torch.cat([chunk.to(device), pad_rows(chunk.shape[0], width - chunk.shape[1], device)], dim=1)
        for chunk in chunks
    ])


def node_pool_index(roadmap, node: int) -> int:
    """Flat gather-pool row of a roadmap node."""
    return PoolLayout(
        roadmap.num_edges, roadmap.ticks_per_edge, roadmap.num_nodes
    ).node_row(node)


def quaternion_rotate(quat: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Rotate points [..., S, 3] by unit quaternions [..., 4] (wxyz)."""
    w = quat[..., 0:1].unsqueeze(-2)  # [..., 1, 1]
    xyz = quat[..., 1:4].unsqueeze(-2)  # [..., 1, 3]
    # v' = v + 2 * cross(q_xyz, cross(q_xyz, v) + w * v)
    t = 2.0 * torch.cross(xyz.expand_as(points), points, dim=-1)
    return points + w * t + torch.cross(xyz.expand_as(t), t, dim=-1)


def transform_spheres(pose: torch.Tensor, spheres: torch.Tensor) -> torch.Tensor:
    """Apply poses [..., 7] to local-frame spheres [S, 4] -> [..., S, 4]."""
    centers = quaternion_rotate(pose[..., 3:7], spheres[..., :3].expand(*pose.shape[:-1], -1, -1))
    centers = centers + pose[..., :3].unsqueeze(-2)
    radii = spheres[..., 3:4].expand(*pose.shape[:-1], -1, -1)
    return torch.cat([centers, radii], dim=-1)


def compose_pose(parent: torch.Tensor, child: torch.Tensor) -> torch.Tensor:
    """parent [..., 7] o child [7] -> [..., 7] (child expressed in parent frame)."""
    child = child.expand(*parent.shape[:-1], 7)
    pw, pv = parent[..., 3:4], parent[..., 4:7]
    cw, cv = child[..., 3:4], child[..., 4:7]
    w = pw * cw - (pv * cv).sum(-1, keepdim=True)
    v = pw * cv + cw * pv + torch.cross(pv, cv, dim=-1)
    position = parent[..., :3] + quaternion_rotate(
        parent[..., 3:7], child[..., :3].unsqueeze(-2)
    ).squeeze(-2)
    return torch.cat([position, w, v], dim=-1)


def held_spheres_at(
    tool: torch.Tensor, grasp_pose: torch.Tensor, obj_spheres: torch.Tensor
) -> torch.Tensor:
    """[..., So, 4] held-object spheres composed through the grasp at each
    tool pose (grasp_pose: [7] tool_from_object; obj_spheres: [So, 4]
    object frame)."""
    pose = compose_pose(tool, grasp_pose.to(tool.device))
    return transform_spheres(pose, obj_spheres.to(tool.device))


def build_held_pools(
    source: SphereSource,
    op: int,
    grasp_pose: torch.Tensor,
    obj_spheres: torch.Tensor,
    tolerance: float = TableConfig.held_geometry_tolerance,
) -> None:
    """Precompute held-object spheres aligned with the node/edge sphere pools.

    grasp_pose: [7] tool_from_object. obj_spheres: [S, 4] object local frame.
    Composed once per (agent, op); the search only gathers. An op that holds the
    same geometry in the tool frame as an earlier one (within `tolerance`, m)
    shares that op's pools: source.held_owner names it.
    """
    device = source.device
    grasp_pose = grasp_pose.to(device=device, dtype=torch.float32)
    obj_spheres = obj_spheres.to(device=device, dtype=torch.float32)
    shape = transform_spheres(grasp_pose, obj_spheres)
    owner = next((other for other, held in source.held_shape.items() if held.shape == shape.shape
                  and bool((held - shape).abs().max() <= tolerance)), op)
    source.held_owner[op] = owner
    if owner != op:
        source.held_node[op], source.held_edge[op] = source.held_node[owner], source.held_edge[owner]
        return
    source.held_shape[op] = shape
    source.held_node[op] = held_spheres_at(source.node_tool, grasp_pose, obj_spheres)
    if len(source.edge_blocks) == 1:
        source.held_edge[op] = held_spheres_at(source.edge_tool, grasp_pose, obj_spheres)
    else:
        held = obj_spheres.new_empty(source.num_edges, source.ticks_per_edge, obj_spheres.shape[0], 4)
        for section, block in source.edge_chunks():
            tool = block.tools.flip(1) if block.reverse else block.tools
            held[section] = held_spheres_at(tool, grasp_pose, obj_spheres)
        source.held_edge[op] = held


def stage_grasps(spec) -> dict:
    """op -> the stage primitive whose grasp composes that op's held pools
    (alternative realizations must agree on the grasp)."""
    grasped: dict = {}
    for stage in spec.stages:
        for prim in stage.manips:
            if prim.op in spec.spheres.held_node and prim.op not in grasped:
                grasped[prim.op] = prim
            elif prim.op in grasped:
                assert torch.equal(prim.grasp_pose, grasped[prim.op].grasp_pose), (
                    f"op {prim.op}: alternative realizations disagree on the grasp"
                )
    return grasped


def reduce_swept(spheres: torch.Tensor, voxel: float, max_spheres: int) -> torch.Tensor:
    """Sound over-approximation of a sphere union with fewer spheres.

    Buckets sphere centres on a voxel grid; each occupied voxel becomes one
    sphere at the mean member centre with radius max_i(r_i + |c_i - mean|),
    which contains every member. Falls back to coarser voxels until the
    result fits max_spheres. Input [M, 4] -> output [M', 4] on same device.
    """
    device = spheres.device
    # CPU: CUDA index_add_/scatter atomics are order-nondeterministic and
    # would let boundary sphere pairs flip between runs; sets are small.
    spheres = spheres[spheres[:, 3] > 0].cpu()  # drop padding
    assert spheres.shape[0] > 0, "empty swept volume"
    # 21 bits per axis, offset to unsigned: ±2^20 cells (~60 km at 6 cm
    # voxels). The packed key is monotone in lexicographic (x, y, z), so
    # unique order and inverse match torch.unique(dim=0) on the rows —
    # bit-identical results — while dodging that call's TorchScript row
    # dedup, which dominated the gather phase in profiles.
    off = 1 << 20
    scale = 1.0
    while True:
        cell = voxel * scale
        keys = torch.floor(spheres[:, :3] / cell).to(torch.long)
        # min/max, NOT abs(): non-finite centres cast to INT64_MIN, whose
        # abs() is still negative and would slip past an abs()-based guard.
        assert -off < keys.min() and keys.max() < off, \
            "sphere centres out of voxel-key range (non-finite or >60 km?)"
        packed = ((keys[:, 0] + off) << 42) | ((keys[:, 1] + off) << 21) | (keys[:, 2] + off)
        unique, inverse = torch.unique(packed, return_inverse=True)
        if unique.shape[0] <= max_spheres:
            break
        scale *= 1.5
    count = unique.shape[0]
    sums = torch.zeros((count, 3), device=spheres.device, dtype=spheres.dtype)
    sums.index_add_(0, inverse, spheres[:, :3])
    members = torch.zeros(count, device=spheres.device, dtype=spheres.dtype)
    members.index_add_(0, inverse, torch.ones_like(spheres[:, 0]))
    centers = sums / members.unsqueeze(1)
    reach = (spheres[:, :3] - centers[inverse]).norm(dim=1) + spheres[:, 3]
    radii = torch.zeros(count, device=spheres.device, dtype=spheres.dtype)
    radii.scatter_reduce_(0, inverse, reach, reduce="amax")
    return torch.cat([centers, radii.unsqueeze(1)], dim=1).to(device)


def reduce_swept_blocks(
    blocks: list[torch.Tensor], voxel: float, max_spheres: int
) -> torch.Tensor:
    """reduce_swept over sphere blocks [T, S, 4] (one sphere set per row),
    keeping exact every sphere that does not move across its block's rows: a
    static sphere (an arm's fixed base) merged into a voxel would inflate by
    the voxel's spread, falsely overlapping nearby geometry."""
    static, moving = [], []
    for block in blocks:
        still = (block == block[:1]).all(dim=-1).all(dim=0)
        static.append(block[0, still])
        moving.append(block[:, ~still].reshape(-1, 4))
    static = torch.cat(static).cpu()
    static = torch.unique(static[static[:, 3] > 0], dim=0)
    moving = torch.cat(moving)
    if not bool((moving[:, 3] > 0).any()):
        assert static.shape[0] > 0, "empty swept volume"
        return static.to(blocks[0].device)
    reduced = reduce_swept(moving, voxel, max_spheres)
    return torch.cat([static.to(reduced.device), reduced])


def pad_sphere_sets(sets: list[torch.Tensor]) -> torch.Tensor:
    """Stack variable-size [S_i, 4] sets into [K, S_max, 4] with PAD_RADIUS."""
    assert sets, "no sphere sets to pad"
    width = max(s.shape[0] for s in sets)
    device = sets[0].device
    out = torch.zeros((len(sets), width, 4), device=device, dtype=torch.float32)
    out[..., 3] = PAD_RADIUS
    for row, spheres in enumerate(sets):
        out[row, : spheres.shape[0]] = spheres
    return out


def row_bounds(rows: torch.Tensor) -> torch.Tensor:
    """Bound each sphere row with one conservative sphere."""
    if rows.shape[1] == 0:
        bounds = rows.new_zeros((rows.shape[0], 4))
        bounds[:, 3] = PAD_RADIUS
        return bounds
    real = rows[..., 3:] > 0
    x = rows[..., :3]
    center = (
        torch.where(real, x, torch.inf).amin(dim=1)
        + torch.where(real, x, -torch.inf).amax(dim=1)
    ) / 2
    center = torch.where(real.any(dim=1), center, torch.zeros_like(center))
    radius = ((x - center.unsqueeze(1)).norm(dim=-1) + rows[..., 3]).amax(dim=1)
    return torch.cat([center, radius.unsqueeze(1)], dim=1)


def cluster_bounds(rows: torch.Tensor, k: int = GATE_CLUSTERS) -> torch.Tensor:
    """[R, S, 4] sphere sets -> [R, k, 4] cluster bounding spheres (chunks are
    spatially coherent: pool order follows the kinematic chain). Every real
    sphere lies inside its chunk's bound, so the gate over these is a
    conservative SUPERSET of the narrow verdicts; all-PAD chunks collapse
    to inert PAD bounds."""
    r, s = rows.shape[0], rows.shape[1]
    width = -(-s // k)  # ceil
    if width * k > s:
        rows = torch.cat([rows, pad_rows(r, width * k - s, rows.device)], dim=1)
    return row_bounds(rows.reshape(r * k, width, 4)).reshape(r, k, 4)


def swept_envelope(spheres: torch.Tensor, counts: list[int] | None = None) -> torch.Tensor:
    """Inflate each row's spheres to cover the motion to its neighbor rows. `counts` splits the
    rows into independent paths (no motion between one path's last row and the next's first)."""
    if spheres.shape[0] < 2:
        return spheres
    step = (spheres[1:, :, :3] - spheres[:-1, :, :3]).norm(dim=-1)
    if counts is not None and len(counts) > 1:
        step[torch.tensor(counts[:-1]).cumsum(0).to(step.device) - 1] = 0.0
    zero = torch.zeros_like(step[:1])
    # Half the center step covers its chord; 10% also covers the short FK arc.
    inflation = 0.55 * torch.maximum(
        torch.cat((zero, step)), torch.cat((step, zero))
    )
    out = spheres.clone()
    radius = spheres[:, :, 3]
    out[:, :, 3] = torch.where(radius > 0, radius + inflation, radius)
    return out
