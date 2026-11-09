# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Triton kernel for collision checks between robots: does any sphere of one set overlap another?

`overlap_any(a [A, T, Sa, 4], b [B, T, Sb, 4]) -> [A, B] bool` compares sphere sets tick
by tick (T=1 for plain set-vs-set) without materializing a distance matrix. Each pair is
decided exactly, with no accumulation, so results do not depend on launch shape or chunking;
a CPU reference implements the same predicate. `overlap_swept` extends it to spheres moving
straight between ticks, for parts thin enough to slip between two ticks.
"""
from __future__ import annotations

import functools

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only torch install: no triton wheel.
    triton = None

# CUDA grid dims y/z are hardware-capped; dim x (A) allows 2^31-1. Public:
# refine.geometry sizes its paired-axis chunks against it.
GRID_YZ_MAX = 65535
# CPU reference path: cap the materialized [chunk, B, T, Sa, Sb] pair domain.
_REF_ELEMENT_CAP = 32_000_000
# Cluster spheres per row in gate_pairs' mid phase (spheres.cluster_bounds
# builds them). 8 splits a 48-sphere arm into ~link-sized chunks: fine enough
# to separate adjacent arms, coarse enough that the k x k test stays cheap.
GATE_CLUSTERS = 8
# Outward rounding for the conservative gate only. Bound construction and
# squared-distance evaluation can otherwise turn a near-tangent narrow hit
# into equality in fp32, which the strict gate would drop.
_GATE_GUARD = 16.0 * torch.finfo(torch.float32).eps
# gate_pairs tile: one program per BR x BU tile of the [R, U] pair domain.
_GATE_TILE = 64
# overlap_pairs tile: each program walks its pair's Sa x Sb domain in
# [BA, BB] register tiles. 16 measured fastest at the real 75-80 sphere
# widths (bigger tiles only add masked-refiner waste); one warp per program.
_PAIR_TILE = 16


if triton is not None:
    _GATE_GUARD_TL = tl.constexpr(_GATE_GUARD)

    @triton.jit
    def _guarded_gate_limit(ar, br, margin):
        limit = ar + br + margin
        return limit + _GATE_GUARD_TL * (tl.abs(ar) + tl.abs(br) + tl.abs(margin))

    @triton.jit(
        do_not_specialize=["a_sA", "a_sT", "a_sS", "b_sB", "b_sT", "b_sS",
                           "o_sA", "o_sB", "o_sT"]
    )
    def _overlap_kernel(
        a_ptr, b_ptr, out_ptr,
        SA, SB,
        a_sA, a_sT, a_sS,
        b_sB, b_sT, b_sS,
        o_sA, o_sB, o_sT,
        margin,
        BLOCK: tl.constexpr,
    ):
        """One program per (A, B, t): OR of sphere-pair overlaps into out[A, B, t]."""
        # Program ids are i32; the id * stride products overflow i32 on pools
        # past 2^31 elements, so promote before multiplying.
        pa = tl.program_id(0).to(tl.int64)
        pb = tl.program_id(1).to(tl.int64)
        pt = tl.program_id(2).to(tl.int64)
        a_base = a_ptr + pa * a_sA + pt * a_sT
        b_base = b_ptr + pb * b_sB + pt * b_sT
        js = tl.arange(0, BLOCK)
        hit = tl.zeros((BLOCK,), dtype=tl.int1)
        for j0 in range(0, SB, BLOCK):
            jm = j0 + js < SB
            boff = b_base + (j0 + js) * b_sS
            bx = tl.load(boff + 0, mask=jm, other=0.0)
            by = tl.load(boff + 1, mask=jm, other=0.0)
            bz = tl.load(boff + 2, mask=jm, other=0.0)
            # Masked refiners get a hugely negative radius: limit <= 0, never a hit.
            br = tl.load(boff + 3, mask=jm, other=-1.0e9)
            for i in range(0, SA):
                aoff = a_base + i * a_sS
                ax = tl.load(aoff + 0)
                ay = tl.load(aoff + 1)
                az = tl.load(aoff + 2)
                ar = tl.load(aoff + 3)
                dx = ax - bx
                dy = ay - by
                dz = az - bz
                d2 = dx * dx + dy * dy + dz * dz
                limit = ar + br + margin
                hit |= (limit > 0) & (d2 < limit * limit)
        any_hit = tl.max(hit.to(tl.int32), axis=0)
        tl.store(out_ptr + pa * o_sA + pb * o_sB + pt * o_sT, any_hit.to(tl.int8))

    @triton.jit(do_not_specialize=["R", "U"])
    def _gate_kernel(
        ab_ptr, bb_ptr, ac_ptr, bc_ptr, counts_ptr, offsets_ptr, keys_ptr,
        R, U, margin,
        K: tl.constexpr, BR: tl.constexpr, BU: tl.constexpr, EMIT: tl.constexpr,
    ):
        """One program per BR x BU tile of the [R, U] pair domain: whole-row
        bound test, then the K x K cluster refinement on tiles with any
        survivor. EMIT=False stores the tile's survivor count; EMIT=True
        re-derives the tile and writes its r * U + u keys compactly at the
        tile's offset (the exclusive scan of the counts) — the [R, U]
        matrix never materializes."""
        pr = tl.program_id(0)
        pu = tl.program_id(1)
        rs = pr.to(tl.int64) * BR + tl.arange(0, BR)
        us = pu.to(tl.int64) * BU + tl.arange(0, BU)
        rm, um = rs < R, us < U
        # Masked rows get a hugely negative radius: limit <= 0, never a hit.
        ax = tl.load(ab_ptr + rs * 4 + 0, mask=rm, other=0.0)
        ay = tl.load(ab_ptr + rs * 4 + 1, mask=rm, other=0.0)
        az = tl.load(ab_ptr + rs * 4 + 2, mask=rm, other=0.0)
        ar = tl.load(ab_ptr + rs * 4 + 3, mask=rm, other=-1.0e9)
        bx = tl.load(bb_ptr + us * 4 + 0, mask=um, other=0.0)
        by = tl.load(bb_ptr + us * 4 + 1, mask=um, other=0.0)
        bz = tl.load(bb_ptr + us * 4 + 2, mask=um, other=0.0)
        br = tl.load(bb_ptr + us * 4 + 3, mask=um, other=-1.0e9)
        dx = ax[:, None] - bx[None, :]
        dy = ay[:, None] - by[None, :]
        dz = az[:, None] - bz[None, :]
        d2 = dx * dx + dy * dy + dz * dz
        lim = _guarded_gate_limit(ar[:, None], br[None, :], margin)
        hit = (lim > 0) & (d2 < lim * lim)
        if tl.max(hit.to(tl.int32)) > 0:
            fine = tl.zeros((BR, BU), dtype=tl.int1)
            for ka in range(K):
                aoff = ac_ptr + (rs * K + ka) * 4
                cax = tl.load(aoff + 0, mask=rm, other=0.0)
                cay = tl.load(aoff + 1, mask=rm, other=0.0)
                caz = tl.load(aoff + 2, mask=rm, other=0.0)
                car = tl.load(aoff + 3, mask=rm, other=-1.0e9)
                for kb in range(K):
                    boff = bc_ptr + (us * K + kb) * 4
                    cbx = tl.load(boff + 0, mask=um, other=0.0)
                    cby = tl.load(boff + 1, mask=um, other=0.0)
                    cbz = tl.load(boff + 2, mask=um, other=0.0)
                    cbr = tl.load(boff + 3, mask=um, other=-1.0e9)
                    ex = cax[:, None] - cbx[None, :]
                    ey = cay[:, None] - cby[None, :]
                    ez = caz[:, None] - cbz[None, :]
                    e2 = ex * ex + ey * ey + ez * ez
                    liml = _guarded_gate_limit(car[:, None], cbr[None, :], margin)
                    fine |= (liml > 0) & (e2 < liml * liml)
            hit &= fine
        pid = pr * tl.num_programs(1) + pu
        if EMIT:
            flat = tl.ravel(hit)  # row-major: keys are (r, u) lex INSIDE a tile
            scan = tl.cumsum(flat.to(tl.int32), axis=0) - flat.to(tl.int32)
            base = tl.load(offsets_ptr + pid)
            tl.store(keys_ptr + base + scan, tl.ravel(rs[:, None] * U + us[None, :]),
                     mask=flat)
        else:
            tl.store(counts_ptr + pid, tl.sum(hit.to(tl.int32)))

    @triton.jit(do_not_specialize=["SA", "SB", "a_sR", "a_sS", "b_sR", "b_sS"])
    def _pair_kernel(
        a_ptr, b_ptr, ai_ptr, bi_ptr, out_ptr,
        SA, SB,
        a_sR, a_sS, b_sR, b_sS,
        margin,
        BA: tl.constexpr, BB: tl.constexpr,
    ):
        """One program per listed pair: any-overlap of a[ai[p]] vs b[bi[p]],
        the Sa x Sb domain walked in [BA, BB] register tiles. Both sphere
        sets load as coalesced vectors straight from the pools — feeding the
        T-axis kernel pairs instead would need gathered [P, S, 4] row copies."""
        p = tl.program_id(0).to(tl.int64)
        a_base = a_ptr + tl.load(ai_ptr + p) * a_sR
        b_base = b_ptr + tl.load(bi_ptr + p) * b_sR
        iis = tl.arange(0, BA)
        js = tl.arange(0, BB)
        hit = tl.zeros((BA, BB), dtype=tl.int1)
        for i0 in range(0, SA, BA):
            im = i0 + iis < SA
            aoff = a_base + (i0 + iis) * a_sS
            ax = tl.load(aoff + 0, mask=im, other=0.0)
            ay = tl.load(aoff + 1, mask=im, other=0.0)
            az = tl.load(aoff + 2, mask=im, other=0.0)
            # Masked refiners get a hugely negative radius: limit <= 0, no hit.
            ar = tl.load(aoff + 3, mask=im, other=-1.0e9)
            for j0 in range(0, SB, BB):
                jm = j0 + js < SB
                boff = b_base + (j0 + js) * b_sS
                bx = tl.load(boff + 0, mask=jm, other=0.0)
                by = tl.load(boff + 1, mask=jm, other=0.0)
                bz = tl.load(boff + 2, mask=jm, other=0.0)
                br = tl.load(boff + 3, mask=jm, other=-1.0e9)
                dx = ax[:, None] - bx[None, :]
                dy = ay[:, None] - by[None, :]
                dz = az[:, None] - bz[None, :]
                d2 = dx * dx + dy * dy + dz * dz
                limit = ar[:, None] + br[None, :] + margin
                hit |= (limit > 0) & (d2 < limit * limit)
        tl.store(out_ptr + p, tl.max(tl.ravel(hit).to(tl.int32), axis=0).to(tl.int8))

    @triton.jit(do_not_specialize=["T", "SA", "SB", "a_sR", "a_sT", "a_sS",
                                   "b_sR", "b_sT", "b_sS"])
    def _aligned_pair_kernel(
        a_ptr, b_ptr, ai_ptr, bi_ptr, out_ptr,
        T, SA, SB,
        a_sR, a_sT, a_sS,
        b_sR, b_sT, b_sS,
        margin,
        BA: tl.constexpr, BB: tl.constexpr,
    ):
        """One program per listed pair; ticks stay aligned."""
        p = tl.program_id(0).to(tl.int64)
        a_row = a_ptr + tl.load(ai_ptr + p) * a_sR
        b_row = b_ptr + tl.load(bi_ptr + p) * b_sR
        iis = tl.arange(0, BA)
        js = tl.arange(0, BB)
        hit = tl.zeros((BA, BB), dtype=tl.int1)
        for t in range(0, T):
            # Promote before multiplying: t * stride overflows i32 at scale.
            a_base = a_row + t.to(tl.int64) * a_sT
            b_base = b_row + t.to(tl.int64) * b_sT
            for i0 in range(0, SA, BA):
                im = i0 + iis < SA
                aoff = a_base + (i0 + iis) * a_sS
                ax = tl.load(aoff + 0, mask=im, other=0.0)
                ay = tl.load(aoff + 1, mask=im, other=0.0)
                az = tl.load(aoff + 2, mask=im, other=0.0)
                # Masked refiners get a hugely negative radius: limit <= 0, no hit.
                ar = tl.load(aoff + 3, mask=im, other=-1.0e9)
                for j0 in range(0, SB, BB):
                    jm = j0 + js < SB
                    boff = b_base + (j0 + js) * b_sS
                    bx = tl.load(boff + 0, mask=jm, other=0.0)
                    by = tl.load(boff + 1, mask=jm, other=0.0)
                    bz = tl.load(boff + 2, mask=jm, other=0.0)
                    br = tl.load(boff + 3, mask=jm, other=-1.0e9)
                    dx = ax[:, None] - bx[None, :]
                    dy = ay[:, None] - by[None, :]
                    dz = az[:, None] - bz[None, :]
                    d2 = dx * dx + dy * dy + dz * dz
                    limit = ar[:, None] + br[None, :] + margin
                    hit |= (limit > 0) & (d2 < limit * limit)
        tl.store(out_ptr + p, tl.max(tl.ravel(hit).to(tl.int32), axis=0).to(tl.int8))


def _overlap_per_tick_ref(a: torch.Tensor, b: torch.Tensor, margin: float) -> torch.Tensor:
    """The predicate written literally, chunked over A to bound memory."""
    na, t = a.shape[0], a.shape[1]
    per_row = max(1, b.shape[0] * a.shape[1] * a.shape[2] * b.shape[2])
    chunk = max(1, _REF_ELEMENT_CAP // per_row)
    out = torch.zeros((na, b.shape[0], t), dtype=torch.bool, device=a.device)
    for start in range(0, na, chunk):
        ca = a[start : start + chunk]
        d2 = (ca[:, None, :, :, None, :3] - b[None, :, :, None, :, :3]).square().sum(-1)
        limit = ca[:, None, :, :, None, 3] + b[None, :, :, None, :, 3] + margin
        hit = (limit > 0) & (d2 < limit * limit)  # [chunk, B, T, Sa, Sb]
        out[start : start + chunk] = hit.any(-1).any(-1)
    return out


def overlap_per_tick(a: torch.Tensor, b: torch.Tensor, margin: float, *,
                     reverse_a: bool = False, reverse_b: bool = False) -> torch.Tensor:
    """a [A, T, Sa, 4] vs b [B, T, Sb, 4] -> [A, B, T] bool: per-tick verdicts
    on the paired axis (the kernel's native output; overlap_any reduces it).
    Row-paired per-tick checks put the paired work on T with A = B = 1."""
    assert a.ndim == 4 and b.ndim == 4 and a.shape[3] == 4 and b.shape[3] == 4
    assert a.shape[1] == b.shape[1], "paired axis T must match"
    assert a.device == b.device, "sphere sets must live on one device"
    if not a.is_cuda:
        return _overlap_per_tick_ref(a.flip(1) if reverse_a else a,
                                     b.flip(1) if reverse_b else b, margin)
    assert triton is not None, "CUDA sphere pools need triton (torch cu wheels ship it)"
    assert a.dtype == torch.float32 and b.dtype == torch.float32, "pools are fp32"
    na, t, sa = a.shape[:3]
    nb, sb = b.shape[0], b.shape[2]
    if min(na, nb, t, sa, sb) == 0:
        return torch.zeros((na, nb, t), dtype=torch.bool, device=a.device)
    assert max(nb, t) <= GRID_YZ_MAX, "B and T ride CUDA grid y/z; put the big axis on A"
    if a.stride(3) != 1:
        a = a.contiguous()
    if b.stride(3) != 1:
        b = b.contiguous()
    out = torch.empty((na, nb, t), dtype=torch.bool, device=a.device)
    _overlap_kernel[(na, nb, t)](
        a[:, -1:] if reverse_a else a, b[:, -1:] if reverse_b else b, out,
        sa, sb,
        a.stride(0), -a.stride(1) if reverse_a else a.stride(1), a.stride(2),
        b.stride(0), -b.stride(1) if reverse_b else b.stride(1), b.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        float(margin),
        BLOCK=128,
    )
    return out


def overlap_any(a: torch.Tensor, b: torch.Tensor, margin: float, *,
                reverse_a: bool = False, reverse_b: bool = False) -> torch.Tensor:
    """a [A, T, Sa, 4] vs b [B, T, Sb, 4] -> [A, B] bool (see module docstring)."""
    per_tick = overlap_per_tick(a, b, margin, reverse_a=reverse_a, reverse_b=reverse_b)
    return per_tick[..., 0] if per_tick.shape[-1] == 1 else per_tick.any(dim=-1)


def overlap_swept(a: torch.Tensor, b: torch.Tensor, margin: float, *, chunk: int = 1 << 24) -> torch.Tensor:
    """a [A, T, Sa, 4], spheres moving straight from tick to tick, vs b [B, Sb, 4] -> [A, B]
    bool: overlap_any's predicate at every tick and along every step of a sphere present at both
    of its ends (radius > 0; a padded slot only appears or vanishes). A row and a set whose
    bounding spheres are apart are clear (a row's bound holds its steps too); overlap_pairs
    decides the other pairs' ticks, a sphere bounding each step finds the pairs a step may touch,
    and _step_gaps decides those exactly. `chunk`: spheres, or sphere pairs, materialized at once."""
    from cuarms.spheres import row_bounds

    rows, ticks, width = a.shape[:3]
    out = torch.zeros((rows, len(b)), dtype=torch.bool, device=a.device)
    if not rows or not len(b) or not width:
        return out
    flat = a.flatten(1, 2)  # every tick of a row as one set
    bound_a, bound_b = row_bounds(flat), row_bounds(b)
    centers = torch.cdist(bound_a[:, :3], bound_b[:, :3], compute_mode="donot_use_mm_for_euclid_dist")  # no TF32
    row, other = (centers - bound_a[:, 3:] - bound_b[:, 3] < margin + _GATE_GUARD).nonzero(as_tuple=True)
    out[row, other] = overlap_pairs(flat, b, row, other, margin)
    if ticks < 2:
        return out
    open_ = ~out[row, other]
    row, other = row[open_], other[open_]
    row_chunk = max(1, chunk // max(1, (ticks - 1) * width))
    pair_chunk = max(1, chunk // max(1, (ticks - 1) * width * b.shape[1]))
    for first in range(0, rows, row_chunk):
        inside = (row >= first) & (row < first + row_chunk)
        if not bool(inside.any()):
            continue
        local, sets = row[inside] - first, other[inside]
        part = a[first:first + row_chunk]
        start, end = part[:, :-1], part[:, 1:]  # [rows, T-1, Sa, 4]
        present = (start[..., 3:] > 0) & (end[..., 3:] > 0)
        along = torch.where(present, end[..., :3] - start[..., :3], 0.0)
        bounds = torch.cat([start[..., :3] + along / 2, start[..., 3:] + along.norm(dim=-1, keepdim=True) / 2], -1)
        near = overlap_pairs(bounds.flatten(1, 2), b, local, sets, margin)
        local, sets = local[near], sets[near]
        for at in range(0, len(local), pair_chunk):
            step, s = local[at:at + pair_chunk], sets[at:at + pair_chunk]
            hit = (_step_gaps(start[step].flatten(1, 2), along[step].flatten(1, 2), b[s]) < margin).flatten(1).any(dim=1)
            out[first + step[hit], s[hit]] = True
    return out


def _step_gaps(start: torch.Tensor, along: torch.Tensor, spheres: torch.Tensor) -> torch.Tensor:
    """[P, Sa, Sb]: how close each sphere moving from start [P, Sa, 4] by along [P, Sa, 3] comes
    to each sphere [P, Sb, 4] (centre distance at the step's closest point, less both radii)."""
    offset = spheres[:, None, :, :3] - start[:, :, None, :3]  # [P, Sa, Sb, 3]
    direction = along[:, :, None]
    fraction = ((offset * direction).sum(-1) / direction.square().sum(-1).clamp_min(1e-12)).clamp(0, 1)
    nearest = (offset - fraction[..., None] * direction).norm(dim=-1)
    return nearest - start[:, :, None, 3] - spheres[:, None, :, 3]


def _gate_pairs_ref(a_bounds, b_bounds, a_clusters, b_clusters, margin):
    """The gate predicate written literally, chunked over R to bound memory;
    keys come out in (r, u) lex order (nonzero order)."""

    def overlaps(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        d2 = (a[..., :3] - b[..., :3]).square().sum(-1)
        limit = a[..., 3] + b[..., 3] + margin
        limit = limit + _GATE_GUARD * (
            a[..., 3].abs() + b[..., 3].abs() + abs(margin)
        )
        return (limit > 0) & (d2 < limit * limit)

    nr, nu, k = a_bounds.shape[0], b_bounds.shape[0], a_clusters.shape[1]
    out = []
    chunk = max(1, _REF_ELEMENT_CAP // max(1, nu * k * k))
    for c0 in range(0, nr, chunk):
        c1 = min(c0 + chunk, nr)
        broad = overlaps(a_bounds[c0:c1, None], b_bounds[None, :])
        fine = overlaps(
            a_clusters[c0:c1, None, :, None], b_clusters[None, :, None, :]
        ).any(-1).any(-1)
        pairs = (broad & fine).nonzero()
        out.append((pairs[:, 0] + c0) * nu + pairs[:, 1])
    return torch.cat(out)


def gate_pairs(
    a_bounds: torch.Tensor,
    b_bounds: torch.Tensor,
    a_clusters: torch.Tensor,
    b_clusters: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Row-pair candidate gate: whole-row bounding spheres [R, 4] x [U, 4]
    refined by per-row cluster spheres [R, K, 4] x [U, K, 4] -> [P] int64
    keys r * U + u, one per pair where the whole-row bounds overlap AND some
    cluster pair overlaps (both at `margin`). Key ORDER is unspecified
    (CUDA: tile-scan; CPU: lex) — callers sort what they keep; the SET is
    deterministic and device-invariant.

    A conservative superset of the narrow full-set verdict by the triangle
    inequality, provided every real sphere of a row lies inside its row bound
    and inside one of its cluster spheres (spheres.row_bounds /
    cluster_bounds construct exactly that; radius >= member radius also keeps
    the limit > 0 PAD gate conservative). The gate alone rounds its limit
    outward by a scale-relative fp32 guard; exact narrow predicates retain
    their original strict comparison. No matmul/TF32 or cross-element float
    accumulation is used."""
    nr, nu, k = a_bounds.shape[0], b_bounds.shape[0], a_clusters.shape[1]
    assert a_bounds.shape == (nr, 4) and b_bounds.shape == (nu, 4)
    assert a_clusters.shape == (nr, k, 4) and b_clusters.shape == (nu, k, 4)
    assert a_bounds.device == b_bounds.device == a_clusters.device == b_clusters.device
    if nr == 0 or nu == 0:
        return torch.zeros(0, dtype=torch.int64, device=a_bounds.device)
    if not a_bounds.is_cuda:
        return _gate_pairs_ref(a_bounds, b_bounds, a_clusters, b_clusters, margin)
    assert triton is not None, "CUDA sphere pools need triton (torch cu wheels ship it)"
    assert all(t.dtype == torch.float32 for t in (a_bounds, b_bounds, a_clusters, b_clusters))
    assert triton.cdiv(nu, _GATE_TILE) <= GRID_YZ_MAX, "U rides CUDA grid y; big axis on R"
    tensors = [t.contiguous() for t in (a_bounds, b_bounds, a_clusters, b_clusters)]
    grid = (triton.cdiv(nr, _GATE_TILE), triton.cdiv(nu, _GATE_TILE))
    counts = torch.empty(grid[0] * grid[1], dtype=torch.int32, device=a_bounds.device)
    _gate_kernel[grid](*tensors, counts, counts, counts, nr, nu, float(margin),
                       K=k, BR=_GATE_TILE, BU=_GATE_TILE, EMIT=False)
    ends = torch.cumsum(counts, 0)  # int64: totals may pass 2^31 at scale
    total = int(ends[-1])
    keys = torch.empty(total, dtype=torch.int64, device=a_bounds.device)
    if total:
        _gate_kernel[grid](*tensors, counts, ends - counts, keys, nr, nu, float(margin),
                           K=k, BR=_GATE_TILE, BU=_GATE_TILE, EMIT=True)
    return keys


def _overlap_pairs_ref(a, b, ai, bi, margin):
    """The predicate written literally over gathered pairs, chunked to
    bound memory."""
    out = torch.zeros(ai.shape[0], dtype=torch.bool, device=a.device)
    chunk = max(1, _REF_ELEMENT_CAP // max(1, a.shape[1] * b.shape[1]))
    for c0 in range(0, ai.shape[0], chunk):
        ca = a[ai[c0 : c0 + chunk]].unsqueeze(0)  # [1, p, Sa, 4]
        cb = b[bi[c0 : c0 + chunk]].unsqueeze(0)
        out[c0 : c0 + chunk] = _overlap_per_tick_ref(ca, cb, margin)[0, 0]
    return out


def overlap_pairs(
    a: torch.Tensor, b: torch.Tensor, ai: torch.Tensor, bi: torch.Tensor, margin: float
) -> torch.Tensor:
    """a [Ra, Sa, 4] x b [Rb, Sb, 4] with pair index lists ai/bi [P] int64
    -> [P] bool: any-overlap per listed pair (the module predicate). The
    pools are read in place — no gathered [P, S, 4] row copies. Same
    determinism argument as overlap_per_tick: per-pair elementwise math +
    boolean OR, chunk- and tile-invariant by construction."""
    assert a.ndim == 3 and b.ndim == 3 and a.shape[2] == 4 and b.shape[2] == 4
    assert ai.shape == bi.shape and ai.ndim == 1
    assert a.device == b.device == ai.device == bi.device, "pairs live with their pools"
    if ai.shape[0] == 0 or min(a.shape[1], b.shape[1]) == 0:
        return torch.zeros(ai.shape[0], dtype=torch.bool, device=a.device)
    if not a.is_cuda:
        return _overlap_pairs_ref(a, b, ai, bi, margin)
    assert triton is not None, "CUDA sphere pools need triton (torch cu wheels ship it)"
    assert a.dtype == torch.float32 and b.dtype == torch.float32, "pools are fp32"
    assert ai.dtype == torch.int64 and bi.dtype == torch.int64
    if a.stride(2) != 1:
        a = a.contiguous()
    if b.stride(2) != 1:
        b = b.contiguous()
    out = torch.empty(ai.shape[0], dtype=torch.bool, device=a.device)
    _pair_kernel[(ai.shape[0],)](
        a, b, ai.contiguous(), bi.contiguous(), out,
        a.shape[1], b.shape[1],
        a.stride(0), a.stride(1),
        b.stride(0), b.stride(1),
        float(margin),
        BA=_PAIR_TILE, BB=_PAIR_TILE, num_warps=1,
    )
    return out


def _overlap_aligned_pairs_ref(a, b, ai, bi, margin):
    """Literal tick-aligned predicate, chunked to bound memory."""
    t = a.shape[1]
    out = torch.zeros(ai.shape[0], dtype=torch.bool, device=a.device)
    chunk = max(1, _REF_ELEMENT_CAP // max(1, t * a.shape[2] * b.shape[2]))
    for c0 in range(0, ai.shape[0], chunk):
        ca = a[ai[c0 : c0 + chunk]].reshape(1, -1, a.shape[2], 4)  # [1, p*T, Sa, 4]
        cb = b[bi[c0 : c0 + chunk]].reshape(1, -1, b.shape[2], 4)
        out[c0 : c0 + chunk] = (
            _overlap_per_tick_ref(ca, cb, margin).reshape(-1, t).any(-1)
        )
    return out


def overlap_aligned_pairs(
    a: torch.Tensor, b: torch.Tensor, ai: torch.Tensor, bi: torch.Tensor, margin: float,
    *, reverse_a: bool = False, reverse_b: bool = False,
) -> torch.Tensor:
    """Exact tick-aligned overlap for listed rows, without a dense product.

    CUDA reads pools in place; the CPU reference gathers bounded chunks.
    """
    assert a.ndim == 4 and b.ndim == 4 and a.shape[3] == 4 and b.shape[3] == 4
    assert a.shape[1] == b.shape[1], "paired axis T must match"
    assert ai.shape == bi.shape and ai.ndim == 1
    assert a.device == b.device == ai.device == bi.device, "pairs live with their pools"
    if ai.shape[0] == 0 or min(a.shape[1], a.shape[2], b.shape[2]) == 0:
        return torch.zeros(ai.shape[0], dtype=torch.bool, device=a.device)
    if not a.is_cuda:
        return _overlap_aligned_pairs_ref(a.flip(1) if reverse_a else a,
                                          b.flip(1) if reverse_b else b, ai, bi, margin)
    assert triton is not None, "CUDA sphere pools need triton (torch cu wheels ship it)"
    assert a.dtype == torch.float32 and b.dtype == torch.float32, "pools are fp32"
    assert ai.dtype == torch.int64 and bi.dtype == torch.int64
    if a.stride(3) != 1:
        a = a.contiguous()
    if b.stride(3) != 1:
        b = b.contiguous()
    out = torch.empty(ai.shape[0], dtype=torch.bool, device=a.device)
    _aligned_pair_kernel[(ai.shape[0],)](
        a[:, -1:] if reverse_a else a, b[:, -1:] if reverse_b else b,
        ai.contiguous(), bi.contiguous(), out,
        a.shape[1], a.shape[2], b.shape[2],
        a.stride(0), -a.stride(1) if reverse_a else a.stride(1), a.stride(2),
        b.stride(0), -b.stride(1) if reverse_b else b.stride(1), b.stride(2),
        float(margin),
        BA=_PAIR_TILE, BB=_PAIR_TILE, num_warps=1,
    )
    return out


@functools.cache
def warm(device: torch.device | str, aligned: bool = False) -> None:
    """Pay Triton's one-time per-process cost (runtime import + CUDA module
    loads outside the timed hot path; cached, so once per device and kernel set). The
    tick-aligned pair kernel is optional because only prebuilt searches use it."""
    device = torch.device(device)
    if device.type == "cuda" and triton is not None:
        z = torch.zeros(1, 1, 1, 4, device=device)
        overlap_any(z, z, 0.0)
        zi = torch.zeros(1, dtype=torch.int64, device=device)
        overlap_pairs(z[0], z[0], zi, zi, 0.0)
        if aligned:
            overlap_aligned_pairs(z, z, zi, zi, 0.0)
        zb = torch.zeros(1, 4, device=device)
        zc = torch.zeros(1, GATE_CLUSTERS, 4, device=device)
        zb[:, 3] = zc[..., 3] = 1.0  # overlapping: forces the EMIT pass
        gate_pairs(zb, zb, zc, zc, 0.0)
