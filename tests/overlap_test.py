# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Soundness of the fused sphere-set overlap primitive.

The predicate: out[A, B] is True iff ANY (t, i, j) has
||a[A,t,i] - b[B,t,j]|| < ra + rb + margin. `reference` computes it the
direct way (norm + strict compare, no algebraic rewrites); overlap_any must
agree EXACTLY — including the negative-limit case (PAD_RADIUS padding),
where a naive squared comparison d2 < limit**2 is wrong because squaring a
negative limit flips the sign of the test.

On CUDA the Triton kernel is exercised against the same oracle; on CPU
overlap_any IS the reference path, so the CPU tests pin the predicate and
the CUDA tests pin the kernel to it.
"""
import pytest
import torch

from cuarms.overlap import (
    gate_pairs,
    overlap_aligned_pairs,
    overlap_any,
    overlap_pairs,
    overlap_per_tick,
    overlap_swept,
)
from cuarms.spheres import (
    PAD_RADIUS,
    cluster_bounds,
    pad_rows,
    pad_sphere_sets,
    row_bounds,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("reverse_a,reverse_b", [(False, True), (True, False), (True, True)])
def test_reverse_tick_views_match_dense_without_cuda_copies(device, reverse_a, reverse_b, monkeypatch):
    generator = torch.Generator().manual_seed(19)
    a = torch.rand(4, 6, 3, 4, generator=generator).to(device)[:, 1:]
    b = torch.rand(3, 6, 2, 4, generator=generator).to(device)[:, :-1]
    a[..., 3] *= 0.15
    b[..., 3] *= 0.15
    ai = torch.tensor([0, 3, 2, 1], device=device)
    bi = torch.tensor([1, 0, 2, 1], device=device)
    dense_a, dense_b = a.flip(1) if reverse_a else a, b.flip(1) if reverse_b else b
    expected = overlap_per_tick(dense_a, dense_b, 0.005)
    pairs = overlap_aligned_pairs(dense_a, dense_b, ai, bi, 0.005)
    if device == "cuda":
        def no_copy(*args, **kwargs):
            raise AssertionError("reverse CUDA predicates must read the existing sphere storage")
        monkeypatch.setattr(torch.Tensor, "flip", no_copy)
    assert torch.equal(overlap_per_tick(a, b, 0.005, reverse_a=reverse_a, reverse_b=reverse_b), expected)
    assert torch.equal(overlap_aligned_pairs(a, b, ai, bi, 0.005, reverse_a=reverse_a, reverse_b=reverse_b), pairs)


def reference(a: torch.Tensor, b: torch.Tensor, margin: float) -> torch.Tensor:
    """Literal predicate: norm-based, strict <, computed in float64."""
    a, b = a.double(), b.double()
    d = (a[:, None, :, :, None, :3] - b[None, :, :, None, :, :3]).norm(dim=-1)
    limit = a[:, None, :, :, None, 3] + b[None, :, :, None, :, 3] + margin
    return (d < limit).flatten(2).any(-1)


def random_sets(*shape, seed):
    gen = torch.Generator().manual_seed(seed)
    sets = torch.rand(*shape, 4, generator=gen)
    sets[..., 3] = sets[..., 3] * 0.2 + 0.01  # radii in [0.01, 0.21]
    return sets


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("margin", [0.0, 0.05])
@pytest.mark.parametrize(
    "sa, sb",
    [((7, 1, 9), (11, 1, 5)),      # set-vs-set (T=1): table pairwise, validity
     ((6, 4, 8), (5, 4, 3)),       # tick-aligned (shared T)
     ((300, 1, 130), (3, 1, 190))],  # Sb > one BLOCK, many programs
)
def test_matches_reference_on_random_sets(sa, sb, margin, device):
    a = random_sets(*sa, seed=11).to(device)
    b = random_sets(*sb, seed=13).to(device)
    got = overlap_any(a, b, margin).cpu()
    assert got.dtype == torch.bool
    assert torch.equal(got, reference(a.cpu(), b.cpu(), margin))


def swept_reference(a, b, margin, samples=401):
    """overlap_swept's predicate by brute force: every tick, and each step sampled densely
    (a sphere absent at either end of a step does not sweep it) -> ([A, B] hits, sampling slack)."""
    start, end = a[:, :-1], a[:, 1:]
    present = (start[..., 3:] > 0) & (end[..., 3:] > 0)
    along = torch.where(present, end[..., :3] - start[..., :3], 0.0)
    s = torch.linspace(0.0, 1.0, samples)[:, None]
    centers = start[..., None, :3] + s * along[..., None, :]  # [A, T-1, Sa, N, 3]
    moving = torch.cat([centers, start[..., None, 3:].expand(*centers.shape[:-1], 1)], -1)
    points = torch.cat([moving.flatten(1, 3), a.flatten(1, 2)], 1)  # [A, P, 4]: sampled steps and ticks
    gap = torch.cdist(points[..., :3].flatten(0, 1), b[..., :3].flatten(0, 1), compute_mode="donot_use_mm_for_euclid_dist")
    gap = gap.view(*points.shape[:2], *b.shape[:2]) - points[..., 3, None, None] - b[..., 3]
    slack = float(along.norm(dim=-1).max()) / (samples - 1)
    return (gap < margin).any(-1).any(1), slack


@pytest.mark.parametrize("device", DEVICES)
def test_overlap_swept_matches_dense_sampling(device):
    """Random sweeps over several chunks, with slots that vanish or appear mid-row: every hit a
    dense sampling of the steps finds, overlap_swept finds; nothing else beyond the sampling."""
    a = random_sets(12, 5, 3, seed=21)
    a[..., :3] = a[..., :3] * 3.0 - 1.5
    a[..., 3] = a[..., 3] * 0.2
    a[:6, 2:, 2, 3] = PAD_RADIUS  # sphere 2 vanishes after tick 1
    a[6:, :3, 1, 3] = PAD_RADIUS  # sphere 1 appears at tick 3
    b = random_sets(4, 2, seed=23)
    b[..., :3] = b[..., :3] * 3.0 - 1.5
    b[..., 3] = b[..., 3] * 0.2
    got = overlap_swept(a.to(device), b.to(device), 0.0, chunk=8).cpu()
    sampled, slack = swept_reference(a, b, 0.0)
    loose, _ = swept_reference(a, b, slack)
    assert sampled.any() and not sampled.all()
    assert not (sampled & ~got).any()
    assert not (got & ~loose).any()


@pytest.mark.parametrize("device", DEVICES)
def test_overlap_swept_finds_shallow_overlaps_far_out_with_tf32(device):
    """Forty still spheres 2.7 m from the origin, each overlapping its own set by 0.5 mm, with
    TF32 matmuls on (cuRobo turns them on): the bounding-sphere cull keeps every pair (a
    matmul-form cdist put half of them centimetres apart)."""
    centers = torch.tensor([2.0, 1.0, 1.5]) + torch.randn(40, 3, generator=torch.Generator().manual_seed(0)) * 0.01
    a = torch.cat([centers, torch.full((40, 1), 0.01)], -1)[:, None, None].expand(40, 2, 1, 4).contiguous()
    b = (a[:, 0] + torch.tensor([0.0195, 0.0, 0.0, 0.0])).contiguous()
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        got = overlap_swept(a.to(device), b.to(device), 0.0).cpu()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
    assert got.diagonal().all()


@pytest.mark.parametrize("device", DEVICES)
def test_overlap_swept_does_not_sweep_a_vanishing_slot(device):
    """A padded slot's centre sits at the origin: a sphere that vanishes there does not sweep
    across the sphere on the way; one that moves there does."""
    vanishing = torch.tensor([[[[0.3, 0.0, 0.0, 0.01]], [[0.0, 0.0, 0.0, PAD_RADIUS]]]], device=device)
    moving = torch.tensor([[[[0.3, 0.0, 0.0, 0.01]], [[0.0, 0.0, 0.0, 0.01]]]], device=device)
    b = torch.tensor([[[0.15, 0.0, 0.0, 0.01]]], device=device)
    assert not overlap_swept(vanishing, b, 0.0).any()
    assert overlap_swept(moving, b, 0.0).all()


@pytest.mark.parametrize("device", DEVICES)
def test_negative_limit_is_never_a_hit(device):
    # Two coincident spheres whose radii sum + margin is NEGATIVE: the true
    # predicate is "no hit" (distance 0 is not < a negative limit), but a
    # naive d2 < limit*limit comparison would report a hit. This is the
    # PAD_RADIUS soundness case.
    a = torch.tensor([[[[0.0, 0.0, 0.0, 0.5]]]], device=device)
    b = torch.tensor([[[[0.5, 0.0, 0.0, PAD_RADIUS]]]], device=device)
    assert not bool(overlap_any(a, b, margin=0.01))


@pytest.mark.parametrize("device", DEVICES)
def test_padding_is_inert_in_padded_batches(device):
    padded = pad_sphere_sets(
        [torch.tensor([[0.0, 0.0, 0.0, 0.1]]),
         torch.tensor([[5.0, 0.0, 0.0, 0.1], [5.1, 0.0, 0.0, 0.1]])]
    ).to(device)  # [2, 2, 4]; set 0 has one PAD_RADIUS filler at the origin
    probe = torch.tensor([[[[0.0, 0.0, 0.0, 0.1]]]], device=device)  # [1,1,1,4]
    hits = overlap_any(probe, padded.unsqueeze(1), 0.0)  # [1, 2]
    assert bool(hits[0, 0]) and not bool(hits[0, 1])


@pytest.mark.parametrize("device", DEVICES)
def test_boundary_is_strict(device):
    # dist == limit exactly (all values fp-exact): 1.0 vs 0.25 + 0.25 + 0.5.
    a = torch.tensor([[[[0.0, 0.0, 0.0, 0.25]]]], device=device)
    b = torch.tensor([[[[1.0, 0.0, 0.0, 0.25]]]], device=device)
    assert not bool(overlap_any(a, b, margin=0.5))
    assert bool(overlap_any(a, b, margin=0.5000305))  # just above


@pytest.mark.parametrize("device", DEVICES)
def test_empty_sets_never_hit(device):
    a = torch.zeros(3, 1, 0, 4, device=device)
    b = random_sets(5, 1, 4, seed=7).to(device)
    out = overlap_any(a, b, 0.1)
    assert out.shape == (3, 5) and not out.any()


@pytest.mark.parametrize("device", DEVICES)
def test_empty_tick_axis_reduces_to_false(device):
    a = torch.zeros(3, 0, 2, 4, device=device)
    b = torch.zeros(5, 0, 4, 4, device=device)
    per_tick = overlap_per_tick(a, b, 0.1)
    out = overlap_any(a, b, 0.1)
    assert per_tick.shape == (3, 5, 0) and per_tick.dtype == torch.bool
    assert out.shape == (3, 5) and out.dtype == torch.bool and not out.any()


def test_ref_chunking_is_result_invariant(monkeypatch):
    # The CPU path chunks over A to bound memory; forcing a tiny cap makes
    # every row its own chunk and must not change a single bit.
    import cuarms.overlap as ov

    a = random_sets(37, 2, 11, seed=3)
    b = random_sets(23, 2, 13, seed=5)
    whole = overlap_any(a, b, 0.05)
    monkeypatch.setattr(ov, "_REF_ELEMENT_CAP", 1)
    assert torch.equal(overlap_any(a, b, 0.05), whole)
    assert torch.equal(whole, reference(a, b, 0.05))


def _spread_pool(rows, width_lo, width_hi, seed, scale=3.0):
    """[R, S_max, 4] pool of variable-width sets (PAD-filled): each row a
    local blob around a random point of a `scale`-sized box — like arm
    poses, so bounds are tight and pairs mix hits with misses."""
    gen = torch.Generator().manual_seed(seed)
    sets = []
    for _ in range(rows):
        s = int(torch.randint(width_lo, width_hi + 1, (1,), generator=gen))
        one = torch.rand(s, 4, generator=gen)
        one[:, :3] = torch.rand(1, 3, generator=gen) * scale + (one[:, :3] - 0.5) * 0.4
        one[:, 3] = one[:, 3] * 0.1 + 0.01
        sets.append(one)
    return pad_sphere_sets(sets)


@pytest.mark.parametrize("device", DEVICES)
def test_overlap_pairs_matches_reference(device):
    """The pair-list kernel (the SIT narrow phase) against the literal
    predicate, pair by pair, PAD refiners included."""
    a = _spread_pool(60, 3, 48, seed=21).to(device)
    b = _spread_pool(40, 5, 33, seed=22).to(device)
    gen = torch.Generator().manual_seed(23)
    ai = torch.randint(0, 60, (700,), generator=gen).to(device)
    bi = torch.randint(0, 40, (700,), generator=gen).to(device)
    got = overlap_pairs(a, b, ai, bi, 0.05).cpu()
    assert got.dtype == torch.bool
    ref = [
        bool(reference(a[i].cpu().reshape(1, 1, -1, 4),
                       b[j].cpu().reshape(1, 1, -1, 4), 0.05))
        for i, j in zip(ai.tolist(), bi.tolist())
    ]
    assert got.tolist() == ref
    assert bool(got.any()) and not bool(got.all()), "vacuous mix: rescale the pools"


@pytest.mark.parametrize("device", DEVICES)
def test_overlap_pairs_matches_gathered_per_tick(device):
    """Indexed pools retain the old gathered row-paired predicate exactly."""
    a = _spread_pool(7, 1, 6, seed=31).to(device)
    b = _spread_pool(5, 1, 5, seed=32).to(device)
    a[0] = 0.0
    a[0, :, 3] = PAD_RADIUS
    a[0, 0] = torch.tensor([0.0, 0.0, 0.0, 0.0], device=device)
    b[0] = 0.0
    b[0, :, 3] = PAD_RADIUS
    b[0, 0] = torch.tensor([0.25, 0.0, 0.0, 0.1], device=device)
    b[1] = 0.0
    b[1, :, 3] = PAD_RADIUS
    b[1, 0] = torch.tensor([0.249, 0.0, 0.0, 0.1], device=device)
    ai = torch.tensor([0, 0, 6, 2, 6, 1, 2, 0], device=device)
    bi = torch.tensor([0, 1, 4, 3, 4, 2, 0, 1], device=device)
    margin = 0.15
    gathered = overlap_per_tick(
        a[ai].unsqueeze(0), b[bi].unsqueeze(0), margin
    ).reshape(-1)
    indexed = overlap_pairs(a, b, ai, bi, margin)
    assert gathered.dtype == indexed.dtype == torch.bool
    assert torch.equal(indexed, gathered)
    assert not bool(indexed[0])  # strict tangent
    assert bool(indexed[1])  # zero-radius spheres remain real geometry

def _ticked_pool(rows, ticks, width_lo, width_hi, seed):
    """[R, T, S_max, 4]: one _spread_pool per row, drifted independently per
    tick so tick alignment matters (PAD fillers stay inert under drift)."""
    base = _spread_pool(rows, width_lo, width_hi, seed, scale=2.0)
    gen = torch.Generator().manual_seed(seed + 100)
    drift = torch.rand(rows, ticks, 1, 3, generator=gen)
    out = base.unsqueeze(1).repeat(1, ticks, 1, 1)
    out[..., :3] += drift
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("ticks", [1, 3])
def test_overlap_aligned_pairs_matches_dense_overlap_any(ticks, device):
    """The tick-aligned pair-list kernel against the dense per-tick kernel:
    exactly overlap_any(a, b)[ai, bi] — unequal row counts, PAD refiners,
    duplicated pairs, and guaranteed true pairs included."""
    a = _ticked_pool(60, ticks, 3, 48, seed=41).to(device)
    b = _ticked_pool(41, ticks, 5, 33, seed=42).to(device)
    dense = overlap_any(a, b, 0.05)
    hits = dense.nonzero()
    assert hits.numel() and not bool(dense.all()), "vacuous mix: rescale the pools"
    gen = torch.Generator().manual_seed(43)
    ai = torch.randint(0, 60, (400,), generator=gen).to(device)
    bi = torch.randint(0, 41, (400,), generator=gen).to(device)
    ai = torch.cat([ai, ai[:8], hits[:4, 0]])  # duplicates + sure hits
    bi = torch.cat([bi, bi[:8], hits[:4, 1]])
    got = overlap_aligned_pairs(a, b, ai, bi, 0.05)
    assert got.dtype == torch.bool
    assert torch.equal(got, dense[ai, bi])
    assert bool(got.any()) and not bool(got.all())


@pytest.mark.parametrize("device", DEVICES)
def test_overlap_aligned_pairs_pair_ticks_not_the_flattened_union(device):
    """Tick t of a meets ONLY tick t of b: the crossed-tick coincidence
    (a's tick 0 sits on b's tick 1) must not count, though flattening both
    rows into one T=1 set finds it."""
    a = torch.tensor([[[[0.0, 0.0, 0.0, 0.1]], [[9.0, 0.0, 0.0, 0.1]]]], device=device)
    b = torch.tensor([[[[5.0, 0.0, 0.0, 0.1]], [[0.0, 0.0, 0.0, 0.1]]]], device=device)
    zi = torch.zeros(1, dtype=torch.int64, device=device)
    assert not bool(overlap_aligned_pairs(a, b, zi, zi, 0.0)[0])
    assert bool(overlap_aligned_pairs(
        a.reshape(1, 1, 2, 4), b.reshape(1, 1, 2, 4), zi, zi, 0.0)[0])


@pytest.mark.parametrize("device", DEVICES)
def test_gate_pairs_matches_reference_and_never_drops_a_hit(device):
    """The two-pass count/emit gate agrees with the dense CPU reference as a
    SET (CUDA emits in tile-scan order), and — fed geometry's row/cluster
    bounds — passes every pair the narrow kernel calls a hit."""
    rows_a = _spread_pool(300, 3, 48, seed=31)
    rows_b = _spread_pool(97, 5, 33, seed=32)
    ab, ac = row_bounds(rows_a), cluster_bounds(rows_a)
    bb, bc = row_bounds(rows_b), cluster_bounds(rows_b)
    ref = gate_pairs(ab, bb, ac, bc, 0.05)  # CPU: the dense reference path
    keys = gate_pairs(ab.to(device), bb.to(device), ac.to(device), bc.to(device), 0.05)
    assert torch.equal(keys.sort().values.cpu(), ref)
    assert 0 < ref.numel() < 300 * 97, "vacuous gate: rescale the pools"

    grid = torch.arange(300).repeat_interleave(97), torch.arange(97).repeat(300)
    narrow = overlap_pairs(rows_a, rows_b, grid[0], grid[1], 0.05)
    hit_keys = (grid[0] * 97 + grid[1])[narrow]
    assert torch.isin(hit_keys, ref).all(), "gate dropped a true narrow hit"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "margin, scale, offset",
    [(0.02, 1.0, 0.0), (0.0, 1.0, 0.0), (-0.005, 1.0, 0.0),
     (0.005, 1e-6, 0.0), (0.02, 1.0, 50.0)],
)
def test_gate_keeps_near_tangent_fp32_hits(device, margin, scale, offset):
    """Bounds and squared distances may round a strict narrow hit to equality.

    The last case is margin-dominated: nudging the tiny bound radii by many
    representable values is still insufficient, so the guard must scale with
    the complete overlap limit.
    """
    n = 64
    gen = torch.Generator().manual_seed(123)
    span_a = (torch.rand(n, generator=gen) * 0.9 + 0.1) * scale
    span_b = (torch.rand(n, generator=gen) * 0.9 + 0.1) * scale
    if scale < 1e-3:
        radius_a = (torch.rand(n, generator=gen) * 0.9 + 0.1) * scale
        radius_b = (torch.rand(n, generator=gen) * 0.9 + 0.1) * scale
    else:
        floor = max(0.006, -margin / 2 + 1e-4)
        radius_a = torch.rand(n, generator=gen) * 0.1 + floor
        radius_b = torch.rand(n, generator=gen) * 0.1 + floor
    limit = radius_a + radius_b + margin
    gap = torch.nextafter(limit, torch.full_like(limit, -torch.inf))
    origin = (torch.rand(n, generator=gen) * 2 - 1) * scale + offset

    rows_a = pad_rows(n, 16, "cpu")
    rows_b = pad_rows(n, 16, "cpu")
    rows_a[:, 0, 0], rows_a[:, 1, 0] = origin, origin + span_a
    rows_b[:, 0, 0] = rows_a[:, 1, 0] + gap
    rows_b[:, 1, 0] = rows_b[:, 0, 0] + span_b
    rows_a[:, :2, 3] = radius_a[:, None]
    rows_b[:, :2, 3] = radius_b[:, None]
    rows_a, rows_b = rows_a.to(device), rows_b.to(device)

    index = torch.arange(n, device=device)
    narrow = overlap_pairs(rows_a, rows_b, index, index, margin)
    keys = gate_pairs(
        row_bounds(rows_a), row_bounds(rows_b),
        cluster_bounds(rows_a), cluster_bounds(rows_b), margin,
    )
    assert bool(narrow.any()), "construction produced no strict fp32 hits"
    assert torch.isin((index * n + index)[narrow], keys).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_no_materialized_distance_matrix_on_cuda():
    # Logical pair domain: 40_000 x 20 x 48 x 48 = 1.8G pairs. Materializing
    # even ONE fp32 intermediate would need ~7.4 GB; the fused kernel's only
    # allocation is the [A, B, T] byte output (~0.8 MB).
    device = torch.device("cuda")
    a = random_sets(40_000, 1, 48, seed=1).to(device)
    b = random_sets(20, 1, 48, seed=2).to(device)
    overlap_any(a, b, 0.05)  # warm/JIT outside the measurement
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = overlap_any(a, b, 0.05)
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - base
    assert out.shape == (40_000, 20)
    assert peak_extra < 50 * 1024 * 1024, f"materialized {peak_extra/1e6:.0f} MB"
