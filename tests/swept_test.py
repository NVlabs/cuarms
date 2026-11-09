# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""reduce_swept: the packed-key fast path must be BIT-IDENTICAL to the
row-unique formulation it replaced.

`reference` is a verbatim copy of the pre-optimization implementation
(torch.unique(dim=0) over [M, 3] integer voxel rows). The packed int64 key
is monotone in lexicographic (x, y, z) order, so unique set, unique order,
inverse mapping, and hence every downstream float reduction (which runs in
input order on CPU) are unchanged — the outputs must match bit for bit,
not approximately.
"""
import pytest
import torch

from cuarms.spheres import reduce_swept, reduce_swept_blocks


def reference(spheres: torch.Tensor, voxel: float, max_spheres: int) -> torch.Tensor:
    device = spheres.device
    spheres = spheres[spheres[:, 3] > 0].cpu()
    assert spheres.shape[0] > 0, "empty swept volume"
    scale = 1.0
    while True:
        cell = voxel * scale
        keys = torch.floor(spheres[:, :3] / cell).to(torch.long)
        unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
        if unique.shape[0] <= max_spheres:
            break
        scale *= 1.5
    count = unique.shape[0]
    sums = torch.zeros((count, 3), dtype=spheres.dtype)
    sums.index_add_(0, inverse, spheres[:, :3])
    members = torch.zeros(count, dtype=spheres.dtype)
    members.index_add_(0, inverse, torch.ones_like(spheres[:, 0]))
    centers = sums / members.unsqueeze(1)
    reach = (spheres[:, :3] - centers[inverse]).norm(dim=1) + spheres[:, 3]
    radii = torch.zeros(count, dtype=spheres.dtype)
    radii.scatter_reduce_(0, inverse, reach, reduce="amax")
    return torch.cat([centers, radii.unsqueeze(1)], dim=1).to(device)


def clouds(seed, n=4000, spread=1.0):
    gen = torch.Generator().manual_seed(seed)
    s = torch.rand(n, 4, generator=gen)
    s[:, :3] = (s[:, :3] - 0.5) * 2 * spread  # centres straddle zero (negative voxels)
    s[:, 3] = s[:, 3] * 0.05 + 0.005
    return s


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("spread", [0.4, 3.0])  # forces multi-scale fallback too
@pytest.mark.parametrize("max_spheres", [512, 64, 8])
def test_bit_identical_to_row_unique_reference(seed, spread, max_spheres):
    s = clouds(seed, spread=spread)
    assert torch.equal(reduce_swept(s, 0.06, max_spheres), reference(s, 0.06, max_spheres))


def test_bit_identical_with_padding_and_cuda_input():
    s = clouds(3)
    s[::7, 3] = -1.0e6  # PAD_RADIUS-style entries must be dropped identically
    want = reference(s, 0.06, 128)
    assert torch.equal(reduce_swept(s, 0.06, 128), want)
    if torch.cuda.is_available():
        got = reduce_swept(s.cuda(), 0.06, 128)
        assert got.is_cuda and torch.equal(got.cpu(), want)


@pytest.mark.parametrize("bad", [1.0e6, -1.0e6, float("nan"), float("inf")])
def test_out_of_range_centres_rejected_not_wrapped(bad):
    # The packed key holds ~2^20 cells per axis; centres beyond that would
    # alias voxels silently, so the guard must refuse. Non-finite centres
    # are the sharp case: floor().to(long) yields INT64_MIN, whose abs() is
    # still negative — an abs()-based guard would let them through.
    s = clouds(4, n=8)
    s[0, 0] = bad
    with pytest.raises(AssertionError):
        reduce_swept(s, 0.06, 512)


def test_blocks_keep_static_spheres_exact_and_cover_every_sphere():
    """A block whose first sphere never moves (an arm's fixed base) and whose
    second sweeps: the base comes back exact, and every input sphere stays
    inside the output union."""
    ticks = torch.linspace(0.0, 0.5, 20)
    base = torch.tensor([0.0, 0.0, 0.0, 0.05]).expand(20, 4)
    link = torch.stack([0.1 + ticks, torch.zeros(20), torch.zeros(20), torch.full((20,), 0.03)], dim=1)
    block = torch.stack([base, link], dim=1)  # [20, 2, 4]
    out = reduce_swept_blocks([block], voxel=0.06, max_spheres=512)

    assert (out == base[0]).all(dim=1).any()
    spheres = block.reshape(-1, 4)
    reach = torch.cdist(spheres[:, :3], out[:, :3]) + spheres[:, 3:4]
    assert bool((reach <= out[:, 3] + 1e-6).any(dim=1).all())
    assert out.shape[0] < spheres.shape[0]
