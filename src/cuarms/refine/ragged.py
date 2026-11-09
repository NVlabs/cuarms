# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Index arithmetic over ragged rows: variable-length runs of rows stored back to back in one
tensor, run i holding `sizes[i]` rows (e.g. every chord's samples, one chord after another).
`starts` and `owners` map between a run and its rows without a Python loop."""
from __future__ import annotations

import torch


def starts(sizes: torch.Tensor) -> torch.Tensor:
    """Each run's first row."""
    return sizes.cumsum(0) - sizes


def owners(sizes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Each row's run and its position in that run."""
    owner = torch.repeat_interleave(torch.arange(sizes.numel(), device=sizes.device), sizes)
    return owner, torch.arange(owner.numel(), device=sizes.device) - starts(sizes)[owner]
