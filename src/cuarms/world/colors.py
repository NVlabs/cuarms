# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Object colors: named or RGB(A) colors as the float RGBA lists cuRobo obstacles carry.

Kept free of torch and cuRobo so lightweight applications can share the named colors.
"""
from __future__ import annotations

from typing import List, Optional, Union

import numpy as np

Color = Union[np.ndarray, str]


def to_rgba(red: float = 0.0, green: float = 0.0, blue: float = 0.0, alpha: float = 1.0) -> np.ndarray:
    return np.array([red, green, blue, alpha])


COLORS = {
    "black": to_rgba(red=0.0, green=0.0, blue=0.0),
    "grey": to_rgba(*0.5 * np.ones(3)),
    "gray": to_rgba(*0.5 * np.ones(3)),
    "white": to_rgba(red=1.0, green=1.0, blue=1.0),
    "red": to_rgba(red=1.0),
    "green": to_rgba(green=1.0),
    "blue": to_rgba(blue=1.0),
    "brown": to_rgba(red=0.6, green=0.3, blue=0.1),
}


def get_color(color: Optional[Color]) -> Optional[np.ndarray]:
    if not isinstance(color, str):
        return color
    assert color in COLORS, color
    return COLORS[color]


def color_to_float(color: Optional[Color]) -> Optional[List[float]]:
    """Return RGBA as float list in [0, 1].  get_color already returns floats."""
    if color is None:
        return None
    rgba = np.array(get_color(color), dtype=np.float32)
    if rgba.shape == (3,):
        rgba = np.append(rgba, 1.0)
    return rgba.tolist()


def to_float_color(uint8_color: np.ndarray) -> np.ndarray:
    """Convert an uint8 RGBA array to a float list in [0, 1]."""
    return (np.array(uint8_color).astype(np.float32) / (2**8 - 1)).tolist()
