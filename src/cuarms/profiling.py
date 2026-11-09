# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Timing instrumentation: NVTX ranges for GPU profilers and wall time accumulated per phase."""
from __future__ import annotations

import os
import time
from copy import deepcopy
from collections import defaultdict

import torch

_wall_by_phase: dict[str, float] = defaultdict(float)
_count_by_phase: dict[str, int] = defaultdict(int)
_wall_by_parent_phase: dict[tuple[str | None, str], float] = defaultdict(float)
_count_by_parent_phase: dict[tuple[str | None, str], int] = defaultdict(int)
_parent_phase_order: list[tuple[str | None, str]] = []
_phase_stack: list[phase] = []
# Resolve lazily so normal hot-path phase entries avoid NVTX overhead.
_nvtx_enabled: bool | None = None
_detailed_reports = False
_details: list[dict] = []

_BUILD_PHASES = (
    "build/world",
    "build/roadmap",
    "build/fk-pools",
    "build/validity",
)
_SOLVE_PHASES = ("preflight", "search-init", "search", "retime")


def cap_cpu_threads(limit: int = 8) -> None:
    """Cap Torch's intra-op CPU pool at planner entry points."""
    import os

    torch.set_num_threads(min(limit, os.cpu_count() or limit))


def set_phase_detail(enabled: bool) -> None:
    """Set process-wide CLI phase-report detail."""
    global _detailed_reports
    _detailed_reports = enabled


def phase_detail_enabled() -> bool:
    """Return whether optional high-frequency phase timing is requested."""
    return _detailed_reports


def record_detail(name: str, **values) -> None:
    """Attach low-frequency diagnostic records to an opt-in phase snapshot."""
    if _detailed_reports:
        _details.append({"name": name, **deepcopy(values)})


class phase:
    """Reusable, non-reentrant context manager for one named phase: global
    aggregate + NVTX always; per-iteration EventLog meta[key] when given."""

    __slots__ = ("name", "label", "meta", "key", "started", "parent")

    def __init__(self, name: str, meta: dict | None = None,
                 key: str | None = None) -> None:
        self.name = name
        self.label = f"cuarms/{name}"
        self.meta = meta
        self.key = key

    def __enter__(self) -> None:
        global _nvtx_enabled
        if _nvtx_enabled is None:
            _nvtx_enabled = torch.cuda.is_available() and (
                "NSYS_PROFILING_SESSION_ID" in os.environ
                or os.environ.get("M3LACAM_NVTX") == "1"
            )
        if _nvtx_enabled:
            torch.cuda.nvtx.range_push(self.label)
        self.parent = _phase_stack[-1].name if _phase_stack else None
        _phase_stack.append(self)
        self.started = time.monotonic()

    def __exit__(self, exc_type, exc, tb) -> None:
        elapsed = time.monotonic() - self.started
        assert _phase_stack.pop() is self, "phase contexts exited out of order"
        _wall_by_phase[self.name] += elapsed
        _count_by_phase[self.name] += 1
        edge = (self.parent, self.name)
        if edge not in _wall_by_parent_phase:
            _parent_phase_order.append(edge)
        _wall_by_parent_phase[edge] += elapsed
        _count_by_parent_phase[edge] += 1
        if self.meta is not None:
            self.meta[self.key] = round(self.meta.get(self.key, 0.0) + elapsed, 4)
        if _nvtx_enabled:
            torch.cuda.nvtx.range_pop()


def add_wall(name: str, wall: float, count: int) -> None:
    """Add locally accumulated timings to the phase report."""
    _wall_by_phase[name] += wall
    _count_by_phase[name] += count
    parent = _phase_stack[-1].name if _phase_stack else None
    edge = (parent, name)
    if edge not in _wall_by_parent_phase:
        _parent_phase_order.append(edge)
    _wall_by_parent_phase[edge] += wall
    _count_by_parent_phase[edge] += count


def _seconds(names: tuple[str, ...]) -> float:
    return sum(_wall_by_phase.get(name, 0.0) for name in names)


def phase_snapshot() -> dict:
    """Copy inclusive host timings for result artifacts without resetting the report."""
    return {
        "clock": "host-wall-inclusive",
        "phases": {
            name: {"seconds": seconds, "calls": _count_by_phase[name]}
            for name, seconds in _wall_by_phase.items()
        },
        "edges": [
            {"parent": parent, "name": name, "seconds": seconds,
             "calls": _count_by_parent_phase[parent, name]}
            for (parent, name), seconds in _wall_by_parent_phase.items()
        ],
        "details": deepcopy(_details),
    }


def _compact_report() -> str:
    schedule = _wall_by_phase.get("schedule", 0.0)
    roadmap_setup = _wall_by_phase.get("build/roadmap-base", 0.0)
    build = _seconds(_BUILD_PHASES)
    solve = _seconds(_SOLVE_PHASES)
    refine = _wall_by_phase.get("refine", 0.0)
    mode_validity = _wall_by_phase.get("build/validity")

    parts = []
    if schedule:
        parts.append(f"schedule={schedule:.3f}s")
    if roadmap_setup:
        parts.append(f"roadmap-base={roadmap_setup:.3f}s")
    if refine:
        text = f"refine={refine:.3f}s"
        if mode_validity is not None:
            text += f" (mode-validity={mode_validity:.3f}s)"
        parts.append(text)
    else:
        if build:
            validity = (
                f"{mode_validity:.3f}s" if mode_validity is not None else "n/a"
            )
            parts.append(f"build={build:.3f}s (mode-validity={validity})")
        if solve:
            parts.append(f"solve={solve:.3f}s")

    stage_parts = [
        f"{label}={_wall_by_phase[name]:.3f}s"
        for name, label in (
            ("preflight", "preflight"),
            ("search-init", "init"),
            ("search", "search"),
            ("retime", "retime"),
        )
        if _wall_by_phase.get(name, 0.0)
    ]
    if stage_parts and not refine:
        parts.append("[" + " ".join(stage_parts) + "]")
    if parts:
        return " ".join(parts)

    root_seconds = sum(
        seconds
        for (parent, _), seconds in _wall_by_parent_phase.items()
        if parent is None
    )
    return f"tracked={root_seconds:.3f}s" if root_seconds else "no phases recorded"


def _detailed_report() -> str:
    children: dict[str | None, list[str]] = defaultdict(list)
    for parent, name in _parent_phase_order:
        if name not in children[parent]:
            children[parent].append(name)

    lines = ["phase detail (inclusive host wall)"]

    def append(parent: str | None, depth: int, ancestors: frozenset[str]) -> None:
        for name in children[parent]:
            edge = (parent, name)
            calls = _count_by_parent_phase[edge]
            count = f" x{calls}" if calls > 1 else ""
            lines.append(
                f"{'  ' * (depth + 1)}{name}="
                f"{_wall_by_parent_phase[edge]:.3f}s{count}"
            )
            if depth == 0 and name not in ancestors:
                append(name, depth + 1, ancestors | {name})

    append(None, 0, frozenset())
    return "\n".join(lines)


def phase_report(reset: bool = True, detailed: bool | None = None) -> str:
    """Format accumulated host-wall phases, then optionally clear them."""
    report = _compact_report()
    detailed = _detailed_reports if detailed is None else detailed
    if detailed and _wall_by_phase:
        report += "\n" + _detailed_report()
    if reset:
        _wall_by_phase.clear()
        _count_by_phase.clear()
        _wall_by_parent_phase.clear()
        _count_by_parent_phase.clear()
        _parent_phase_order.clear()
        _details.clear()
    return report
