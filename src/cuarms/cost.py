# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""How plans are priced: motion time under velocity limits, distance, and their weighted sum.

A `CostModel` prices one robot: a joint move takes as long as the configured retime law says
(its slowest joint at the velocity limit, or a joint-norm law at joint_speed), and distance
follows the configured metric. Search, retiming, refinement, and
reports all price through it, so they agree on cost.
"""
from __future__ import annotations

from typing import Callable, Optional

import torch

from cuarms.config import CostConfig, joint_metrics, norm_retime_laws


DistanceFunction = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def joint_norm(dq: torch.Tensor, order: float) -> torch.Tensor:
    """torch.linalg.vector_norm(dq, ord=order, dim=-1). Torch's CPU L1 kernel is a scalar loop
    (~60x slower than elementwise adds); adding |dq| joint by joint is its result bit for bit."""
    if order != 1 or dq.device.type != "cpu" or dq.dtype not in (torch.float32, torch.float64):
        return torch.linalg.vector_norm(dq, ord=order, dim=-1)
    magnitude = dq.abs()
    total = magnitude[..., 0].clone()
    for joint in range(1, dq.shape[-1]):
        total += magnitude[..., joint]
    return total


class CostModel:
    """Cost of joint-space motion for one robot."""

    def __init__(
        self,
        config: CostConfig,
        velocity_limits: torch.Tensor,
        distance_fn: Optional[DistanceFunction] = None,
    ) -> None:
        self.config = config
        self.velocity_limits = velocity_limits.to(dtype=torch.float32).cpu()
        self.distance_fn = distance_fn
        self.w_mk, self.w_soc, self.w_sod = config.weights
        if self.w_sod and config.distance_metric not in joint_metrics and distance_fn is None:
            raise ValueError(
                f"distance metric {config.distance_metric!r} requires an"
                " application distance_fn callback"
            )

    def segment_time(self, q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
        """Return unweighted time for straight segments."""
        dq = (q_to - q_from).abs()
        if self.config.retime_law == "max_joint_time":
            return (dq / self.velocity_limits.to(dq.device)).amax(dim=-1)
        if self.config.retime_law in norm_retime_laws:
            order = norm_retime_laws[self.config.retime_law]
            return joint_norm(dq, order) / self.config.joint_speed
        raise ValueError(f"Unknown retime law: {self.config.retime_law}")

    def combine(self, times, distances=None):
        """THE weighted-currency combiner — add weight channels HERE, never
        at call sites. Callers pick the dtype (float64 keeps batched DPs
        bit-equal to sequential python-float walks)."""
        cost = (self.w_mk + self.w_soc) * times
        if self.w_sod and distances is not None:
            cost = cost + self.w_sod * distances
        return cost

    def edge_costs(self, nodes: torch.Tensor, edges_from: torch.Tensor, edges_to: torch.Tensor) -> torch.Tensor:
        """Return per-roadmap-edge search costs."""
        q_from, q_to = nodes[edges_from.cpu()], nodes[edges_to.cpu()]
        return self.combine(
            self.segment_time(q_from, q_to),
            self.segment_distance(q_from, q_to) if self.w_sod else None,
        )

    def segment_distance(self, q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
        """Return selected additive distance for straight segments."""
        shape = q_from.shape[:-1]
        if self.config.distance_metric in joint_metrics:
            order = joint_metrics[self.config.distance_metric]
            return joint_norm(q_to - q_from, order)
        if self.distance_fn is None:
            raise ValueError(
                f"distance metric {self.config.distance_metric!r} requires an application callback"
            )
        flat_from = q_from.reshape(-1, q_from.shape[-1])
        flat_to = q_to.reshape(-1, q_to.shape[-1])
        return self.distance_fn(flat_from, flat_to).cpu().reshape(shape)

    def roadmap_edge_distances(
        self,
        nodes: torch.Tensor,
        edge_from: torch.Tensor,
        edge_to: torch.Tensor,
        sphere_source=None,
    ) -> torch.Tensor:
        """Return additive distance for every roadmap edge."""
        accelerated = getattr(self.distance_fn, "roadmap_edge_distances", None)
        if accelerated is not None and sphere_source is not None:
            distances = accelerated(
                nodes, sphere_source, edge_from, edge_to
            )
            if distances is not None:
                assert distances.shape == edge_from.shape
                return distances.cpu()
        return self.segment_distance(
            nodes[edge_from.cpu()], nodes[edge_to.cpu()]
        )

    def path_time(self, configs: torch.Tensor) -> float:
        """Return total unweighted segment time of a tick path."""
        if configs.shape[0] < 2:
            return 0.0
        return float(self.segment_time(configs[:-1], configs[1:]).sum())

    def path_distance(self, configs: torch.Tensor) -> float:
        """Return selected additive distance of a sampled path."""
        return self.path_distances([configs])[0]

    def path_distances(self, paths: list[torch.Tensor]) -> list[float]:
        """Return additive distances for independent paths in one batch."""
        lengths = [max(0, path.shape[0] - 1) for path in paths]
        if not any(lengths):
            return [0.0] * len(paths)
        q_from = torch.cat(
            [path[:-1] for path, length in zip(paths, lengths) if length]
        )
        q_to = torch.cat(
            [path[1:] for path, length in zip(paths, lengths) if length]
        )
        segments = self.segment_distance(q_from, q_to)
        distances = []
        offset = 0
        for length in lengths:
            distances.append(float(segments[offset : offset + length].sum()))
            offset += length
        return distances

    def trace_time(self, q_trace: torch.Tensor, min_duration: float = 0.0) -> float:
        """Return the unweighted time lower bound of one manipulation trace."""
        return max(self.path_time(q_trace), min_duration)

    def trace_cost(self, q_trace: torch.Tensor, min_duration: float = 0.0) -> float:
        """Return one manipulation trace cost in search currency."""
        return self.combine(
            self.trace_time(q_trace, min_duration),
            self.path_distance(q_trace) if self.w_sod else None,
        )

    def trace_cost_rows(
        self, prims: list, lengths: list[int],
        t2: Optional[torch.Tensor], d2: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Return batched trace costs from padded segment rows."""
        out = torch.empty(len(prims), dtype=torch.float64)
        for b, prim in enumerate(prims):
            n = lengths[b] - 1
            motion = float(t2[b, :n].sum()) if n > 0 else 0.0
            trace_time = max(motion, prim.min_duration)
            distance = (
                (float(d2[b, :n].sum()) if n > 0 else 0.0) if self.w_sod else None
            )
            out[b] = self.combine(trace_time, distance)
        return out


def synchronized_tick_times(
    per_agent_configs: list[torch.Tensor], cost_models: list[CostModel]
) -> torch.Tensor:
    """Return each lockstep tick's makespan contribution."""
    if not per_agent_configs:
        return torch.zeros(0)
    lengths = {c.shape[0] for c in per_agent_configs}
    assert len(lengths) == 1, f"lockstep paths required, got lengths {lengths}"
    (length,) = lengths
    if length < 2:
        return torch.zeros(0)
    times = torch.stack(
        [
            model.segment_time(configs[:-1].cpu(), configs[1:].cpu())
            for configs, model in zip(per_agent_configs, cost_models)
        ]
    )  # [N, T-1]
    return times.amax(dim=0)
