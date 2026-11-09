# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Planner configuration, with every default in one place.

`Config` groups the settings for roadmaps, search, collision tables, cost, refinement, and
the application adapter. Code receives a Config explicitly and never reads global settings.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class RoadmapConfig:
    """Per-arm uniform-tick roadmap construction."""

    num_nodes: int = 256
    knn: int = 16
    # Discard KNN edges longer than this joint-space distance.
    max_edge_distance: float = 4.0
    tick_step: float = 0.05

    # RRT-Connect repair for forced nodes outside the start component.
    repair_step: float = 0.4
    repair_max_iterations: int = 256
    repair_batch: int = 64
    repair_attempt_neighbors: int = 8

    @property
    def ticks_per_edge(self) -> int:
        return max(2, math.ceil(self.max_edge_distance / self.tick_step))


@dataclass(frozen=True)
class TableConfig:
    """Per-round pairwise collision table."""

    # The collision certificate is DISCRETE (per-tick samples): margin must
    # cover per-tick Cartesian displacement or fast/coarse motion can tunnel
    # past it.
    margin: float = 0.005
    # Voxel reduction for swept volumes.
    swept_voxel: float = 0.06
    swept_max_spheres: int = 512
    # Ops whose held objects' spheres agree within this in the tool frame (m) share one set of
    # held-sphere pools: their grasps differ only by the float noise of the kinematics.
    held_geometry_tolerance: float = 1e-6


@dataclass(frozen=True)
class BeamConfig:
    """Candidate-enumeration beam."""

    width: int = 32
    greedy_fraction: float = 0.5


rank_policy_names = ("advancing_first", "f", "end_h")


@dataclass(frozen=True)
class RankConfig:
    """Candidate ranking."""

    policy: str = "advancing_first"
    # Scores in one quantum share a ranking bucket.
    f_tie_quantum: float = 1e-4


@dataclass(frozen=True)
class SelectConfig:
    """Slice of the ranked candidate pool handed to PIBT."""

    k_top: int = 10
    # First-pass cap per end node; skipped variants backfill an under-full
    # k_top. None disables endpoint diversification.
    k_per_end: Optional[int] = None


@dataclass(frozen=True)
class SearchConfig:
    """PIBT + LaCAM."""

    horizon: int = 3
    beam: BeamConfig = field(default_factory=BeamConfig)
    rank: RankConfig = field(default_factory=RankConfig)
    select: SelectConfig = field(default_factory=SelectConfig)
    # Manip-slot duration; None derives it from tick_step and velocity limits.
    tick_seconds: Optional[float] = None
    time_limit: float = 30.0
    max_hl_nodes: int = 10_000
    seed: int = 0
    # Continue after the first goal with branch-and-bound search.
    optimize: bool = False
    # OPEN discipline for optimize mode: stack or f-priority heap.
    open_policy: str = "stack"
    # Branch-and-bound driver: depth-first or iterative deepening.
    optimize_strategy: str = "dfs"
    # DFS-only suboptimality bound. Keep 1.0: w > 1 shortens the search's proof
    # but makes the accepted plans worse, monotonically in w (measured).
    optimize_weight: float = 1.0
    # Sum-of-costs term used when the SoC weight is nonzero.
    soc_term: str = "loss"
    # Assemble round tables from problem-wide precomputed collision data
    # (bit-identical to the built path). Sized for rebuild subproblems —
    # the ExE slot table gets large on full roadmaps.
    prebuilt_table: bool = False


# Norm retime laws: a segment lasts its joint displacement's L-p norm over joint_speed.
norm_retime_laws = {"l1_time": 1, "l2_time": 2}
retime_law_names = ("max_joint_time", *norm_retime_laws)
# Joint-space distances: the displacement's L-p norm (the others need FK).
joint_metrics = {"joint": 2, "joint-l1": 1}
distance_metric_names = (*joint_metrics, "ee", "ee-position", "ee-rotation", "sphere", "ee-sphere")


@dataclass(frozen=True)
class CostConfig:
    """Cost settings shared by search, retiming, and reporting.

    retime_law turns a segment's joint displacement into seconds (it sets
    the retiming clock, hence makespan and sum-of-costs); distance_metric
    prices the sum-of-distances term only; weights are THE objective.
    """

    retime_law: str = "max_joint_time"
    joint_speed: float = 1.0  # rad/s of the norm retime laws (l1_time, l2_time)
    distance_metric: str | tuple[str, ...] = "joint"
    # Relative weights inside a multi-metric distance; empty means all ones.
    distance_weights: tuple[float, ...] = ()
    # Weights for makespan, sum-of-costs, and the aggregate distance. The default
    # prices completion time alongside makespan with a light distance
    # regularizer; on the paper's benchmarks the balanced weights cost almost no makespan.
    weights: tuple[float, float, float] = (1.0, 1.0, 0.1)

    def __post_init__(self) -> None:
        if self.retime_law not in retime_law_names:
            raise ValueError(
                f"unknown retime law {self.retime_law!r};"
                f" choose one of {retime_law_names}"
            )
        metrics = (self.distance_metric,) if isinstance(
            self.distance_metric, str) else self.distance_metric
        if not metrics:
            raise ValueError("at least one distance metric is required")
        if self.distance_weights and len(self.distance_weights) != len(metrics):
            raise ValueError("distance weights must align with distance metrics")
        if any(not math.isfinite(weight) or weight < 0.0
               for weight in self.distance_weights):
            raise ValueError("distance weights must be finite and nonnegative")
        object.__setattr__(self, "weights", normalized_cost_weights(self.weights))


def normalized_cost_weights(weights: tuple) -> tuple[float, float, float]:
    """Validate weights, padding the legacy 2-term (mk, soc) form with sod=0."""
    values = tuple(float(w) for w in weights)
    if len(values) == 2:
        values += (0.0,)
    if len(values) != 3:
        raise ValueError(
            "cost weights must be (makespan, sum-of-costs) or "
            "(makespan, sum-of-costs, sum-of-distances)"
        )
    if any(not math.isfinite(w) or w < 0.0 for w in values):
        raise ValueError("cost weights must be finite and nonnegative")
    if values[0] + values[1] <= 0.0:
        raise ValueError(
            "makespan or sum-of-costs must stay positive: search completion "
            "currently relies on a positive time-to-go"
        )
    return values


@dataclass(frozen=True)
class PreflightConfig:
    """Batched feasibility checks before search."""

    allowed_object_penetration: float = 0.001
    q_trace_atol: float = 1e-4

    def __post_init__(self) -> None:
        if self.allowed_object_penetration < 0.0:
            raise ValueError("allowed_object_penetration must be nonnegative")

    @property
    def member_margin(self) -> float:
        return -self.allowed_object_penetration


@dataclass(frozen=True)
class AdapterConfig:
    """Application-adapter batching knobs."""

    # Configs per batched kinematics or validity call.
    fk_chunk: int = 65536
    sample_factor: int = 4
    # Scored IK goal configs kept per task goal (the multi-source goal set
    # the search arbitrates); 0 = every valid config the app provides.
    ik_set_size: int = 0

    def __post_init__(self) -> None:
        if self.fk_chunk < 1:
            raise ValueError(f"fk_chunk must be positive, got {self.fk_chunk}")
        if self.ik_set_size < 0:
            raise ValueError(
                f"ik_set_size must be nonnegative, got {self.ik_set_size}"
            )


@dataclass(frozen=True)
class RefineConfig:
    """Anytime plan-refinement settings."""

    # A fixed iteration budget makes tests deterministic.
    budget_seconds: float = 0.0
    budget_iterations: Optional[int] = None

    # edit, rebuild, sipp, batched, or a '+'-joined refiner mixture.
    algorithm: str = "edit"

    # Rebuild-subproblem search settings.
    rebuild_horizon: int = 1
    rebuild_k_top: int = 32
    rebuild_max_edge_distance: float = 0.5
    # Zero uses distance subdivision; positive values cap each slot duration.
    rebuild_slot_seconds: float = 0.0
    # Empty inherits the problem's beam ranking policy.
    rebuild_rank: str = ""
    # On by default: re-solving the subproblem optimally gave the best rebuilds;
    # the satisficing re-solve remains for comparison (--no-rebuild-optimize).
    rebuild_optimize: bool = True
    rebuild_optimize_weight: float = 1.0
    # Granularity annealing floor: after a pass whose re-solve FINISHED its
    # search (not time-cut) without an accept, halve the subproblem
    # granularity (slot seconds in time mode, edge distance in distance
    # mode) down to this floor — coarse passes are cheap, fine ones only
    # buy where coarse converged. 0 disables.
    rebuild_anneal: float = 0.0

    # SIPP refiner settings.
    sipp_pick: str = "blame"
    # None leaves an individual SIPP search uncapped.
    sipp_max_expansions: Optional[int] = None

    # Batched refiner settings: the plans refined together (every reported result used 8), and
    # the chords proposed per plan each round, per robot and as composites of all robots.
    batched_population: int = 8
    batched_chords: int = 64
    batched_composites: int = 16

    # Generic proposal settings.
    seed: int = 0
    moves: tuple[str, ...] = ("shortcut",)
    # Wall cap on ONE refinement solve (rebuild subproblem), as a share of
    # budget_seconds.
    solve_share: float = 0.25
    num_samples: int = 64
    min_saving: float = 1e-3
    # Bound suffix-wide certification rows per robot and iteration.
    prioritized_per_robot: int = 8
    # Bound sampled edits and candidate sets per certification launch.
    proposals_per_batch: int = 256
    # Optional event log and continuity checks.
    log_dir: str = ""
    continuity_slack: float = 1.5


@dataclass(frozen=True)
class Config:
    roadmap: RoadmapConfig = field(default_factory=RoadmapConfig)
    table: TableConfig = field(default_factory=TableConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    cost: CostConfig = field(default_factory=CostConfig)
    preflight: PreflightConfig = field(default_factory=PreflightConfig)
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    refine: RefineConfig = field(default_factory=RefineConfig)
    tpg: bool = False


def with_cost_spec(
    config: Config,
    weights: Optional[tuple] = None,
    distance_metric: Optional[str | tuple[str, ...]] = None,
) -> Config:
    """Return config with optional cost-spec overrides."""
    overrides: dict = {}
    if weights is not None:
        overrides["weights"] = tuple(weights)
    if distance_metric is not None:
        overrides["distance_metric"] = distance_metric
    if not overrides:
        return config
    return dataclasses.replace(
        config, cost=dataclasses.replace(config.cost, **overrides)
    )


def with_refine_budget(
    config: Config,
    seconds: float,
    log_dir: str = "output/refine",
    moves: Optional[tuple] = None,
    **overrides,
) -> Config:
    """Return config with refinement enabled and optional overrides."""
    overrides.update(budget_seconds=seconds, log_dir=log_dir)
    if moves is not None:
        overrides["moves"] = tuple(moves)
    return dataclasses.replace(
        config, refine=dataclasses.replace(config.refine, **overrides)
    )


def with_refine_knobs(
    config: Config,
    seconds: float,
    moves: tuple = (),
    overrides: Optional[dict] = None,
) -> Config:
    """Engage refinement iff a budget exists — seconds > 0 or a
    budget_iterations override (a deterministic budget). Refine knobs
    with no budget raise instead of silently dropping."""
    overrides = dict(overrides or {})
    if seconds > 0 or overrides.get("budget_iterations") is not None:
        return with_refine_budget(config, seconds, moves=tuple(moves) or None,
                                  **overrides)
    dropped = sorted(set(overrides) - {"log_dir"}) + list(moves)
    if dropped:
        raise ValueError(f"refine knobs {dropped} need a budget: pass"
                         " refine seconds > 0 or a budget_iterations override")
    return config


def with_seed(config: Config, seed: int) -> Config:
    """Seed the search and refinement RNGs together."""
    return dataclasses.replace(
        config,
        search=dataclasses.replace(config.search, seed=seed),
        refine=dataclasses.replace(config.refine, seed=seed),
    )


refine_algorithm_names = (
    "edit", "rebuild", "sipp", "edit+sipp", "edit+rebuild", "batched",
)
