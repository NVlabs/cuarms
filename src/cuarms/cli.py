# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Command-line flags for the planner settings, shared by every application.

`add_planner_cli(parser, defaults)` adds flags for search, roadmaps, collision tables, cost,
and refinement; `config_from_args(config, args)` applies only the flags given on the command
line. With `defaults`, --help shows the application's own values.
"""
from __future__ import annotations

import argparse
import dataclasses

from cuarms.config import (
    Config,
    distance_metric_names,
    rank_policy_names,
    refine_algorithm_names,
    with_refine_budget,
)

# Flag dest -> nested Config field, the single map driving override
# collection and application. --refine* flags are handled separately: they
# only take effect once --refine enables refinement.
_FIELD_FLAGS = (
    ("search.time_limit", "max_time"),
    ("search.horizon", "horizon"),
    ("search.max_hl_nodes", "max_hl_nodes"),
    ("search.optimize", "optimize"),
    ("search.beam.width", "beam_width"),
    ("search.beam.greedy_fraction", "greedy_fraction"),
    ("search.rank.policy", "rank"),
    ("search.select.k_top", "k_top"),
    ("search.select.k_per_end", "k_per_end"),
    ("adapter.fk_chunk", "fk_chunk"),
    ("adapter.ik_set_size", "ik_set_size"),
    ("roadmap.num_nodes", "roadmap_nodes"),
    ("roadmap.knn", "roadmap_knn"),
    ("roadmap.max_edge_distance", "max_edge_distance"),
    ("table.margin", "table_margin"),
    ("table.swept_voxel", "swept_voxel"),
    ("tpg", "tpg"),
)


def _fmt_default(value) -> str:
    if value is None:  # the Optional flags' no-limit sentinel (e.g. k_per_end)
        return "uncapped"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, float):
        return format(value, "g")
    if isinstance(value, (tuple, list)):
        return " ".join(_fmt_default(item) for item in value)
    if value == "":
        return "''"
    return str(value)


def _config_field(config, path: str):
    for name in path.split("."):
        config = getattr(config, name)
    return config


def _default_note(defaults: Config | None):
    """Help-suffix renderer: the application's effective value when
    ``defaults`` is passed, else the generic ``fallback`` text."""

    def note(path: str, fallback: str) -> str:
        if defaults is None:
            return f"; default = {fallback}"
        return f"; default = {_fmt_default(_config_field(defaults, path))}"

    return note


def add_search_cli(parser, defaults: Config | None = None) -> None:
    """Add search, beam, ranking, and selection flags."""
    group = parser.add_argument_group("cuarms search")
    d = _default_note(defaults)
    group.add_argument(
        "--max-time", type=float, default=None,
        help="total planning budget in seconds (an application may split it"
        " between its task skeleton and the joint solve)"
        + d("search.time_limit", "app config"),
    )
    group.add_argument(
        "--horizon", type=int, default=None,
        help="slots per search round, bounding composed-primitive length"
        + d("search.horizon", "app config"),
    )
    group.add_argument(
        "--max-hl-nodes", type=int, default=None,
        help="high-level search node budget"
        + d("search.max_hl_nodes", "config (10000)"),
    )
    group.add_argument(
        "--optimize", action=argparse.BooleanOptionalAction, default=None,
        help="continue past the first solution with anytime branch-and-bound"
        " (DFBnB) instead of returning the satisficing dive"
        + d("search.optimize", "app config (off)"),
    )
    group.add_argument(
        "--beam-width", type=int, default=None,
        help="candidate-enumeration beam width per agent"
        + d("search.beam.width", "config (32)"),
    )
    group.add_argument(
        "--greedy-fraction", type=float, default=None,
        help="beam fraction kept greedily by f, remainder uniform-sampled"
        + d("search.beam.greedy_fraction", "config (0.5)"),
    )
    group.add_argument(
        "--rank", choices=list(rank_policy_names), default=None,
        help="candidate ranking policy"
        + d("search.rank.policy", "config (advancing_first)"),
    )
    group.add_argument(
        "--k-top", type=int, default=None,
        help="ranked candidates handed to PIBT per agent"
        + d("search.select.k_top", "config (10)"),
    )
    group.add_argument(
        "--k-per-end", type=int, default=None,
        help="first-pass diversity cap for candidates sharing an end node;"
        " backfill still reaches k-top"
        " (0 = uncapped)"
        + d("search.select.k_per_end", "app config"),
    )
def add_roadmap_cli(parser, defaults: Config | None = None) -> None:
    """Add per-arm roadmap construction flags."""
    group = parser.add_argument_group("cuarms roadmap")
    d = _default_note(defaults)
    group.add_argument(
        "--fk-chunk", type=int, default=None,
        help="configurations per batched kinematics or validity call"
        + d("adapter.fk_chunk", "config (65536)"),
    )
    group.add_argument(
        "--ik-set-size", type=int, default=None,
        help="scored IK goal configs kept per task goal, arbitrated by the"
        " search as multi-source goals (0 = every valid config the app"
        " provides)" + d("adapter.ik_set_size", "config (0)"),
    )
    group.add_argument(
        "--roadmap-nodes", type=int, default=None,
        help="sampled nodes per arm roadmap" + d("roadmap.num_nodes", "app config"),
    )
    group.add_argument(
        "--roadmap-knn", type=int, default=None,
        help="KNN edges per roadmap node" + d("roadmap.knn", "app config"),
    )
    group.add_argument(
        "--max-edge-distance", type=float, default=None,
        help="discard KNN edges longer than this joint-space distance"
        + d("roadmap.max_edge_distance", "app config"),
    )


def add_table_cli(parser, defaults: Config | None = None) -> None:
    """Add collision-table certificate flags."""
    group = parser.add_argument_group("cuarms collision table")
    d = _default_note(defaults)
    group.add_argument(
        "--table-margin", type=float, default=None,
        help="pairwise collision margin in meters (negative = contact"
        " tolerance)" + d("table.margin", "app config"),
    )
    group.add_argument(
        "--swept-voxel", type=float, default=None,
        help="voxel size reducing manipulation swept volumes (smaller ="
        " finer certificate, larger tables)"
        + d("table.swept_voxel", "config (0.06)"),
    )


def add_cost_cli(parser, defaults: Config | None = None) -> None:
    """Add global cost-weight flags (priced by search, retiming, and refine).

    CostConfig.retime_law is deliberately NOT a flag: it is the benchmark's
    scoring law (it sets the retiming clock and the accept gate's time
    unit), owned by each application's bench config in code — runs with
    different retime laws are not comparable.
    """
    group = parser.add_argument_group("cuarms cost")
    d = _default_note(defaults)
    group.add_argument(
        "--cost-weights", "--refine-weights", nargs="+", type=float,
        default=None, metavar="W",
        help="W_MK W_SOC followed by one weight per distance metric"
        + d("cost.weights", "config (1, 1, 0.1)"),
    )
    group.add_argument(
        "--distance-metric", "--refine-distance-metric",
        nargs="+", choices=[*distance_metric_names, "spheres"], default=None,
        help="one or more additive distance metrics, aligned with trailing cost weights"
        + d("cost.distance_metric", "app config"),
    )


def add_refine_cli(parser, defaults: Config | None = None) -> None:
    """Add anytime-refinement flags."""
    group = parser.add_argument_group("cuarms refinement")
    d = _default_note(defaults)
    group.add_argument(
        "--refine", type=float,
        default=0.0 if defaults is None else defaults.refine.budget_seconds,
        help="anytime refinement budget in seconds after the solve (0 = off)"
        + d("refine.budget_seconds", "config (0)"),
    )
    group.add_argument(
        "--refine-algo",
        choices=list(refine_algorithm_names),
        default=None,
        help="edit = splice validated edits into the frozen plan; rebuild ="
        " re-solve a solution-restricted subproblem; sipp = replan one robot"
        " wholesale per iteration against the frozen rest; '+'-joined ="
        " refiner mixture on one loop"
        + d("refine.algorithm", "app config"),
    )
    group.add_argument(
        "--rebuild-optimize", action=argparse.BooleanOptionalAction,
        default=None,
        help="run the rebuild subproblem re-solve as anytime DFBnB"
        " (SearchConfig.optimize) instead of a first-solution dive"
        + d("refine.rebuild_optimize", "config (on)"),
    )
    group.add_argument(
        "--rebuild-slot-seconds", type=float, default=None,
        help="rebuild subproblem slot duration in seconds (time-uniform"
        " edge subdivision; set to the domain's dwell time; 0 = distance"
        " subdivision)" + d("refine.rebuild_slot_seconds", "config (0)"),
    )
    group.add_argument(
        "--rebuild-max-edge-distance", type=float, default=None,
        help="rebuild subproblem edge subdivision in radians (distance"
        " mode's slot granularity)"
        + d("refine.rebuild_max_edge_distance", "config (0.5)"),
    )
    group.add_argument(
        "--rebuild-anneal", type=float, default=None,
        help="granularity annealing floor: halve the rebuild subproblem"
        " granularity after converged-but-rejected passes, down to this"
        " floor (0 = off)" + d("refine.rebuild_anneal", "config (0)"),
    )
    group.add_argument(
        "--refine-moves", nargs="+", default=None,
        choices=["shortcut"],
        help="restrict refinement to these moves (single-move debugging"
        " run)" + d("refine.moves", "config.refine.moves"),
    )
    group.add_argument(
        "--proposals-per-batch", type=int, default=None,
        help="edit proposals collected per certification batch"
        + d("refine.proposals_per_batch", "config (256)"),
    )


def add_planner_cli(
    parser, defaults: Config | None = None, *, tpg: bool = False
) -> None:
    """Attach the full shared cuArms CLI surface; ``defaults`` = the application's
    folded Config, rendered as each flag's default in --help."""
    add_search_cli(parser, defaults)
    add_roadmap_cli(parser, defaults)
    add_table_cli(parser, defaults)
    add_cost_cli(parser, defaults)
    add_refine_cli(parser, defaults)
    if tpg:
        parser.add_argument(
            "--tpg",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="run terminal temporal-plan-graph scheduling"
            + _default_note(defaults)("tpg", "off"),
        )
    output = parser.add_argument_group("cuarms output")
    output.add_argument(
        "--phase-detail",
        action="store_true",
        help="print top-level host-wall phases and their direct components"
        " (mode-validity is always shown)",
    )


def configure_output(args) -> None:
    """Apply shared process-level CLI presentation options."""
    from cuarms.profiling import set_phase_detail

    set_phase_detail(getattr(args, "phase_detail", False))


def overrides_from_args(args) -> dict:
    """Extract explicit core overrides as {dotted field path: value}."""
    overrides = {}
    for path, dest in _FIELD_FLAGS:
        value = getattr(args, dest, None)
        if value is not None:
            if path == "search.select.k_per_end" and value == 0:
                value = None
            overrides[path] = tuple(value) if isinstance(value, list) else value
    metrics = getattr(args, "distance_metric", None)
    weights = getattr(args, "cost_weights", None)
    if metrics is not None:
        metrics = tuple("sphere" if metric == "spheres" else metric for metric in metrics)
        overrides["cost.distance_metric"] = metrics[0] if len(metrics) == 1 else metrics
        if len(metrics) == 1:
            overrides["cost.distance_weights"] = ()
    if metrics is not None and len(metrics) > 1:
        if weights is None or len(weights) != 2 + len(metrics):
            raise ValueError(
                "multiple distance metrics require cost weights W_MK W_SOC"
                " followed by one weight per metric"
            )
        distance_total = sum(weights[2:])
        if distance_total <= 0.0:
            raise ValueError("at least one distance metric weight must be positive")
        overrides["cost.weights"] = (weights[0], weights[1], distance_total)
        overrides["cost.distance_weights"] = tuple(
            weight / distance_total for weight in weights[2:]
        )
    elif weights is not None:
        overrides["cost.weights"] = tuple(weights)
    return overrides


def apply_overrides(config: Config, overrides: dict) -> Config:
    """Apply {dotted field path: value} overrides via nested replace."""
    cost = {path[5:]: value for path, value in overrides.items()
            if path.startswith("cost.")}
    for path, value in overrides.items():
        if path.startswith("cost."):
            continue
        config = _replace_field(config, path.split("."), value)
    if cost:
        config = dataclasses.replace(config, cost=dataclasses.replace(config.cost, **cost))
    return config


def _replace_field(node, path: list, value):
    if len(path) > 1:
        value = _replace_field(getattr(node, path[0]), path[1:], value)
    return dataclasses.replace(node, **{path[0]: value})


def refine_overrides_from_args(args) -> dict:
    """Extract explicit refinement CLI overrides."""
    flags = {
        "algorithm": args.refine_algo,
        "rebuild_slot_seconds": args.rebuild_slot_seconds,
        "rebuild_max_edge_distance": args.rebuild_max_edge_distance,
        "rebuild_anneal": args.rebuild_anneal,
        "proposals_per_batch": args.proposals_per_batch,
    }
    flags["rebuild_optimize"] = args.rebuild_optimize
    return {key: value for key, value in flags.items() if value is not None}


def config_from_args(config: Config, args, log_dir: str = "output/refine") -> Config:
    """Apply shared cuArms CLI options."""
    configure_output(args)
    config = apply_overrides(config, overrides_from_args(args))
    if args.refine < 0:
        raise ValueError(f"refine budget must be nonnegative, got {args.refine}")
    if args.refine == 0:
        return dataclasses.replace(
            config,
            refine=dataclasses.replace(
                config.refine, budget_seconds=0.0, budget_iterations=None
            ),
        )
    return with_refine_budget(
        config, args.refine,
        log_dir=log_dir,
        moves=tuple(args.refine_moves) if args.refine_moves else None,
        budget_iterations=None,
        **refine_overrides_from_args(args),
    )
