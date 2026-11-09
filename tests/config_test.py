# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
import argparse
import dataclasses

import pytest

from cuarms.cli import add_planner_cli, config_from_args
from cuarms.config import (
    AdapterConfig,
    CostConfig,
    Config,
    with_refine_budget,
    with_refine_knobs,
    with_seed,
)


def parse(*args):
    parser = argparse.ArgumentParser()
    add_planner_cli(parser, tpg=True)
    return parser.parse_args(args)


def test_tpg_flag_is_opt_in():
    parser = argparse.ArgumentParser()
    add_planner_cli(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(["--tpg"])


def test_core_flags_reach_nested_config():
    config = config_from_args(
        Config(),
        parse(
            "--max-time", "45", "--horizon", "2", "--max-hl-nodes", "500",
            "--optimize", "--beam-width", "64", "--greedy-fraction", "0.75",
            "--rank", "f", "--k-top", "20", "--k-per-end", "3",
            "--fk-chunk", "131072",
            "--roadmap-nodes", "512", "--roadmap-knn", "24",
            "--max-edge-distance", "1.5",
            "--table-margin", "-0.001",
            "--swept-voxel", "0.01",
            "--tpg",
        ),
    )
    assert config.search.time_limit == 45.0
    assert config.search.horizon == 2
    assert config.search.max_hl_nodes == 500
    assert config.search.optimize is True
    assert config.search.beam.width == 64
    assert config.search.beam.greedy_fraction == 0.75
    assert config.search.rank.policy == "f"
    assert config.search.select.k_top == 20
    assert config.search.select.k_per_end == 3
    assert config.adapter.fk_chunk == 131072
    assert config.roadmap.num_nodes == 512
    assert config.roadmap.knn == 24
    assert config.roadmap.max_edge_distance == 1.5
    assert config.table.margin == -0.001
    assert config.table.swept_voxel == 0.01
    assert config.tpg


def test_no_flags_inherit_the_app_config_unchanged():
    assert config_from_args(Config(), parse()) == Config()


def test_refine_cli_uses_the_app_numeric_default():
    base = with_refine_budget(Config(), 2.0)
    parser = argparse.ArgumentParser()
    add_planner_cli(parser, defaults=base)

    assert parser.parse_args([]).refine == 2.0


def test_zero_refine_turns_off_an_app_default():
    base = with_refine_budget(Config(), 2.0, budget_iterations=8)
    config = config_from_args(base, parse("--refine", "0"))
    assert config.refine.budget_seconds == 0.0
    assert config.refine.budget_iterations is None


def test_negative_refine_is_invalid():
    with pytest.raises(ValueError, match="nonnegative"):
        config_from_args(Config(), parse("--refine", "-1"))


def test_phase_detail_is_a_shared_output_flag_not_a_config_field():
    from cuarms.profiling import add_wall, phase_report

    assert config_from_args(Config(), parse("--phase-detail")) == Config()
    add_wall("search", 0.1, 1)
    assert "phase detail (inclusive host wall)" in phase_report()
    config_from_args(Config(), parse())  # restore the process-wide default


def test_ik_set_size_zero_means_unbounded_and_negative_is_invalid():
    assert config_from_args(Config(), parse("--ik-set-size", "0")).adapter.ik_set_size == 0
    with pytest.raises(ValueError, match="nonnegative"):
        AdapterConfig(ik_set_size=-1)
    with pytest.raises(ValueError, match="positive"):
        AdapterConfig(fk_chunk=0)


def test_legacy_two_cost_weights_are_padded_with_zero_sod():
    config = config_from_args(Config(), parse("--cost-weights", "1", "0.5"))
    assert config.cost.weights == (1.0, 0.5, 0.0)
    assert config.refine.budget_seconds == 0.0


def test_refine_weight_flag_aliases_survive():
    config = config_from_args(
        Config(),
        parse("--refine-weights", "1", "0.5", "--refine-distance-metric", "ee"),
    )
    assert config.cost.weights == (1.0, 0.5, 0.0)
    assert config.cost.distance_metric == "ee"


def test_with_seed_ties_search_and_refine():
    config = with_seed(Config(), 7)
    assert config.search.seed == 7
    assert config.refine.seed == 7


def test_zero_k_per_end_explicitly_restores_uncapped_selection():
    config = config_from_args(
        dataclasses.replace(
            Config(),
            search=dataclasses.replace(
                Config().search,
                select=dataclasses.replace(
                    Config().search.select, k_per_end=1
                ),
            ),
        ),
        parse("--k-per-end", "0"),
    )
    assert config.search.select.k_per_end is None


def test_refine_knobs_engage_on_seconds_or_iterations_and_raise_otherwise():
    """budget_iterations alone (the deterministic A/B mode) engages refinement;
    refine knobs with no budget raise instead of silently dropping."""
    engaged = with_refine_knobs(Config(), 0.0,
                                overrides={"budget_iterations": 8,
                                           "algorithm": "rebuild"})
    assert engaged.refine.budget_iterations == 8
    assert engaged.refine.algorithm == "rebuild"
    assert engaged.refine.budget_seconds == 0.0

    seconds = with_refine_knobs(Config(), 6.0, moves=("edit",),
                                overrides={"log_dir": "/tmp/x"})
    assert seconds.refine.budget_seconds == 6.0
    assert seconds.refine.moves == ("edit",)

    untouched = with_refine_knobs(Config(), 0.0,
                                  overrides={"log_dir": "/tmp/x"})
    assert untouched == Config()

    with pytest.raises(ValueError, match="need a budget"):
        with_refine_knobs(Config(), 0.0, overrides={"algorithm": "edit"})
    with pytest.raises(ValueError, match="need a budget"):
        with_refine_knobs(Config(), 0.0, moves=("edit",))


def test_dropped_flags_gone_but_fields_survive():
    """--optimize-weight/--rebuild-rank/--sipp-pick are pruned from the CLI
    (settled defaults); the RefineConfig fields remain override-reachable."""
    for flag in ("--optimize-weight", "1.5"), ("--rebuild-rank", "f"), ("--sipp-pick", "uniform"):
        with pytest.raises(SystemExit):
            parse("--refine", "6", *flag)
    config = with_refine_budget(
        Config(), 6.0, rebuild_optimize=True, rebuild_optimize_weight=1.5,
        rebuild_rank="f", sipp_pick="uniform",
    )
    assert config.refine.rebuild_optimize_weight == 1.5
    assert config.refine.rebuild_rank == "f"
    assert config.refine.sipp_pick == "uniform"
    default = config_from_args(
        Config(), parse("--refine", "6", "--refine-algo", "rebuild")
    )
    assert default.refine.rebuild_optimize_weight == 1.0


def test_unsupported_refine_expression_is_rejected():
    with pytest.raises(SystemExit):  # unvalidated expressions die at argparse
        parse("--refine", "6", "--refine-algo", "sipp+rebind")


def test_three_cost_weights_and_metric_apply_without_refinement():
    config = config_from_args(
        Config(),
        parse(
            "--cost-weights", "1", "0.5", "0.25",
            "--distance-metric", "ee-sphere",
        ),
    )
    assert config.cost.weights == (1.0, 0.5, 0.25)
    assert config.cost.distance_metric == "ee-sphere"
    assert config.refine.budget_seconds == 0.0


def test_single_distance_metric_clears_inherited_mixture_weights():
    base = dataclasses.replace(
        Config(),
        cost=CostConfig(
            distance_metric=("sphere", "ee"),
            distance_weights=(0.05, 0.95),
        ),
    )
    config = config_from_args(
        base,
        parse(
            "--distance-metric", "joint",
            "--cost-weights", "1", "0", "1",
        ),
    )
    assert config.cost.distance_metric == "joint"
    assert config.cost.distance_weights == ()
    assert config.cost.weights == (1.0, 0.0, 1.0)


def test_multiple_distance_metrics_align_with_trailing_cost_weights():
    config = config_from_args(
        Config(),
        parse(
            "--distance-metric", "ee", "spheres",
            "--cost-weights", "1", "0.5", "0.25", "0.75",
        ),
    )
    assert config.cost.distance_metric == ("ee", "sphere")
    assert config.cost.weights == (1.0, 0.5, 1.0)
    assert config.cost.distance_weights == (0.25, 0.75)
