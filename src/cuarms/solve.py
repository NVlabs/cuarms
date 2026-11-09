# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Solve one Problem: preflight, LaCAM search, and assembly of the timed plan.

`solve` checks the problem, runs the search, and turns the committed rounds into a TickPlan
with statistics. Refinement starts from the Result it returns.
"""
from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from typing import Optional

from cuarms.candidates import Candidate
from cuarms.lacam import LaCAM, reconstruct
from cuarms.preflight import run_preflight, run_preflight_static
from cuarms.problem import FkFn, Problem
from cuarms.profiling import phase, phase_detail_enabled, phase_report, phase_snapshot
from cuarms.retime import TickPlan
from cuarms.segments import Segment, assemble_segments, flatten_rounds
from cuarms.table import _PrebuiltSlotStore


@dataclass
class SolveStats:
    """Honest per-solve numbers (design contract #8)."""

    num_agents: int = 0
    k_top: int = 0
    round_ticks: int = 0
    rounds: int = 0
    stretched_rounds: int = 0
    hl_expansions: int = 0
    rounds_attempted: int = 0
    table_builds: int = 0
    table_pair_pieces: int = 0
    # Prebuilt slot-gate totals over cache misses.
    table_gate_domain: int = 0
    table_gate_survivors: int = 0
    table_gate_hits: int = 0
    table_dense_fallbacks: int = 0
    revisits: int = 0
    preflight_seconds: float = 0.0
    search_init_seconds: float = 0.0
    search_seconds: float = 0.0
    solved: bool = False
    termination: str = ""  # "solved" | "optimal" | "bounded" | "timeout" | "hl_node_limit" | "exhausted"
    # SCOPE of "optimal"/"bounded": exhaustion certifies over the GENERATED
    # K-candidate successor graph (beam + k_top truncation, seed-dependent
    # via the beam's random fill), not the full move space. lower_bound =
    # f(root) is beam-independent, so gap == 0 — and only gap == 0 — is a
    # GLOBAL optimality proof.
    # Optimize mode (SearchConfig.optimize) only, zero otherwise — all in
    # the blended f currency (w_mk*rounds + w_soc*slots + w_sod*distance;
    # see the lacam module docstring — integer only at w_sod = 0 with unit
    # weights, NOT seconds): incumbents recorded at goal hits, f(root)
    # (the certificate target), the incumbent's f (inf until one exists),
    # and upper_bound - lower_bound. Exact seconds pricing lives only at refine
    # accept gates (retime.plan_cost), never here.
    solutions_found: int = 0
    lower_bound: float = 0.0
    upper_bound: float = 0.0
    gap: float = 0.0
    # optimize_weight bookkeeping (SearchStats mirrors): bound_ratio = the
    # configured w — the honest interval on the optimum is
    # [upper_bound / bound_ratio, upper_bound] (lower_bound stays the TRUE
    # f(root) lower bound); suboptimality_bound = w only when w > 1 AND a
    # certificate fired (termination "bounded").
    bound_ratio: float = 0.0
    suboptimality_bound: float = 0.0
    # Proof-tail telemetry: seconds from solve start to the LAST incumbent
    # record; the proof tail (wall spent proving the bound after the last
    # improvement) is search_seconds - last_improvement_seconds.
    last_improvement_seconds: float = 0.0
    # Group-commit counters (LaCAM.group_telemetry), filled only when the
    # problem has multi-participant ops: rendezvous_unmet /
    # follower_exit_invalid / partner_preempted / group_commits /
    # group_tree_forced. Empty for every existing domain — as_row() and
    # summary() omit it, keeping recorded rows unchanged.
    group: dict = field(default_factory=dict)
    # First incumbent (the init solution the anytime search then improves).
    first_solution_seconds: float = 0.0
    first_solution_f: float = 0.0
    phase_timings: dict = field(default_factory=dict)

    def as_row(self) -> dict:
        """JSON-safe solve telemetry: non-finite floats -> None, empty
        telemetry dicts omitted, plus an explicit time-to-solution field."""
        row = {
            key: (None if isinstance(value, float) and not math.isfinite(value) else value)
            for key, value in asdict(self).items()
            if value != {}
        }
        row["time_to_first_solution_seconds"] = (
            self.search_init_seconds + self.first_solution_seconds
            if self.solutions_found
            else self.search_seconds if self.solved
            else None
        )
        return row

    def summary(self) -> str:
        opt = (
            f" sols={self.solutions_found} f={self.upper_bound:.2f}"
            f" lb={self.lower_bound:.2f} gap={self.gap:.2f}"
            + (f" w={self.bound_ratio:g}" if self.bound_ratio > 1.0 else "")
            + " |"
            if self.solutions_found or self.lower_bound or self.gap
            else ""
        )
        group = (
            " " + " ".join(f"{k}={v}" for k, v in self.group.items()) + " |"
            if self.group
            else ""
        )
        return (
            f"cuarms) N={self.num_agents} K={self.k_top} L={self.round_ticks} |"
            f" solved={self.solved} ({self.termination})"
            f"{opt}"
            f" rounds={self.rounds} stretched={self.stretched_rounds} |"
            f" hl={self.hl_expansions} attempts={self.rounds_attempted} revisits={self.revisits} |"
            f" tables={self.table_builds} pair_pieces={self.table_pair_pieces} |"
            f"{group}"
            f" preflight={self.preflight_seconds:.2f}s search={self.search_seconds:.2f}s"
        )


@dataclass
class Result:
    """Always returned by solve(); check stats.solved (failure carries stats
    and an empty plan). segments is the plan's source of truth — refinement
    edits it and re-assembles; plan is its assembled tick frame; rounds is
    solve provenance (the committed search candidates)."""

    rounds: list[list[Candidate]]  # committed candidates, [round][agent]
    plan: TickPlan
    stats: SolveStats
    segments: list[list[Segment]] = field(default_factory=list)  # [robot][segment]
    problem: Optional[Problem] = None


def solve(
    problem: Problem,
    fk_spheres: Optional[FkFn] = None,
    verbose: bool = True,
    prebuilt_slots: Optional[_PrebuiltSlotStore] = None,
) -> Result:
    """Validate and solve one complete application-provided skeleton."""
    stats = SolveStats(
        num_agents=problem.num_agents,
        k_top=problem.config.search.select.k_top,
        round_ticks=problem.config.search.horizon
        * problem.agents[0].roadmap.ticks_per_edge,
    )

    started = time.monotonic()
    with phase("preflight"):
        if fk_spheres is not None:
            run_preflight(problem, fk_spheres)
        else:
            # Precomputed swept volumes skip only the FK-dependent half.
            run_preflight_static(problem)
    stats.preflight_seconds = time.monotonic() - started

    started = time.monotonic()
    with phase("search-init"):
        search = LaCAM(
            problem,
            problem.config,
            verbose=verbose,
            prebuilt_slots=prebuilt_slots,
        )
    starts = tuple(spec.start_node for spec in problem.agents)
    stats.search_init_seconds = time.monotonic() - started
    with phase("search"):
        goal_node = search.solve(starts)
    stats.search_seconds = time.monotonic() - started
    if phase_detail_enabled() and not problem.config.search.optimize:
        stats.phase_timings = phase_snapshot()
    for key, value in search.stats.as_dict().items():
        # SearchStats mirrors into SolveStats by shared field name; a renamed
        # or added SearchStats field must fail loudly, not become a stray attr.
        assert hasattr(stats, key), f"SolveStats has no field {key!r}"
        setattr(stats, key, value)
    if search.has_pairs:
        stats.group = dict(search.group_telemetry)
    stats.termination = search.termination
    if goal_node is None:
        stats.solved = False
        if verbose:
            print(f"cuarms timing) {phase_report()}")
            print(stats.summary())
        return Result(rounds=[], plan=TickPlan(paths=[]), stats=stats, problem=problem)

    # Optimize mode returns the rounds SNAPSHOTTED when the incumbent was
    # recorded — the plan of record, priced by stats.upper_bound (see
    # LaCAM.incumbent_rounds). Satisficing runs (incumbent_rounds is None)
    # reconstruct.
    if search.incumbent_rounds is not None:
        rounds = search.incumbent_rounds
    else:
        rounds = reconstruct(goal_node)
    with phase("retime"):
        sequences, stats.stretched_rounds, completion_rounds = flatten_rounds(
            problem, rounds, starts
        )
        plan = assemble_segments(problem, sequences, completion_rounds)
    stats.rounds = len(rounds)
    stats.solved = True
    if verbose:
        print(f"cuarms timing) {phase_report()}")
        print(stats.summary())
    return Result(
        rounds=rounds, plan=plan, stats=stats, segments=sequences, problem=problem
    )
