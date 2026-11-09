# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""One trial of an application: plan a task planner's skeletons with cuArms, keep the cheapest.

Each skeleton is searched until its first plan (at most `search` seconds) and then refined for
`refine` seconds, on the roadmaps the planner shares across the trial's skeletons, as in the
paper's experiments. A skeleton the planner rejects before searching (status "invalid", e.g.
cyclic orders) does not count toward the `requested` skeletons, as in the paper. The clock starts at the trial: the caller builds the planner (the scene's
world), and trials in one scene may share its sampled roadmaps (Planner.reset).

The log has one `skeleton)` line per skeleton (its first plan, the refined plan, and the best
so far), a `time)` line (where the trial's time went), and a `result)` line (the best plan,
checked by validate.py). Rows go to OUT/rows.jsonl, the problem, the best plan, and its skeleton
to OUT/<name>/. The applications share their command line (`add_arguments`, `planner_config`)
and how they show a plan (`display`): a window unless --headless, and a GIF with -v.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
from pathlib import Path
from typing import Callable, Iterable, Iterator

import cuarms
from cuarms import profiling
from cuarms.api.planner import Run
from cuarms.cli import add_planner_cli, config_from_args
from validate import validate

# Planner phases (cuarms.profiling) grouped for the time breakdown, by name prefix.
TIME_GROUPS = {"roadmaps": ("build/", "roadmap/", "collision/"), "search": ("preflight", "search", "retime"),
               "refinement": ("refine/",), "scheduling": ("tpg/",)}


def add_arguments(parser: argparse.ArgumentParser, paper, skeletons: bool = True) -> None:
    """The flags every application takes; `paper`: the paper's planner Config, the defaults
    --help shows (its search time limit and refinement budget are per skeleton). `skeletons`:
    the task planner proposes several skeletons per trial (--skeletons)."""
    if skeletons:
        parser.add_argument("--skeletons", type=int, default=16, help="skeletons from the task planner per trial")
    parser.add_argument("--headless", action="store_true", help="no window")
    parser.add_argument("-v", "--video", nargs="?", const="", default=None,
                        help="write each trial's plan as a GIF (default name: <trial>.gif)")
    parser.add_argument("--out", type=Path, help="write rows.jsonl and each trial's problem and best plan here")
    add_planner_cli(parser, defaults=paper, tpg=True)


def planner_config(paper, args: argparse.Namespace):
    """`paper` with the planner flags given on the command line (no refinement logs on disk)."""
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    return config_from_args(paper, args, log_dir="")


def with_budgets(config, search: float, refine: float):
    """`config` with a search time limit and a refinement budget per skeleton."""
    return dataclasses.replace(config, search=dataclasses.replace(config.search, time_limit=search),
                               refine=dataclasses.replace(config.refine, budget_seconds=refine))


def display(renderer: cuarms.Renderer, problem: dict, best: cuarms.Solution, name: str,
            args: argparse.Namespace, camera="iso") -> None:
    """Write the plan as a GIF (-v) and play it in a window (unless --headless), with the task's
    markers: goals, and weld targets that vanish once welded."""
    markers, highlight = renderer.annotations(problem, best)
    if args.video is not None:
        path = renderer.video(best, args.video or f"{name}.gif", camera=camera, markers=markers, highlight=highlight)
        print(f"video) {path}", flush=True)
    if not args.headless:
        renderer.show(best, camera=camera, markers=markers, highlight=highlight)


def _metrics(solution: cuarms.Solution) -> str:
    return (f"mk={solution.makespan:.3f} soc={solution.completion:.3f} sod={solution.distance:.3f}"
            f" cost={solution.cost:.3f}")


def plan(planner: cuarms.Planner, problem: dict, skeletons: Iterable[tuple[str, cuarms.Skeleton]],
         cost: cuarms.Cost, *, search: float, refine: float, row: dict, requested: int,
         out: Path | None = None, metric: Callable[[cuarms.Solution], float] | None = None,
         ) -> tuple[dict, cuarms.Solution | None]:
    """Plan `skeletons` ((description, skeleton) pairs, in the task planner's order; a generator
    is sent each skeleton's Run) and return `row` completed with the trial's results, and the
    best plan. row["cost_curve"] lists every plan found as [seconds, value] (`metric`, default the
    plan's cost), the anytime curve."""
    profiling.phase_report(reset=True)
    started = time.monotonic()
    row = {**row, "skeletons": 0, "solved": 0, "rejected": 0, "cost_curve": []}
    best = selected = best_skeleton = None
    seconds = {"skeletons": 0.0}
    proposed, index, run = iter(skeletons), -1, None
    while row["skeletons"] < requested:
        sampling = time.monotonic()
        item = _next(proposed, run)
        seconds["skeletons"] += time.monotonic() - sampling
        if item is None:
            break
        description, skeleton = item
        index += 1
        skeleton_started, first = time.monotonic(), None
        with planner.solve(skeleton, cost, deadline=time.monotonic() + search + refine, refine_seconds=refine) as run:
            for solution in run:
                value = solution.cost if metric is None else metric(solution)
                row["cost_curve"].append([round(time.monotonic() - started, 3), round(value, 4)])
                if first is None:
                    first = solution
                    if "first_makespan" not in row:
                        row.update(first_makespan=round(first.makespan, 3),
                                   first_seconds=round(time.monotonic() - started, 3))
        if run.status == "invalid":  # rejected before search: not one of the requested skeletons
            row["rejected"] += 1
            print(f"skeleton) #{index} rejected {description}".rstrip() + f" | invalid: {run.error}", flush=True)
            continue
        row["skeletons"] += 1
        line = f"skeleton) #{index} {row['skeletons']}/{requested} {description}".rstrip() + " | "
        if run.best is None:
            line += f"{run.status}" + (f": {run.error}" if run.error else "")
        else:
            row["solved"] += 1
            line += f"first mk={first.makespan:.3f} cost={first.cost:.3f} (dt={first.elapsed:.2f}s) | solved {_metrics(run.best)}"
            if best is None or run.best.cost < best.cost:
                best, selected, best_skeleton = run.best, index, skeleton
                line += f" | BEST #{index}"
            else:
                line += f" | best=#{selected} cost={best.cost:.3f}"
        print(f"{line} (dt={time.monotonic() - skeleton_started:.2f}s)", flush=True)
    row["planning_seconds"] = round(time.monotonic() - started, 3)
    roots = [edge for edge in profiling.phase_snapshot()["edges"] if edge["parent"] is None]
    for group, prefixes in TIME_GROUPS.items():
        seconds[group] = sum(edge["seconds"] for edge in roots if edge["name"].startswith(prefixes))
    seconds["other"] = row["planning_seconds"] - sum(seconds.values())
    row["seconds"] = {group: round(value, 3) for group, value in seconds.items()}
    print("time) " + " ".join(f"{group}={value:.2f}s" for group, value in seconds.items())
          + f" total={row['planning_seconds']:.2f}s", flush=True)
    if best is not None:
        row.update(selected=selected, makespan=round(best.makespan, 3), cost=round(best.cost, 3),
                   completion=round(best.completion, 3), distance=round(best.distance, 3))
        if out is not None:
            (out / row["name"]).mkdir(parents=True, exist_ok=True)
            (out / row["name"] / "skeleton.json").write_text(json.dumps(best_skeleton.to_dict()))
    return row, best


def _next(proposed: Iterator, run: Run | None):
    """The task planner's next (description, skeleton), or None; a generator is sent the Run of
    its last skeleton, so it can react to how it went (e.g. to why the planner rejected it)."""
    try:
        return proposed.send(run) if run is not None and hasattr(proposed, "send") else next(proposed)
    except StopIteration:
        return None


def check(problem: dict, best: cuarms.Solution | None, row: dict, out: Path | None = None) -> dict:
    """`row` with the validator's verdict on the best plan (and its violations); prints the
    `result)` line and saves the trial (OUT/rows.jsonl, OUT/<name>/problem.json and plan.json)."""
    label = " ".join(f"{key}={row[key]}" for key in ("episode", "task", "num", "seed") if key in row)
    if best is None:
        row = {**row, "valid": False, "success": False}
        print(f"result) failed {label} skeletons=0/{row['skeletons']} planning={row['planning_seconds']:.3f}s",
              flush=True)
    else:
        report = validate(problem, best.to_dict())
        row = {**row, "valid": report["valid"], "success": report["success"]}
        if "path_cost" in report:
            row["path_cost"] = report["path_cost"]
        if report["violations"]:
            row["violations"] = [v["message"] for v in report["violations"]]
        line = (f"result) {'solved' if report['success'] else 'failed'} {label} makespan={best.makespan:.3f}s"
                f" cost={best.cost:.3f} soc={best.completion:.3f}s sod={best.distance:.3f}")
        targets = problem["task"].get("targets")
        if targets is not None:  # a weld task: how many targets the plan reaches and holds
            missed = sum(v["check"] == "task" for v in report["violations"])
            line += f" reached={len(targets) - missed}/{len(targets)}"
        line += (f" skeletons={row['solved']}/{row['skeletons']} selected=#{row['selected']}"
                 f" planning={row['planning_seconds']:.3f}s")
        if not report["valid"]:
            line += " invalid: " + "; ".join(v["message"] for v in report["violations"] if v["check"] != "task")
        print(line, flush=True)
        if out is not None:
            (out / row["name"]).mkdir(parents=True, exist_ok=True)
            (out / row["name"] / "problem.json").write_text(json.dumps(problem))
            best.save(str(out / row["name"] / "plan.json"))
    if out is not None:
        with open(out / "rows.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
    return row


KEYS = ("first_makespan", "makespan", "first_seconds", "planning_seconds")


def summary(rows: list[dict], keys: tuple = KEYS) -> str:
    """The `summary)` line: trial counts and the medians of `keys` over valid, successful trials."""
    done = [r for r in rows if r["valid"] and r["success"]]
    medians = [f"{key}={statistics.median(r[key] for r in done):.3f}" for key in keys if done]
    return f"summary) trials={len(rows)} solved={len(done)} " + " ".join(f"median_{m}" for m in medians)
