# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Tabletop: Franka arms hold, stack, pack, or unpack cubes, planned with cuArms.

    python tabletop.py -t pack -n 2 3 4 -s 0 1 2 [--skeletons 16] [--headless] [-v]

The instances are the paper's (tabletop_data/<task><num>_s<seed>.json: the scene and goals of
each seeded tabletop scene): hold (each of N arms ends holding a cube; N = 2-4), stack (cube i
on cube i+1, N = 2-4), and pack / unpack (every cube onto the platform / the floor, two arms,
N = 2, 3, 4, 6, 8). tabletop_sampler.py proposes the skeletons (which arm moves which cube, the
grasps, and the spots); the paper's experiments used ScheduleStream as this task planner. Each
trial's skeletons are planned on one planner (skeleton_search.py), and the cheapest plan then
plays in a window (not with --headless) and, with -v, is written as a GIF.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import cuarms
import skeleton_search
from cuarms.api.planner import canonical_config
from tabletop_sampler import Sampler

DATA = Path(__file__).resolve().parent / "tabletop_data"
COST = cuarms.Cost()
ROADMAP_NODES = 512  # per arm, as in the paper's tabletop experiments
SEARCH_SECONDS = 10.0  # per skeleton
REFINE_SECONDS = {"pack": 2.0}  # per skeleton, as in the paper; the other tasks get 1 s


def paper_config(task: str, seed: int = 0, scene: cuarms.Scene | None = None):
    """The planner settings of the paper's tabletop experiments, with their per-skeleton budgets."""
    config = canonical_config(ROADMAP_NODES, seed, scene)
    return skeleton_search.with_budgets(config, SEARCH_SECONDS, REFINE_SECONDS.get(task, 1.0))


def main() -> None:
    setting = argparse.ArgumentParser(add_help=False)  # read first: the budgets depend on --task
    setting.add_argument("-t", "--task", default="pack", choices=("hold", "stack", "pack", "unpack"))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], parents=[setting])
    parser.add_argument("-n", "--num", type=int, nargs="+", default=[2], help="cubes (hold: arms too)")
    parser.add_argument("-s", "--seed", type=int, nargs="+", default=[0], help="instances 0-14")
    skeleton_search.add_arguments(parser, paper_config(setting.parse_known_args()[0].task))
    args = parser.parse_args()
    rows = []
    for num in args.num:
        planner = None  # the seeds of one task and size share the cell: one planner, prepared once
        for seed in args.seed:
            name = f"{args.task}{num}_s{seed}"
            problem = json.loads((DATA / f"{name}.json").read_text())
            scene = cuarms.Scene.from_dict(problem["scene"])
            if planner is None:
                config = skeleton_search.planner_config(paper_config(args.task, seed, scene), args)
                planner = cuarms.Planner(scene, config=config)
                planner.prepare()
            planner.reset(scene, seed=seed)
            sampler = Sampler(scene, problem["task"], planner.geometry, np.random.default_rng(seed))
            row, best = skeleton_search.plan(
                planner, problem, (("", skeleton) for skeleton in sampler.skeletons(args.skeletons)), COST,
                search=config.search.time_limit, refine=config.refine.budget_seconds, requested=args.skeletons,
                row={"name": name, "task": args.task, "num": num, "seed": seed}, out=args.out)
            rows.append(skeleton_search.check(problem, best, row, args.out))
            if best is not None and (args.video is not None or not args.headless):
                skeleton_search.display(cuarms.Renderer(scene), problem, best, name, args)
    if len(rows) > 1:
        print(skeleton_search.summary(rows))


if __name__ == "__main__":
    main()
