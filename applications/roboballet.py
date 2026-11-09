# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""RoboBallet: weld-tool Pandas reach weld targets around a workpiece, planned with cuArms.

    python roboballet.py --num-arms 4 --targets 10 --episode 0 --seed 0 [--skeletons 16] [--headless] [-v]

Each trial (episode, planner seed) plans the episode's targets as in the paper: the schedule
sampler (roboballet_assignment.py) proposes up to --skeletons assignments of targets to arms;
each becomes a skeleton whose weld actions offer every IK solution of their target, and
skeleton_search.py plans them on one planner and keeps the cheapest plan. The best plan then
plays in a window (not with --headless) and, with -v, is written as a video: weld targets are
drawn as frames that vanish once welded.

Data (roboballet_data/, from the RoboBallet benchmark): per arm count the cell (arm bases and
start, the workpiece's boxes), and per setting each episode's weld targets with the IK
solutions of every arm.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import cuarms
import skeleton_search
from cuarms.api.planner import canonical_config
from roboballet_assignment import iter_assignment_candidates, per_arm_sequences

HERE = Path(__file__).resolve().parent
DATA = HERE / "roboballet_data"
WELD_TOOL_PANDA = str(HERE / "models" / "panda_weldtool" / "panda_weldtool.yml")
DWELL_SECONDS = 0.5  # each weld holds the tool at its target
WELD_TOLERANCE = (0.025, float(np.radians(15.0)))  # m, rad: RoboBallet's success criterion
COST = cuarms.Cost(metric="sphere")
SEARCH_SECONDS = 10.0  # per skeleton, as in the paper
REFINE_SECONDS = {10: 2.0, 40: 6.0}  # per skeleton, by target count, as in the paper
CAMERA = {4: cuarms.Camera(eye=(1.6, -1.35, 1.9), target=(0.0, 0.0, 0.35), fov=45.0),  # the table cell
          8: cuarms.Camera(eye=(2.4, -2.0, 2.4), target=(0.0, 0.0, 0.85), fov=45.0)}  # ceiling arms at 1.8 m


def paper_config(targets: int, seed: int = 0, scene: cuarms.Scene | None = None):
    """The planner settings of the paper's RoboBallet experiments, with their per-skeleton budgets."""
    return skeleton_search.with_budgets(canonical_config(seed=seed, scene=scene), SEARCH_SECONDS, REFINE_SECONDS[targets])


def problem(arms: int, targets: int, episode: int) -> dict:
    """The scene and weld task of one episode (the validator's problem.json)."""
    cell = json.loads((DATA / f"cell_{arms}r.json").read_text())
    robots = tuple(cuarms.Robot(f"arm{i}", WELD_TOOL_PANDA, tuple(base), tuple(cell["start"]))
                   for i, base in enumerate(cell["bases"]))
    workpiece = tuple(cuarms.Box(b["id"], tuple(b["size"]), tuple(b["pose"])) for b in cell["workpiece"])
    with np.load(DATA / f"{arms}r_{targets}t.npz") as data:
        poses = data["targets"][episode]
    task = {"kind": "weld", "tolerance": list(WELD_TOLERANCE),
            "targets": [{"pose": pose.tolist(), "dwell": DWELL_SECONDS} for pose in poses]}
    return {"scene": cuarms.Scene(robots, workpiece).to_dict(), "task": task}


def schedule_description(sequences: list[list[int]], baseline: list[list[int]]) -> str:
    """The schedule's per-arm target orders, or only the arms that differ from the first schedule."""
    changed = [arm for arm, (sequence, first) in enumerate(zip(sequences, baseline, strict=True)) if sequence != first]
    arms, label = (changed, "changed") if changed else (range(len(sequences)), "schedule")
    return f"{label}=" + ";".join(f"a{arm}[{','.join(map(str, sequences[arm]))}]" for arm in arms)


def skeletons(arms: int, targets: int, episode: int, limit: int, diverse: bool):
    """(description, skeleton) per schedule of the sampler; each weld may use any IK solution of its target."""
    with np.load(DATA / f"{arms}r_{targets}t.npz") as data:
        n_goals, best_q = data["n_goals"][episode], data["best_q"][episode]
    start = np.tile(json.loads((DATA / f"cell_{arms}r.json").read_text())["start"], (arms, 1))
    baseline = None
    for rounds, goal_sets, _ in iter_assignment_candidates(n_goals, best_q, start, limit=limit,
                                                           diverse_count=limit if diverse else None):
        sequences = per_arm_sequences(rounds, arms)
        baseline = baseline or sequences
        actions = []
        for arm, sequence in enumerate(sequences):
            robot = f"arm{arm}"
            for target in sequence:
                options = tuple(cuarms.Option({robot: np.asarray(q, dtype=np.float32)[None, :7]})
                                for q in goal_sets[(arm, target)])
                actions.append(cuarms.Action(f"weld_{target}", (robot,), options, min_duration=DWELL_SECONDS))
        yield schedule_description(sequences, baseline), cuarms.Skeleton(actions=tuple(actions))


def main() -> None:
    setting = argparse.ArgumentParser(add_help=False)  # read first: the budgets depend on --targets
    setting.add_argument("--num-arms", type=int, default=4, choices=(4, 8))
    setting.add_argument("--targets", type=int, default=10, choices=(10, 40))
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], parents=[setting])
    parser.add_argument("--episode", type=int, nargs="+", default=[0], help="episodes 0-9")
    parser.add_argument("--seed", type=int, nargs="+", default=[0], help="planner (roadmap) seeds")
    parser.add_argument("--skeleton-pool", choices=("prefix", "diverse"), default="prefix",
                        help="the sampler's order (the smallest changes of its first schedule first), or the"
                             " most mutually different schedules first")
    parser.add_argument("--no-collision-overlay", dest="collision_overlay", action="store_false",
                        help="hide the translucent collision spheres over the robots")
    skeleton_search.add_arguments(parser, paper_config(setting.parse_known_args()[0].targets))
    args = parser.parse_args()
    if (args.num_arms, args.targets) == (8, 10):
        parser.error("the RoboBallet settings are 4 arms x 10 or 40 targets and 8 arms x 40 targets")
    renderer, rows = None, []
    for seed in args.seed:
        # The episodes share the cell, so they share its world and roadmaps (as in the paper).
        scene = cuarms.Scene.from_dict(problem(args.num_arms, args.targets, 0)["scene"])
        config = skeleton_search.planner_config(paper_config(args.targets, seed, scene), args)
        planner = cuarms.Planner(scene, config=config)
        planner.prepare()
        for episode in args.episode:
            name = f"{args.num_arms}r_{args.targets}t_ep{episode}_s{seed}"
            instance = problem(args.num_arms, args.targets, episode)
            planner.reset()
            row, best = skeleton_search.plan(
                planner, instance,
                skeletons(args.num_arms, args.targets, episode, args.skeletons, args.skeleton_pool == "diverse"),
                COST, search=config.search.time_limit, refine=config.refine.budget_seconds, requested=args.skeletons,
                row={"name": name, "arms": args.num_arms, "targets": args.targets, "episode": episode, "seed": seed},
                out=args.out)
            rows.append(skeleton_search.check(instance, best, row, args.out))
            if best is not None and (args.video is not None or not args.headless):
                renderer = renderer or cuarms.Renderer(scene, collision_overlay=args.collision_overlay)
                skeleton_search.display(renderer, instance, best, name, args, camera=CAMERA[args.num_arms])
    if len(rows) > 1:
        print(skeleton_search.summary(rows))


if __name__ == "__main__":
    main()
