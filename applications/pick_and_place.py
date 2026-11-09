# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Your own task, start to finish: two arms each move a cube, planned with cuArms.

    python pick_and_place.py [--robot franka | path/to/robot.yml | path/to/robot.urdf] [--out DIR] [--gif plan.gif]

The script builds the scene in code, turns each pick and place into an action with the
geometry tools (IK, then a straight vertical stroke), lets the planner coordinate the two
arms, and checks the plan with validate.py. --out writes problem.json (scene and task) and
plan.json, which `python validate.py` and `python -m cuarms.api.render` read. To use another arm, pass its cuRobo config or
URDF as --robot (a URDF gets collision spheres fitted on first use; see README.md), and adapt
the start configuration and the poses to its reach.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import cuarms
from validate import validate

FRANKA_START = (0.0, -1.0, 0.0, -2.4, 0.0, 1.4, 0.8)
CUBE = (0.05, 0.05, 0.05)
TOP_DOWN = (0.0, 1.0, 0.0, 0.0)  # the tool pointing down: turned 180 degrees about x
LIFT = 0.12  # m: a stroke starts and ends this far above the grasp or release
GRIPPER_SECONDS = 0.2  # closing or opening the gripper
IDENTITY = (1.0, 0.0, 0.0, 0.0)
GRASP = (0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0)  # ee_T_obj: the upright cube, centered on the downward tool


def stroke(geometry: cuarms.Geometry, robot: str, xyz, **checks):
    """Options for one vertical stroke reaching `xyz` with the tool pointing down."""
    tool = (*xyz, *TOP_DOWN)
    options = []
    for q in geometry.ik(robot, tool, n=8, **checks):
        path = geometry.cartesian_path(robot, q, [(xyz[0], xyz[1], xyz[2] + LIFT, *TOP_DOWN)])
        if path is not None:
            trace = np.concatenate([path[::-1], path[1:]]).astype(np.float32)
            if geometry.trace_clear(robot, trace):
                options.append(cuarms.Option({robot: trace}, effect_tick=len(path) - 1))
    return options[:4]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--robot", default="franka", help='"franka", a cuRobo config, or a URDF')
    parser.add_argument("--seconds", type=float, default=10.0)
    parser.add_argument("--out", type=Path, help="write problem.json and plan.json here")
    parser.add_argument("--gif", help="render the plan to this file")
    args = parser.parse_args()

    # 1. The scene: robots (model, base pose, start), obstacles, and movable objects.
    #    Poses are (x, y, z, qw, qx, qy, qz) in meters; joints are radians.
    scene = cuarms.Scene(
        robots=(cuarms.Robot("left", args.robot, (-0.5, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), FRANKA_START),
                cuarms.Robot("right", args.robot, (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0), FRANKA_START)),
        obstacles=(cuarms.Box("table", (1.2, 1.0, 0.1), (0.0, 0.0, -0.05, *IDENTITY)),),
        objects=(cuarms.Box("red", CUBE, (-0.15, -0.25, 0.035, *IDENTITY)),
                 cuarms.Box("blue", CUBE, (0.15, 0.25, 0.035, *IDENTITY))),
    )
    goals = {"red": (-0.15, 0.25, 0.028), "blue": (0.15, -0.25, 0.028)}  # where each cube goes
    planner = cuarms.Planner(scene)
    geometry = planner.geometry

    # 2. Actions: a pick (Grasp at the stroke's bottom) and a place (Release) per cube. The grasp
    #    holds the cube centered on the tool (GRASP: the cube's pose in the tool frame).
    actions = []
    for robot, cube in (("left", "red"), ("right", "blue")):
        start = scene.shape(cube).pose
        pick = stroke(geometry, robot, start[:3], ignore=(cube,))
        place = stroke(geometry, robot, goals[cube], ignore=(cube,), held={cube: (robot, GRASP)})
        if not pick or not place:
            raise SystemExit(f"{robot} cannot reach {cube}'s start or goal")
        actions += [cuarms.Action(f"pick_{cube}", (robot,), tuple(pick),
                                  cuarms.Grasp(cube, robot, GRASP, GRIPPER_SECONDS)),
                    cuarms.Action(f"place_{cube}", (robot,), tuple(place), cuarms.Release(cube, robot, GRIPPER_SECONDS))]

    # 3. Plan: each robot runs its actions in order; cuArms finds the motions in between and
    #    coordinates the arms, then refines the plan until the deadline.
    with planner.solve(cuarms.Skeleton(actions=tuple(actions)), cuarms.Cost(),
                       deadline=time.monotonic() + args.seconds) as run:
        for solution in run:
            print(f"makespan {solution.makespan:.2f} s after {solution.elapsed:.1f} s")
    if run.best is None:
        raise SystemExit(f"no plan: {run.status} {run.error}")

    # 4. Check it independently, and look at it.
    task = {"kind": "place", "goals": {c: {"at": (*xyz, *IDENTITY), "tolerance": (0.01, np.pi)} for c, xyz in goals.items()}}
    problem = {"scene": scene.to_dict(), "task": task}
    report = validate(problem, run.best.to_dict())
    print(f"valid={report['valid']} success={report['success']} {report['violations'] or ''}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "problem.json").write_text(json.dumps(problem))
        run.best.save(str(args.out / "plan.json"))
        print(f"wrote {args.out}/problem.json and plan.json")
    if args.gif:
        from cuarms.api.render import Renderer

        Renderer(scene).video(run.best, args.gif)
        print(f"wrote {args.gif}")


if __name__ == "__main__":
    main()
