# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Validate a plan against its problem, trusting only the problem and the trajectories.

    python validate.py problem.json plan.json

Rebuilds execution from the returned waypoints and grasp/release events and
checks, independently of the planner:
  1. format: every robot, monotone times, starting at its start configuration;
  2. limits: joint positions and velocities (recomputed from the waypoints);
  3. collisions: robots vs obstacles, robots vs robots, held and resting objects,
     on a resampled path (contact is allowed only between a robot and the object
     it grasps or releases, near that event);
  4. attachments: a grasp meets the object where it rests (or, in a handover,
     where the giver holds it); a released object rests where it is released; each
     object is always resting or held; hands holding it together agree on its pose.
     A feeder part (an MRMG assembly part) is absent until its first grasp, which
     must meet its supply pose;
  5. the task: weld targets reached and held, or objects at their goals
     (on a surface, or at a pose within a tolerance), or (kind "hold") each object
     held by its robot at the end, or (kind "sequence", the
     MRMG benchmark) every task's robots at its joint-space goal, its pick or place
     happening there, in the given order (see _sequence); a free-form instruction
     (kind "instruction", {"kind": "instruction", "text": ...}) has no machine-checkable
     goal: its `success` is `valid`, and the report says "task_checked": false.
Prints a one-line JSON report as the last line; `valid` and `success` are the scores.
For kind "sequence" the report adds `path_cost` (the MRMG paper's Eq. 2) and
`tasks_done`; held parts are also checked against resting parts.

The report also describes the motion (not scored here; tasks may score it):
  min_clearance        min surface distance between two robots' collision spheres (m;
                       negative = touching, as in a handover)
  per robot
    joint_path         sum of |dq| (rad)
    tool_path          distance the tool travels (m)
    cartesian_ratio    tool path / straight-line distance, over the robot's motions
                       between (near) stops and grasp/release events (1 = straight
                       lines; motions shorter than 2 cm are skipped)
    max_joint_speed    max |dq_j/dt| (rad/s)
    behind_base        fraction of the plan the tool spends behind the robot's base
                       (past the vertical plane through the base that faces the
                       workspace: the task's objects and targets)
    max_acceleration   peak |joint acceleration| (rad/s^2) and
    max_jerk           peak |joint jerk| (rad/s^3) once each waypoint corner is
                       blended: the 100 Hz velocity profile smoothed twice over
                       BLEND seconds (an S-curve), at the plan's own timing
  executable_makespan  the makespan after slowing the whole plan down uniformly
                       (which keeps the robots coordinated) until those peaks
                       respect ACCELERATION_LIMIT and JERK_LIMIT: acceleration
                       scales as 1/s^2 and jerk as 1/s^3 under a slowdown s
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass

import numpy as np
import torch

POSITION_LIMIT_SLACK = 1e-3  # rad
VELOCITY_SLACK = 1.02
VELOCITY_JOINT_SLACK = 1e-4  # rad, absorbs float32 time stamps
# Collision tolerance and resampling step: the scene's contract (cuarms.api.scene.Collision).
CONTACT_WINDOW = 1.0  # s around a grasp/release where robot-object contact is allowed
SEQUENCE_CONTACT_WINDOW = 0.25  # kind "sequence" (MRMG): contact only right at the grasp/release
GRASP_POSITION, GRASP_ANGLE = 5e-3, 0.05  # cuRobo IK acceptance gate
STOPPED = 1e-2  # rad/s, a robot slower than this has stopped
BLEND = 0.1  # s, corner blend for the acceleration and jerk metrics
ACCELERATION_LIMIT, JERK_LIMIT = 15.0, 500.0  # rad/s^2, rad/s^3 (cuRobo's Franka defaults), every robot
STRAIGHT_MIN = 0.02  # m, shorter motions have no cartesian_ratio


@dataclass
class Check:
    violations: list

    def fail(self, kind: str, message: str) -> None:
        self.violations.append({"check": kind, "message": message})


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return 2.0 * float(np.arccos(min(1.0, abs(float(np.dot(a, b))))))


def _compose(parent: np.ndarray, child: np.ndarray) -> np.ndarray:
    from cuarms.api.kinematics import compose_pose

    return compose_pose(torch.as_tensor(parent, dtype=torch.float32),
                        torch.as_tensor(child, dtype=torch.float32)).numpy()


def _resample(times: np.ndarray, paths: dict, step: float) -> tuple[np.ndarray, dict]:
    """Insert configurations so no joint moves more than `step` between rows."""
    stacked = np.concatenate([paths[r] for r in paths], axis=1)
    rows, stamps = [stacked[0]], [times[0]]
    for i in range(1, len(times)):
        steps = max(1, int(np.ceil(np.abs(stacked[i] - stacked[i - 1]).max() / step)))
        for k in range(1, steps + 1):
            alpha = k / steps
            rows.append(stacked[i - 1] + alpha * (stacked[i] - stacked[i - 1]))
            stamps.append(times[i - 1] + alpha * (times[i] - times[i - 1]))
    rows = np.asarray(rows)
    out, col = {}, 0
    for robot, path in paths.items():
        out[robot] = rows[:, col:col + path.shape[1]]
        col += path.shape[1]
    return np.asarray(stamps), out


def validate(problem: dict, plan: dict, root: str | None = None) -> dict:
    """`root`: the problem file's directory (its relative model and mesh paths)."""
    from cuarms.api.scene import Scene, build_world, object_spheres
    from cuarms.api.kinematics import arm_fk, transform_spheres

    scene = Scene.from_dict(problem["scene"], root)
    check = Check([])
    step, penetration = scene.collision.resolution, scene.collision.tolerance
    window = SEQUENCE_CONTACT_WINDOW if problem["task"]["kind"] == "sequence" else CONTACT_WINDOW
    robots = [r.id for r in scene.robots]
    times = np.asarray(plan["times"], dtype=np.float64)
    paths = {r: np.asarray(plan["paths"].get(r, []), dtype=np.float64) for r in robots}

    # 1. format
    if any(p.ndim != 2 or len(p) != len(times) for p in paths.values()):
        check.fail("format", "every robot needs one waypoint per time stamp")
        return _report(check, None, False)
    if times[0] != 0.0 or np.any(np.diff(times) < 0):
        check.fail("format", "times must start at 0 and never decrease")
    for robot in scene.robots:
        if np.abs(paths[robot.id][0] - np.asarray(robot.start)).max() > POSITION_LIMIT_SLACK:
            check.fail("format", f"{robot.id} does not start at its start configuration")

    full = build_world(scene)
    static = build_world(Scene(scene.robots, scene.obstacles, ()))
    arms = dict(zip(robots, static.arms, strict=True))

    # 2. limits
    for robot in robots:
        joints = static.get_arm_joints(arms[robot])
        low, high = (t.reshape(-1).cpu().numpy() for t in static.get_joint_limits(joints))
        velocity = static.get_velocity_limits(joints).reshape(-1).cpu().numpy()
        path = paths[robot]
        if np.any(path < low - POSITION_LIMIT_SLACK) or np.any(path > high + POSITION_LIMIT_SLACK):
            check.fail("limits", f"{robot} leaves its joint limits")
        dq, dt = np.abs(np.diff(path, axis=0)), np.diff(times)
        moving = dq.max(axis=1) > VELOCITY_JOINT_SLACK
        if np.any(moving & (dt <= 0)):
            check.fail("limits", f"{robot} moves in zero time")
        fast = moving & (dt > 0)
        if np.any(dq[fast] > velocity * VELOCITY_SLACK * dt[fast, None] + VELOCITY_JOINT_SLACK):
            check.fail("limits", f"{robot} exceeds its velocity limits")

    stamps, dense = _resample(times, paths, step)
    fk = {r: arm_fk(static, arms[r]) for r in robots}
    spheres, tools = {}, {}
    for r in robots:
        s, t = fk[r](torch.as_tensor(dense[r], dtype=torch.float32))
        spheres[r], tools[r] = s, t.cpu().numpy()

    # 3a. robots vs obstacles
    for r in robots:
        depth = static.get_sphere_distances(spheres[r]).max()
        if float(depth) > penetration:
            check.fail("collision", f"{r} penetrates an obstacle by {float(depth) * 1e3:.1f} mm")

    # 4. attachments, replayed in time order. A grasp of an object another robot holds
    # is a handover: both hold it until the giver releases.
    shapes = {s.id: s for s in scene.objects}
    resting = {s.id: np.asarray(s.pose, dtype=np.float64) for s in scene.objects if not s.feeder}
    supply = {s.id: np.asarray(s.pose, dtype=np.float64) for s in scene.objects if s.feeder}
    held = {}  # obj -> [[robot, ee_T_obj, since], ...]
    intervals = {obj: [] for obj in shapes}  # (start, end, robot or None, grasp, pose)
    since = {obj: 0.0 for obj in shapes}
    contact = []  # (robot, obj, time)
    handovers = []  # (robot, robot, time)
    for event in sorted(plan.get("events", []), key=lambda e: e["time"]):
        obj, robot, t = event["obj"], event["robot"], event["time"]
        index = min(int(np.searchsorted(stamps, t)), len(stamps) - 1)
        tool = tools[robot][index]
        holders = held.get(obj, [])
        if event["kind"] == "grasp":
            grasp = np.asarray(event["ee_T_obj"])
            if obj in resting:
                target = resting[obj]
            elif obj in supply:  # a feeder part appears in the gripper
                target = supply.pop(obj)
            elif holders and robot not in [h[0] for h in holders]:
                giver, giver_grasp, _ = holders[0]
                target = _compose(tools[giver][index], giver_grasp)
                handovers.append((giver, robot, t))
            else:
                check.fail("attachment", f"{robot} grasps {obj}, which it cannot take")
                continue
            pose = _compose(tool, grasp)
            if (np.linalg.norm(pose[:3] - target[:3]) > GRASP_POSITION
                    or _angle(pose[3:], target[3:]) > GRASP_ANGLE):
                check.fail("attachment", f"{robot}'s grasp misses {obj} at t={t:.2f}")
            if obj in resting:
                intervals[obj].append((since[obj], t, None, None, resting.pop(obj)))
            held.setdefault(obj, []).append([robot, grasp, t])
        else:
            entry = next((h for h in holders if h[0] == robot), None)
            if entry is None:
                check.fail("attachment", f"{robot} releases {obj}, which it does not hold")
                continue
            holders.remove(entry)
            intervals[obj].append((entry[2], t, robot, entry[1], None))
            if holders:
                handovers.append((robot, holders[0][0], t))
            else:
                del held[obj]
                resting[obj], since[obj] = _compose(tool, entry[1]), t
        contact.append((robot, obj, t))
    for obj, holders in held.items():
        for robot, grasp, start in holders:
            intervals[obj].append((start, stamps[-1], robot, grasp, None))
    for obj, pose in resting.items():
        intervals[obj].append((since[obj], stamps[-1], None, None, pose))

    # 4b. hands holding one object together (a carry, or a handover's exchange) agree on its pose
    for obj, spans in intervals.items():
        held_spans = [(a, b, r, g) for a, b, r, g, _ in spans if r is not None]
        for i, (a0, b0, r0, g0) in enumerate(held_spans):
            for a1, b1, r1, g1 in held_spans[i + 1:]:
                rows = np.flatnonzero((stamps >= max(a0, a1)) & (stamps <= min(b0, b1)))
                for k in rows:
                    p0, p1 = _compose(tools[r0][k], g0), _compose(tools[r1][k], g1)
                    if np.linalg.norm(p0[:3] - p1[:3]) > GRASP_POSITION or _angle(p0[3:], p1[3:]) > GRASP_ANGLE:
                        check.fail("attachment", f"{r0} and {r1} disagree on {obj}'s pose at t={stamps[k]:.2f}")
                        break

    # 3b. robots vs robots, except the two hands of a handover near the exchange
    for i, a in enumerate(robots):
        for b in robots[i + 1:]:
            exchanges = [t for x, y, t in handovers if {x, y} == {a, b}]
            keep = [k for k, stamp in enumerate(stamps)
                    if all(abs(stamp - t) > window for t in exchanges)]
            if keep:
                gap = _min_clearance(spheres[a][keep], spheres[b][keep])
                if gap < -penetration:
                    check.fail("collision", f"{a} and {b} collide ({-gap * 1e3:.1f} mm)")

    # 3c. objects: held vs obstacles/robots, resting vs robots
    local_of = {obj: object_spheres(full, obj).cpu() for obj in shapes}
    for obj in shapes:
        local = local_of[obj]
        for start, end, holder, grasp, pose in intervals[obj]:
            rows = np.flatnonzero((stamps >= start) & (stamps <= end))
            if not len(rows):
                continue
            if holder is None:
                world_spheres = transform_spheres(torch.as_tensor(pose, dtype=torch.float32)[None], local)
                for r in robots:
                    keep = [i for i in rows if not _near(contact, r, obj, stamps[i], window)]
                    if keep and _min_clearance(spheres[r][keep], world_spheres.to(spheres[r].device)) < -penetration:
                        check.fail("collision", f"{r} hits resting {obj}")
            else:
                carried = torch.stack([transform_spheres(
                    torch.as_tensor(_compose(tools[holder][i], grasp), dtype=torch.float32)[None], local)[0]
                    for i in rows]).to(spheres[holder].device)
                keep = [k for k, i in enumerate(rows) if not _near(contact, holder, obj, stamps[i], window)]
                if keep:
                    depth = float(static.get_sphere_distances(carried[keep]).max())
                    if depth > penetration:
                        check.fail("collision", f"held {obj} penetrates an obstacle by {depth * 1e3:.1f} mm")
                for r in robots:
                    co_held = [(a, b) for a, b, h, _, _ in intervals[obj] if h == r]
                    keep = [k for k, i in enumerate(rows) if not _near(contact, r, obj, stamps[i], window)
                            and not any(a <= stamps[i] <= b for a, b in co_held)]
                    if r != holder and keep and _min_clearance(
                            spheres[r][rows[keep]], carried[keep]) < -penetration:
                        check.fail("collision", f"{r} hits {obj} held by {holder}")
                if problem["task"]["kind"] == "sequence":  # MRMG: parts collide with each other
                    _held_vs_resting(obj, rows, carried, intervals, local_of, full, stamps, check, penetration)

    # 5. task
    if problem["task"]["kind"] == "sequence":
        success, done = _sequence(problem["task"], times, paths, plan.get("events", []), held, check)
        report = _report(check, float(times[-1]), success, _motion(problem, scene, times, paths, stamps, dense,
                                                                    tools, spheres, plan.get("events", [])))
        return {**report, "path_cost": round(path_cost(paths), 4), "tasks_done": done}
    success = _task(problem["task"], scene, stamps, tools, resting, held, check, intervals)
    report = _report(check, float(times[-1]), success, _motion(problem, scene, times, paths, stamps, dense,
                                                                tools, spheres, plan.get("events", [])))
    if problem["task"]["kind"] == "instruction":
        report["task_checked"] = False
    return report


def _held_vs_resting(obj, rows, carried, intervals, local_of, full, stamps, check, penetration) -> None:
    """A held object [rows] against every other object resting at those times."""
    from cuarms.api.kinematics import transform_spheres

    for other, spans in intervals.items():
        for start, end, holder, _, pose in spans:
            if other == obj or holder is not None:
                continue
            keep = [k for k, i in enumerate(rows) if start <= stamps[i] <= end]
            if not keep:
                continue
            still = transform_spheres(torch.as_tensor(pose, dtype=torch.float32)[None], local_of[other])
            if _min_clearance(carried[keep], still.to(carried.device)) < -penetration:
                check.fail("collision", f"held {obj} hits resting {other}")


GOAL_TOLERANCE = 1e-3  # rad per joint (kind "sequence", unless the task sets "tolerance")
MAX_WEIGHT, SUM_WEIGHT = 0.99, 0.01  # the MRMG paper's Eq. 2


def path_cost(paths: dict) -> float:
    """MRMG Eq. 2: the sum over plan segments of 0.99 * max + 0.01 * sum over robots of each
    robot's joint-space (L2) step. Between time stamps every robot moves linearly, so the
    sum does not change when segments are subdivided."""
    steps = np.stack([np.linalg.norm(np.diff(np.asarray(p, dtype=np.float64), axis=0), axis=1)
                      for p in paths.values()])
    return float(MAX_WEIGHT * steps.max(axis=0).sum() + SUM_WEIGHT * steps.sum())


def _sequence(task: dict, times, paths, events, held, check) -> tuple[bool, int]:
    """Kind "sequence": every task's robots reach its joint-space `goal` (each joint within
    `tolerance`), together; a "pick" task's robot grasps its part there, and a "place" task's
    robot releases it there (each part is grasped and released by exactly these events);
    and every (before, after) pair of `order` holds: the after task completes no earlier
    than the before task. A reach task completes at the first time its robots are at the
    goal once its predecessors are complete; a pick or place at its event's time."""
    tolerance = task.get("tolerance", GOAL_TOLERANCE)

    def at(robot, t):
        return np.array([np.interp(t, times, paths[robot][:, j]) for j in range(paths[robot].shape[1])])

    def reached(goal, t):
        return all(np.abs(at(r, t) - np.asarray(q)).max() <= tolerance for r, q in goal.items())

    ok = True
    if held:
        check.fail("task", f"parts still held at the end: {sorted(held)}")
        ok = False
    tasks = {t["id"]: t for t in task["tasks"]}
    expected = {}  # (kind, obj) -> (robot, task id)
    for t in task["tasks"]:
        if t["kind"] in ("pick", "place"):
            expected[("grasp" if t["kind"] == "pick" else "release", t["obj"])] = (t["robots"][0], t["id"])
    event_of = {}
    for e in events:
        key = (e["kind"], e["obj"])
        if key not in expected or expected[key][0] != e["robot"] or expected[key][1] in event_of:
            check.fail("task", f"{e['robot']}'s {e['kind']} of {e['obj']} at t={e['time']:.2f} is not one of "
                               "the tasks' picks and places")
            ok = False
            continue
        event_of[expected[key][1]] = e["time"]
    after = {i: [] for i in tasks}
    for a, b in task.get("order", []):
        after[a].append(b)
    indegree = {i: sum(i in v for v in after.values()) for i in tasks}
    ready = {i: 0.0 for i in tasks}
    queue = [i for i in tasks if not indegree[i]]
    done = 0
    while queue:
        current = tasks[queue.pop(0)]
        tid, goal = current["id"], current["goal"]
        if current["kind"] in ("pick", "place"):
            when = event_of.get(tid)
            if when is None:
                check.fail("task", f"task {tid}: no {current['kind']} of {current['obj']}")
                ok = False
                break
            if not reached(goal, when):
                check.fail("task", f"task {tid}: {current['robots'][0]} is not at the goal configuration "
                                   f"when it {'grasps' if current['kind'] == 'pick' else 'releases'} {current['obj']}")
                ok = False
                break
            if when < ready[tid] - 1e-9:
                check.fail("task", f"task {tid} happens at t={when:.2f}, before a task that must precede it "
                                   f"(complete at t={ready[tid]:.2f})")
                ok = False
                break
        else:
            candidates = [t for t in sorted(set(times.tolist())) if t >= ready[tid] - 1e-9]
            when = next((t for t in candidates if reached(goal, t)), None)
            if when is None:
                check.fail("task", f"task {tid}: {', '.join(goal)} never reach the goal configuration "
                                   f"after t={ready[tid]:.2f}")
                ok = False
                break
        done += 1
        for later in after[tid]:
            ready[later] = max(ready[later], when)
            indegree[later] -= 1
            if not indegree[later]:
                queue.append(later)
    if ok and done < len(tasks):
        check.fail("task", "the order is cyclic")
        ok = False
    return ok, done


def _motion(problem, scene, times, paths, stamps, dense, tools, spheres, events) -> dict:
    task = problem["task"]
    points = [s.pose[:2] for s in scene.objects] + [g["pose"][:2] for g in task.get("targets", [])]
    points = points or [r.base[:2] for r in scene.robots]
    center = np.mean(np.asarray(points, dtype=float), axis=0)
    dt = np.diff(stamps)
    robots = {}
    for robot in scene.robots:
        r, base = robot.id, np.asarray(robot.base[:2])
        step = np.linalg.norm(np.diff(dense[r], axis=0), axis=1)
        tool = tools[r][:, :3].astype(np.float64)
        moved = np.linalg.norm(np.diff(tool, axis=0), axis=1)
        # Motions: runs of moving steps, cut at the robot's grasp/release events.
        cuts = set(np.searchsorted(stamps, [e["time"] for e in events if e["robot"] == r]).tolist())
        path = straight = 0.0
        start = None
        for k in range(len(step) + 1):
            moving = k < len(step) and step[k] > STOPPED * dt[k]
            if start is not None and (not moving or k in cuts):
                chord = float(np.linalg.norm(tool[k] - tool[start]))
                if chord >= STRAIGHT_MIN:
                    path, straight = path + float(moved[start:k].sum()), straight + chord
                start = None
            if moving and start is None:
                start = k
        facing = center - base
        facing = facing / np.linalg.norm(facing) if np.linalg.norm(facing) > 1e-6 else np.zeros(2)
        behind = (tool[:-1, :2] - base) @ facing < 0
        waypoint_dq, waypoint_dt = np.abs(np.diff(paths[r], axis=0)), np.diff(times)
        fast = waypoint_dt > 1e-6
        acceleration, jerk = _blended_derivatives(times, paths[r])
        robots[r] = {
            "max_acceleration": round(acceleration, 2),
            "max_jerk": round(jerk, 1),
            "joint_path": round(float(step.sum()), 3),
            "tool_path": round(float(moved.sum()), 3),
            "cartesian_ratio": round(path / straight, 3) if straight else None,
            "max_joint_speed": round(float((waypoint_dq[fast] / waypoint_dt[fast, None]).max()), 3)
            if fast.any() else 0.0,
            "behind_base": round(float(dt[behind].sum() / dt.sum()), 3) if dt.sum() > 0 else 0.0,
        }
    ids = [r.id for r in scene.robots]
    clearance = min((_min_clearance(spheres[a], spheres[b]) for i, a in enumerate(ids) for b in ids[i + 1:]),
                    default=None)
    slowdown = max([1.0] + [max((v["max_acceleration"] / ACCELERATION_LIMIT) ** 0.5, (v["max_jerk"] / JERK_LIMIT) ** (1 / 3))
                            for v in robots.values()])
    return {"min_clearance": None if clearance is None else round(clearance, 4),
            "executable_makespan": round(float(times[-1]) * slowdown, 3), "robots": robots}


def _blended_derivatives(times: np.ndarray, path: np.ndarray, hz: float = 100.0) -> tuple[float, float]:
    """Peak |acceleration| and |jerk| of a piecewise-linear joint path whose corners are blended:
    the velocity sampled at `hz`, smoothed twice with a BLEND-second box filter."""
    if times[-1] <= 0.0 or len(times) < 2:
        return 0.0, 0.0
    grid = np.arange(0.0, times[-1] + 1.0 / hz, 1.0 / hz)
    q = np.stack([np.interp(grid, times, path[:, j]) for j in range(path.shape[1])], axis=1)
    velocity = np.diff(q, axis=0) * hz
    width = max(1, int(round(BLEND * hz)))
    box = np.ones(width) / width
    pad = np.pad(velocity, ((2 * width, 2 * width), (0, 0)))  # the robot is at rest before and after
    for _ in range(2):
        pad = np.stack([np.convolve(pad[:, j], box, mode="same") for j in range(pad.shape[1])], axis=1)
    acceleration = np.diff(pad, axis=0) * hz
    jerk = np.diff(acceleration, axis=0) * hz
    return float(np.abs(acceleration).max()), float(np.abs(jerk).max())


def _near(contact, robot, obj, t, window: float = CONTACT_WINDOW) -> bool:
    return any(r == robot and o == obj and abs(t - c) <= window for r, o, c in contact)


def _min_clearance(a: torch.Tensor, b: torch.Tensor) -> float:
    """Minimum surface distance between per-row sphere sets a [N, Sa, 4] and b [N|1, Sb, 4]."""
    from cuarms.api.kinematics import sphere_clearance

    gaps = sphere_clearance(a.reshape(len(a), -1, 4), b.reshape(len(b), -1, 4).to(a.device))
    return float(gaps.min()) if gaps.numel() else float("inf")


def _supporters(scene, shape, pose, resting) -> set[str]:
    """Obstacles and resting objects under `shape` at `pose` (the compiler's contract:
    they contain a point up to 15 mm below its lowest face)."""
    from cuarms.api.scene import support_probes, surface_distance

    probes = support_probes(shape, pose)
    others = [(s, s.pose) for s in scene.obstacles]
    others += [(s, resting[s.id]) for s in scene.objects if s.id in resting and s.id != shape.id]
    return {s.id for s, p in others if float(surface_distance(s, np.asarray(p), probes).min()) <= 0.0}


def _task(task: dict, scene, stamps, tools, resting, held, check, intervals_of) -> bool:
    kind = task["kind"]
    if kind == "instruction":  # free-form text: nothing to check beyond validity
        return True
    if kind == "weld":
        position, angle = task.get("tolerance", (GRASP_POSITION, GRASP_ANGLE))
        ok = True
        for i, target in enumerate(task["targets"]):
            goal = np.asarray(target["pose"])
            if not any(_held_for(tools[r], stamps, goal, position, angle, target.get("dwell", 0.0))
                       for r in tools):
                check.fail("task", f"weld target {i} is never reached and held")
                ok = False
        return ok
    if kind == "hold":  # each object held by its robot at the end
        ok = True
        for obj, goal in task["goals"].items():
            if not any(robot == goal["held_by"] for robot, _, _ in held.get(obj, [])):
                check.fail("task", f"{obj} is not held by {goal['held_by']} at the end")
                ok = False
        return ok
    if kind == "place":
        ok = True
        for obj, count in task.get("min_grippers", {}).items():
            for start, end, holder, _, _ in intervals_of.get(obj, []):
                if holder is None or end - start < 1e-3:
                    continue
                middle = (start + end) / 2
                holders = sum(1 for a, b, h, _, _ in intervals_of[obj] if h is not None and a <= middle <= b)
                if holders < count:
                    check.fail("task", f"{obj} is moved by fewer than {count} robots")
                    ok = False
                    break
        if held:
            check.fail("task", f"objects still held at the end: {sorted(held)}")
            ok = False
        for obj, goal in task["goals"].items():
            if obj not in resting:
                ok = False
                continue
            if "at" in goal:  # a goal pose, e.g. a slot or an upright orientation
                target, (position, angle) = np.asarray(goal["at"]), goal["tolerance"]
                if (np.linalg.norm(resting[obj][:3] - target[:3]) > position
                        or _angle(resting[obj][3:], target[3:]) > angle):
                    check.fail("task", f"{obj} does not end at its goal pose")
                    ok = False
                continue
            shape = next(s for s in scene.objects if s.id == obj)
            if goal["on"] not in _supporters(scene, shape, resting[obj], resting):
                check.fail("task", f"{obj} does not end on {goal['on']}")
                ok = False
        return ok
    raise ValueError(f"unknown task kind {kind!r}")


def _held_for(tool, stamps, goal, position, angle, dwell) -> bool:
    near = (np.linalg.norm(tool[:, :3] - goal[:3], axis=1) <= position) & np.array(
        [_angle(q, goal[3:]) <= angle for q in tool[:, 3:]])
    if not near.any():
        return False
    best, start = 0.0, None
    for i, inside in enumerate(near):
        if inside and start is None:
            start = stamps[i]
        if inside:
            best = max(best, stamps[i] - start)
        else:
            start = None
    return best >= dwell - 1e-6


def _report(check: Check, makespan, success: bool, motion: dict | None = None) -> dict:
    valid = not [v for v in check.violations if v["check"] != "task"]
    return {"valid": valid, "success": bool(success and valid), "makespan": makespan,
            "violations": check.violations, "motion": motion}


def main() -> None:
    with open(sys.argv[1]) as f:
        problem = json.load(f)
    with open(sys.argv[2]) as f:
        plan = json.load(f)
    # One JSON line, last on stdout (library logging may print before it).
    print(json.dumps(validate(problem, plan, os.path.dirname(os.path.abspath(sys.argv[1])))))


if __name__ == "__main__":
    main()
