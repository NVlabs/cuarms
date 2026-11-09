---
name: planning-with-cuarms
description: Plans coordinated, collision-free motion for several robot arms with cuArms, from a scene and a skeleton of actions (grasps, releases, handovers, carries, dwells) to timed joint trajectories, then validates and renders the plan. Use when writing Python that plans multi-arm manipulation with the cuarms package, adds a robot model (URDF or cuRobo config) or a task, or debugs a cuArms run that is invalid, not found, or slow.
---

# Planning with cuArms

cuArms takes a **skeleton** (what each robot does, in order, with candidate joint traces) and
returns timed trajectories for all robots, improving them until a deadline. You write the
skeleton; cuArms plans the motion between actions, picks among each action's options, and
coordinates the robots in time.

## Quick start

```python
import time
import numpy as np
import cuarms

scene = cuarms.Scene(
    robots=(cuarms.Robot("arm0", "franka", (0, 0, 0, 1, 0, 0, 0), start=(0, -0.785, 0, -2.356, 0, 1.571, 0.785)),),
    obstacles=(cuarms.Box("table", (0.6, 0.6, 0.04), (0.5, 0, -0.02, 1, 0, 0, 0)),),
)
planner = cuarms.Planner(scene)
geo = planner.geometry
q = geo.ik("arm0", (0.5, 0.0, 0.3, 0, 1, 0, 0))[0]           # tool pointing down above the table
reach = cuarms.Action("reach", ("arm0",), (cuarms.Option({"arm0": q[None]}),), min_duration=0.5)
with planner.solve(cuarms.Skeleton((reach,)), cuarms.Cost(), deadline=time.monotonic() + 5) as run:
    for solution in run:
        print(solution.makespan)
run.best.save("plan.json")
```

`applications/pick_and_place.py` is a complete pick-and-place with validation and a GIF.

## Workflow

Copy this checklist and track it:

```
- [ ] 1. Scene: robots (model, base, start), obstacles, movable objects
- [ ] 2. Actions: options from planner.geometry (ik, cartesian_path), filtered by trace_clear
- [ ] 3. Skeleton: each robot's actions in order; `before` across robots; `exchanges` for handovers
- [ ] 4. Solve: iterate run; check run.status and run.error
- [ ] 5. Validate: applications/validate.py; fix and repeat until valid and success
- [ ] 6. Render: look at the plan before trusting it
```

1. **Scene.** Poses are `(x, y, z, qw, qx, qy, qz)`, meters; joints are radians. A robot model
   is `"franka"`, a cuRobo config, or a URDF; bake a URDF once to pick its tool frame:
   `python -m cuarms.api.robots arm.urdf --tool-frame tool0 --out arm.yml`. Check a new model
   before planning: `planner.geometry.fk(robot, q)` gives its tool pose and collision spheres,
   and `python -m cuarms.api.render problem.json --out view.png --spheres` draws them.
2. **Actions.** Offer several options per action (other IK solutions, grasp yaws); cuArms
   chooses. Pass `ignore=(obj,)` to `ik` for the object being grasped and `held=` while
   carrying.
3. **Skeleton.** Each robot runs its actions in list order. To compare skeletons (assignments,
   orders, grasps), solve them on one `Planner`: they share its roadmaps, so each costs
   seconds.
4. **Solve.** `deadline` is absolute (`time.monotonic()`). `run.best` is the cheapest plan.
5. **Validate.** `python applications/validate.py problem.json plan.json` (problem.json:
   `{"scene": scene.to_dict(), "task": {...}}`, see docs/api.md), or, with `applications/` on
   `sys.path`, `validate(problem, run.best.to_dict())`. Read `violations`, fix the skeleton, solve again.
   Only `valid` and `success` count.
6. **Render.** `python -m cuarms.api.render problem.json plan.json --out plan.gif` (or
   `--show` for a window, `--spheres` for the collision model).

## Rules that cause most failures

- `Grasp(obj, robot, ee_T_obj)`: `ee_T_obj` is the object's pose **in the tool frame**, not
  the identity. A tool pointing down is the world rotated 180 degrees about x, so an upright
  object grasped from above has `ee_T_obj = (0, 0, 0, 0, 1, 0, 0)` at the tool center. Compute
  it as `inverse(tool_pose) * object_pose`; the object must rest there within 5 mm.
- A `Release` must leave the object on a support: place it a few millimeters above.
- `effect_tick` is the trace row of the grasp or release; every option of an action has the
  same effect.
- An action whose trace passes through a resting object runs only while that object is
  elsewhere; contradicting orders make the skeleton cyclic, and `run.error` says so.
- `run.status == "invalid"`: the skeleton breaks a rule (`run.error` names the action).
  `"not_found"`: no plan before the deadline; give more time, other options, another skeleton,
  or another roadmap (`Planner(scene, seed=1)`).
- Planning many instances of one cell (same robots and obstacles): keep one `Planner`, call
  `prepare()` once and `reset(scene, seed=...)` per instance.

## Reference

- [docs/api.md](../../docs/api.md): every concept in depth (scenes, actions, handovers and
  carries, costs, geometry, rendering, validation), then every public name.
