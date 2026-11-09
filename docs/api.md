# cuArms API

cuArms plans coordinated, collision-free motion for several robot arms. You describe
**what** each robot does as a skeleton of actions; cuArms finds the motions between the
actions, coordinates the robots in time, and keeps improving the plan until your deadline.

The workflow:

1. **Scene**: the robots, the static obstacles, and the movable objects.
2. **Actions**: for each step a robot takes (a pick, a place, a weld, a handover), one or
   more candidate joint traces, built with the geometry tools, and the step's effect on an
   object.
3. **Skeleton**: the actions in each robot's order, plus orders across robots.
4. **Plan**: `Planner.solve` returns the first plan and then each improvement.
5. **Check and look**: validate the plan independently, and render it.

`applications/pick_and_place.py` is this workflow in one page. [Reference](#reference) lists every
public name; [architecture.md](architecture.md) explains how the planner works, following the
paper.

Contents: Scene, Actions and skeletons (handover and carry), Planning, Geometry helpers,
Seeing the scene and your plan, Problem files, Validation, Reference.

Poses are `(x, y, z, qw, qx, qy, qz)` in the world frame (meters). Joint
configurations are numpy arrays in radians.

```python
import json, time
import numpy as np
import cuarms

problem = json.load(open("problem.json"))
scene = cuarms.Scene.from_dict(problem["scene"])   # robots, obstacles, objects
planner = cuarms.Planner(scene)
geo = planner.geometry                             # FK, IK, paths, collisions
```

## Scene

- `scene.robots`: `Robot(id, model, base, start)`. Each robot starts at `start`
  and, by default, returns there at the end.
- `scene.obstacles`: static shapes: `Box(id, size, pose)`, where `size` is the
  full x, y, z extent, or `Mesh(id, path, pose)`, a mesh file in its own frame.
- `scene.objects`: movable `Box` or `Mesh` shapes, resting at `pose`. A part with
  `feeder=True` is absent until a robot grasps it: it appears in the gripper at
  `pose`. Any object stays wherever it is released.
- `scene.collision`: the collision contract, `Collision(tolerance, resolution, clearance, swept_voxel)`.
  The planner keeps robots (and what they hold) `clearance` (m) apart. The
  validator accepts sphere penetration up to `tolerance` (m) and checks
  motion every `resolution` rad of joint change; `trace_clear` checks at the
  same resolution. The planner checks its own model at its own time step, so
  validate the plan to know it meets the contract.

## Actions and skeletons

An `Action` is one skill grounded on specific robots. It lists one or more
**options**, which are alternative joint traces; cuArms picks one. All options
must have the same effect on objects.

```python
cuarms.Action(
    id="pick_cube1",
    robots=("arm0",),
    options=(cuarms.Option(trace={"arm0": q_trace}, effect_tick=k), ...),  # q_trace: [T, dof]
    effect=cuarms.Grasp("cube1", "arm0", ee_T_obj, duration=0.2),           # or Release(obj, robot)
    min_duration=0.0,   # the action lasts at least this long (s), e.g. a dwell
    paced=False,        # True: reach min_duration by slowing the motion; False: wait at the end
)
```

- An option is one way to execute the action (e.g. one grasp of the object);
  cuArms chooses one option per action. The application's skill sampler makes the
  option traces and checks them against the obstacles, the joint limits, and
  self-collision: keep only traces that pass
  `planner.geometry.trace_clear(robot, trace, held=...)`. cuArms checks each trace
  against the other robots and the resting objects the trace does not touch, and
  it plans and checks every motion between actions.
- If every option of an action starts where every option of the same robot's
  previous action ends, cuArms plans no motion between the two: the robot waits
  there until the action may start. For example, a robot supporting a brick waits
  while another robot inserts onto it, then releases. The other robots plan
  around the waiting robot.

- An action without an effect (a move, a weld) has `effect=None`, and its
  options have no `effect_tick`: `cuarms.Option(trace={"arm0": q_trace})`.
- `Grasp(obj, robot, ee_T_obj, duration)`: at `effect_tick`, the robot takes
  `obj`. `ee_T_obj` is the object's pose in the tool frame, a 7-tuple. The object must be
  resting exactly there (within 5 mm, 0.05 rad); a feeder part's first grasp must
  meet its `pose`.
- `Release(obj, robot, duration)`: at `effect_tick`, the robot lets go. The
  object stays where it is.
- A trace of one row is a single configuration. Use it for "go there and stay
  `min_duration` seconds".
- Without `min_duration`, robots move at their joint velocity limits. To move
  more slowly, set `min_duration` with `paced=True`. This applies to every
  action except the two actions of a handover.

Order: each robot runs its actions in list order, and `before` adds orders
across robots. Two actions on the same object must be ordered by these (for
example, a place by one robot and a later pick by another need a `before`).
An action whose trace passes through where an object rests runs only while the
object is elsewhere; this can make the orders cyclic, which the planner reports.

```python
skeleton = cuarms.Skeleton(
    actions=(...),                 # each robot executes its actions in this order
    before=(("place_a", "pick_b"),),  # optional cross-robot order: first finishes before second starts
    end={"arm0": q},               # optional final configurations (default: start)
)
```

### Handover and carry

**Handover:** one robot gives an object to another in the air.
- Write the giver's action with `Release(obj, giver)` at the tick where it
  holds the object out, followed by its retreat rows.
- Write the receiver's action with `Grasp(obj, receiver, ee_T_obj)`: an
  approach that ends at the grasp, then optionally more rows.
- Tie them with `Skeleton(..., exchanges=(("take_id", "give_id"),))`.
- The receiver's grasp must meet the object where the giver holds it.
- The giver keeps its grip until the receiver has the object. The two hands
  may touch during the exchange.
- Both actions take a single option.
- The receiver's approach must start clear of the giver.

**Carry:** two robots move one object together. Use actions with
`robots=(a, b)`, whose `trace` has one entry per robot.
- **Lift:** the first action has
  `Grasp(obj, a, ee_T_obj_of_a)` at `effect_tick`. Both robots grip at that
  tick; the other robot's grip is inferred from its configuration.
- **Carry:** the following two-robot actions on the same pair (no effect)
  move the object. Each must start exactly where the previous one ended.
- **Set down:** the last action has `Release(obj, a)`.
- Both grips must agree on the object's pose at every tick. Use
  `geo.cartesian_paths` to produce synchronized paths.
- Only the lift and set-down actions may touch the object's supports. Put the
  lift-off in the lift action and the final descent in the set-down action.

## Planning

```python
cost = cuarms.Cost(makespan=1.0, completion=0.0, distance=0.0)   # choose weights for the task's scoring
with planner.solve(skeleton, cost, deadline=time.monotonic() + 10.0) as run:
    for solution in run:          # the first solution, then each improvement
        print(solution.makespan, solution.cost, solution.elapsed)
print(run.status, run.error)      # "converged" | "deadline" | "not_found" | "invalid" | "cancelled"
best = run.best                   # the lowest-cost cuarms.Solution, or None
best.save("plan.json")
```

- `Cost` weights: `makespan` (time until every robot is done), `completion`
  (sum of each robot's finish time), and `distance` (path length). `metric` is
  one of `"joint"`, `"joint-l1"`, `"ee"`, `"ee-position"`, `"ee-rotation"` or `"sphere"`.
  `run.best` is the lowest-cost solution so far. Successive solutions usually
  improve, but not always, and makespan can rise when other cost terms fall.
  "converged" means refinement found no further improvement, not that the plan
  is optimal.
- `deadline` is an absolute `time.monotonic()` value, shared across calls.
  Planning stops when you leave the `with` block.
- `"invalid"`: the skeleton breaks a rule; `run.error` says which action and
  why. Where a robot cannot reach an action from its previous one among the
  objects resting then, the planner first grows that robot's roadmap there
  (RRT-Connect clear of those objects); `run.dead_ends` lists the steps it could
  not connect, each a `DeadEnd(robot, action, after)` (`action` None: the
  robot's final configuration; `after` None: its start).
  `"not_found"`: no plan was found before the deadline. Try more time, a
  different skeleton, or different options.
- `Planner` reuses its roadmaps across `solve` calls in the same scene, so
  trying several skeletons is cheap. `planner.reset()` starts a new task in the
  same scene: it drops what earlier skeletons added and keeps the world and the
  sampled roadmaps. `planner.reset(scene, seed=...)` moves to another scene of
  the same cell (same robots on the same bases, obstacles, and collision; other
  starts or objects) and keeps each robot's worlds and solvers; new starts also
  keep the sampled roadmaps. `planner.prepare()` builds them up front.
- `Planner(scene, seed=0, roadmap_nodes=1024)`: `seed` draws a different
  random roadmap, so a skeleton that fails or plans poorly with one seed may do
  better with another; `roadmap_nodes` is the number of roadmap samples per
  robot (more find better paths in cluttered scenes but build more slowly and
  use more GPU memory). Each `Planner` builds its own roadmaps.
- `Solution` fields: `times [T]`, `paths {robot: [T, dof]}`, `events`
  (grasps and releases with times), `completed_at {action id: time}`,
  `chosen_option`, `makespan`, `cost` and its terms `completion` (the sum of the
  robots' finish times) and `distance` (the summed path length under `metric`),
  and `elapsed` (seconds since `solve`).

## Geometry helpers (`planner.geometry`)

```python
tool, spheres = geo.fk("arm0", q)                  # tool poses [N, 7], collision spheres [N, S, 4]
low, high, velocity = geo.limits("arm0")           # joint position and velocity limits [dof]
qs = geo.ik("arm0", pose, n=8, others={"arm1": q1}, resting=None, held=None, ignore=("cube1",))
path = geo.cartesian_path("arm0", q0, [pose_a, pose_b])   # straight tool motion, [T, dof] or None
paths = geo.cartesian_paths({"arm0": q0, "arm1": q1}, {"arm0": [...], "arm1": [...]})  # synchronized, for carries
hit = geo.collides({"arm0": q, "arm1": q1}, resting=None, held={"cube1": ("arm0", ee_T_obj)}, ignore=())
ok = geo.trace_clear("arm0", trace, held=("cube1", ee_T_obj))  # limits, self-collision, obstacles, between rows too
geo.object_spheres("cube1", pose)                  # [S, 4]
gap = geo.clearance("arm0", qs, spheres, held=None)  # [N]: least distance to world spheres [S, 4]
```

- `ik` returns a list of collision-free configurations within 1 mm and
  0.01 rad (empty if none is found).
- `trace_clear` checks a trace against joint limits, self-collision and the
  static obstacles at every `scene.collision.resolution` step between rows, as
  finely as the final validation. `collides` checks configurations against the obstacles, the
  other robots and the objects: one `[dof]` per robot, or rows `[N, dof]` that the robots given
  rows take together (it returns whether any row collides; it does not check between rows).
- `resting` maps object id to pose; the default is every object at its initial
  pose, except feeder parts (not supplied yet). `held` maps object id to `(robot, ee_T_obj)`. `ignore` lists objects
  whose contact is intended, such as the object being grasped.
- Robots not listed in `collides` stay at their start configuration. Static
  obstacles are always checked.
- You may also use numpy, scipy, torch and curobo directly.

## Seeing the scene and your plan

```python
from PIL import Image
from cuarms.api.render import Camera, Renderer

renderer = Renderer(scene)                       # build once (a few seconds)
image = renderer.image(solution, t=1.5)          # [H, W, 3] uint8, camera "iso"
image = renderer.image(solution, t=1.5, camera=["front", "top"])   # views side by side
image = renderer.image(camera=Camera(eye=(1.2, -0.8, 1.0), target=(0.5, 0.0, 0.3), fov=30))
renderer.video(solution, "plan.gif", camera="front", speed=0.5)
Image.fromarray(image).save("view.png")
```

- The plan is a `Solution`, its saved JSON, or `None` for the start
  configurations.
- Cameras are presets framing the whole scene (`"front"`, `"back"`, `"left"`,
  `"right"`, `"top"`, `"iso"`), or `Camera(eye, target, up, fov)` in world
  coordinates. `renderer.camera("front")` returns a preset as a `Camera` you
  can move closer.
- Robots have one color each, also used for their label and tool path (faint
  for the whole plan, solid up to `t`). `markers=[point or pose, ...]` draws red
  dots, and a pose's axes (a `Marker(at, until)` from `cuarms.api.render`
  vanishes at `until`), and `highlight=[shape id, ...]` tints shapes green.
- `spheres=True` (`Renderer(scene, spheres=True)`) draws the robots' collision
  spheres, which are what the planner and the validator check, instead of their
  meshes; `collision_overlay=True` draws them translucent over the meshes.

From the shell:
```
python -m cuarms.api.render problem.json [plan.json] --out view.png \
    [--t 1.5] [--camera iso,top] [--eye X Y Z --target X Y Z] [--spheres]
python -m cuarms.api.render problem.json plan.json --out plan.gif [--speed 0.5]
python -m cuarms.api.render problem.json plan.json --show   # a window, looping
```
The shell command marks the task's targets and goals; a weld target vanishes once the plan has
held a tool on it for its dwell (`renderer.annotations(problem, plan)` gives these markers).

## Problem files

A problem file, `problem.json`, holds a scene and a task:
`{"scene": scene.to_dict(), "task": {...}}`. The validator and the render command read it, and
the applications write one per trial with `--out`. The task says what success means; the planner
never reads it, since it plans skeletons. The task kinds:

- `{"kind": "place", "goals": {obj: {"on": surface}}}`: each object ends resting on a
  surface; or `{obj: {"at": pose, "tolerance": [m, rad]}}`: at a pose.
- `{"kind": "hold", "goals": {obj: {"held_by": robot}}}`: each object ends held by its robot.
- `{"kind": "weld", "targets": [{"pose": pose, "dwell": s}, ...], "tolerance": [m, rad]}`:
  some robot's tool reaches each target and stays `dwell` seconds.
- `{"kind": "sequence", ...}`: joint-space goals reached in a given order (multi-goal
  benchmarks); see `validate.py`.
- `{"kind": "instruction", "text": ...}`: free-form; only validity is checked.

## Validation

`applications/validate.py` checks a plan independently of the planner, from the scene, the
task, and the trajectories alone. It is a standalone script, not part of the installed
package: run `python validate.py problem.json plan.json`, or, with `applications/` on `sys.path`,
call `validate(problem, solution.to_dict())`. It checks:
- joint and velocity limits;
- collisions, including held and resting objects;
- grasps, releases and supports;
- the task goal.

The last line it prints is a JSON report: `valid`, `success`, `makespan`,
`violations`, and `motion`. `motion` describes the motion without scoring it:
- `min_clearance`: the closest two robots come (m);
- per robot: `joint_path` (rad), `tool_path` (m), `cartesian_ratio` (tool path
  over straight-line distance between stops and grasps; 1 is straight),
  `max_joint_speed` (rad/s), and `behind_base` (the fraction of the plan the tool
  spends behind the robot's base).

## Reference

Every public name, grouped by module. All are importable from `cuarms` (e.g. `cuarms.Planner`),
except the rendering and robot-model helpers in `cuarms.api.render` and `cuarms.api.robots`;
the docstrings in `src/cuarms/api/` have the full contracts.

### Scenes (`cuarms.api.scene`)

A scene is plain data: what exists, where, and the collision contract. It round-trips through
JSON, so problems can be saved, shared, and loaded by another process.

| Name | Purpose |
|---|---|
| `Robot(id, model, base, start)` | One arm: its model (`"franka"`, a cuRobo config, or a URDF path), base pose, and start configuration. |
| `Box(id, size, pose, feeder=False, color=None)` | A box with full extents `size`; `color` is its sRGB (r, g, b) in [0, 1] for rendering. |
| `Mesh(id, path, pose, feeder=False, color=None)` | A mesh file in its own frame. |
| `Collision(tolerance, resolution, clearance, swept_voxel)` | The contract: the planner keeps robots `clearance` apart; the validator tolerates `tolerance` of penetration and checks every `resolution` rad. |
| `Scene(robots, obstacles=(), objects=(), collision=Collision())` | Obstacles never move; objects can be grasped. A `feeder` object is absent until its first grasp. |
| `Scene.to_dict()`, `Scene.from_dict(data, root=None)` | JSON form; relative paths resolve against `root`. |
| `Scene.exported(directory)` | A copy whose robot models and meshes live under `directory`, for a self-contained problem folder. |

### Skeletons (`cuarms.api.skeleton`)

A skeleton says *what* happens: each robot's actions in order, the options for each, and how
actions of different robots are ordered. cuArms decides *how*: the motions between actions,
which option each uses, and the timing.

| Name | Purpose |
|---|---|
| `Option(trace, effect_tick=None)` | One way to do an action: a joint trace `[T, dof]` per robot, and the row where its effect happens. |
| `Grasp(obj, robot, ee_T_obj, duration=0.0)` | At `effect_tick`, `robot` takes `obj`; `ee_T_obj` is the object's pose in the tool frame. |
| `Release(obj, robot, duration=0.0)` | At `effect_tick`, `robot` lets go; the object stays where it is. |
| `Action(id, robots, options, effect=None, min_duration=0.0, paced=False, due=inf)` | One step on one robot (or two, for a carry). `min_duration` makes it last at least that long (a dwell, or a slower move with `paced=True`); `due` is a scheduling hint. |
| `Skeleton(actions, before=(), exchanges=(), end={})` | `before` orders actions across robots; `exchanges` ties a handover's take and release; `end` sets final configurations (default: start). |
| `Cost(makespan=1.0, completion=1.0, distance=0.1, metric="joint")` | The objective's weights: total time, the sum of each robot's finish time, and path length under `metric`. |
| `Skeleton.to_dict()` / `from_dict()` (also on `Action`) | JSON form. |
| `DeadEnd(robot, action, after)` | A step no roadmap path covers (in `run.dead_ends`): `robot` cannot reach `action` (None: its final configuration) from the end of `after` (None: its start). |

### Planning (`cuarms.api.planner`, `cuarms.api.solution`)

| Name | Purpose |
|---|---|
| `Planner(scene, *, roadmap_nodes=1024, seed=0, config=None)` | Plans skeletons in one scene. Its roadmaps are shared by every skeleton it solves; `seed` draws another roadmap. |
| `planner.solve(skeleton, cost=Cost(), *, deadline, refine_seconds=None) -> Run` | Search for a first plan, then refine until `deadline` (absolute, `time.monotonic()`), or for `refine_seconds` after the first plan. |
| `Run` | Iterate it for each plan in turn (use it as a context manager; leaving the block stops planning). `run.best` is the cheapest so far; `run.status` is `"converged"`, `"deadline"`, `"not_found"`, `"invalid"`, or `"cancelled"` (left early); `run.error` explains an invalid skeleton, and `run.dead_ends` lists its unreachable steps (`DeadEnd`). |
| `planner.prepare()` | Build the per-robot worlds, solvers, and roadmaps now, so no timed solve pays for them. Optional. |
| `planner.reset(scene=None, *, seed=None)` | Start a new task: drop what earlier skeletons added. With `scene`, move to another scene of the same cell (same robots on the same bases, obstacles, and collision; other starts or objects), keeping what is built. |
| `planner.geometry` | The `Geometry` of this scene, sharing the planner's worlds. |
| `Solution` | A timed plan: `times [T]`, `paths {robot: [T, dof]}`, `events` (grasps and releases), `completed_at`, `chosen_option`, `makespan`, `cost` (with its terms `completion` and `distance`), `elapsed`. `save(path)`, `load(path)`, `to_dict()`. |

### Geometry (`cuarms.api.geometry`)

Tools for writing actions: where a robot's tool is, how to reach a pose, and what collides.
`Geometry(scene)` works on its own; `planner.geometry` shares the planner's worlds.

| Method | Purpose |
|---|---|
| `fk(robot, q)` | Tool poses `[N, 7]` and collision spheres `[N, S, 4]`. |
| `limits(robot)` | Joint position limits and velocity limits. |
| `ik(robot, pose, n=8, *, others, resting, held, ignore)` | Up to `n` collision-free configurations reaching `pose` within 1 mm and 0.01 rad. |
| `cartesian_path(robot, q0, poses)` | A joint path moving the tool in straight lines through `poses`, or `None`. A batch of starts `[B, dof]` gives one path per start, through the same `poses` `[n, 7]` or through its own `[B, n, 7]`. |
| `cartesian_paths(starts, poses)` | Time-synchronized paths for several robots (a carry). |
| `trace_clear(robot, trace, *, held)` | Whether a trace stays within limits and clear of itself and the obstacles, with the object it carries (`held`: (obj, ee_T_obj)) clear of the obstacles too, checked as finely as the validator. |
| `collides(configs, *, resting, held, ignore, tolerance)` | Whether robots at `configs` (`[dof]` each, or `[N, dof]` rows taken together) hit obstacles, each other, or objects (held ones included), deeper than `tolerance` (default 0). |
| `object_spheres(obj, pose)` | An object's collision spheres at `pose`. |
| `clearance(robot, q, spheres, *, held)` | Least surface distance per configuration `[N]` from the robot (and the object it carries) to world spheres `[S, 4]`; negative is penetration. |

### Rendering (`cuarms.api.render`)

Needs the `render` extra. Draws the scene with trimesh's viewer: robot meshes (or, with
`spheres=True`, the collision spheres the planner checks), objects in distinct colors, and
optionally each robot's tool path.

| Name | Purpose |
|---|---|
| `Renderer(scene, *, spheres=False, collision_overlay=False)` | Build once per scene. |
| `renderer.image(plan=None, t=0.0, camera="iso", size=(640, 480), *, markers, highlight, trace=True)` | An image `[H, W, 3]` at time `t`; a list of cameras tiles the views. |
| `renderer.video(plan, path, camera="iso", ...)` | A GIF (other formats need an imageio video backend). |
| `renderer.show(plan=None, *, camera="iso", speed=1.0)` | A window that loops the plan (drag to orbit, scroll to zoom); needs a display. |
| `renderer.annotations(problem, plan=None)` | The task's markers and highlighted shapes, as the shell command draws them. |
| `renderer.camera(name)`, `Camera(eye, target, up, fov)` | Presets `"front"`, `"back"`, `"left"`, `"right"`, `"top"`, `"iso"`, or any camera in world coordinates. |

`plan` is a `Solution`, its saved JSON, or `None` for the start configurations.

### Robot models (`cuarms.api.robots`)

A `Robot.model` is `"franka"`, a cuRobo robot config (`.yml`, `.yaml`, `.json`), or a URDF. A
URDF alone gets collision spheres fitted by cuRobo and its last link as the tool frame; bake a
config to choose the tool frame and review the spheres.

| Function | Purpose |
|---|---|
| `load(model)` | The single-arm cuRobo config a model names. |
| `build_config(urdf, out, tool_frame=None)` | Fit spheres to a URDF and save the config. |
| `export_model(model, directory, name)` | Copy a model, with its URDF and meshes, under `directory`. |

### Command-line tools

```bash
python -m cuarms.api.robots arm.urdf --tool-frame tool0 --out arm.yml   # bake a robot model
python -m cuarms.api.render problem.json [plan.json] --out view.png     # an image (--camera, --t, --spheres)
python -m cuarms.api.render problem.json plan.json --out plan.gif       # a video (--speed, --no-trace)
python -m cuarms.api.render problem.json plan.json --show               # an interactive window
python applications/validate.py problem.json plan.json                      # check a plan
```
