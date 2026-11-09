# How cuArms works

This is the paper's method (*cuArms: GPU-Accelerated Conflict-Based Planning for Multi-Arm
Manipulation*, Sections 3 and 4) mapped onto the code. [api.md](api.md) covers using it.

## The problem

A workspace holds robot arms, static obstacles, and movable rigid objects. Robots, grippers,
and held objects are unions of collision spheres. A **mode** fixes where every object is:
resting, held by a robot, or (for a feeder part) not yet supplied. Only manipulation skills
change the mode.

The input is a **schedule skeleton**: the skills each robot performs, their parameters, and a
precedence relation (a total order per robot, plus cross-robot orders). A skill has an entry
and an exit configuration, a minimum duration, the volume it sweeps, and a mode transition.
Between skills, a robot **moves** through free space, holding an object or not.

cuArms returns a **timed plan**: a trajectory for every move and an interval for every move and
skill. It is feasible if robots, held objects, and active skills never collide with the
obstacles or each other, every skill lasts its minimum duration, and every precedence holds.
Robots may wait. The objective is

    J = w_mk * makespan + w_soc * sum of robot completion times + w_sod * sum of path lengths

with path length in joint space, tool space, or swept sphere volume.

| Paper | API | Code |
|---|---|---|
| skeleton Σ | `Skeleton` (`before`, `exchanges`) | `api/_compile.py` turns it into per-robot *stages* |
| skill a_j with parameters x_j | `Action` with `Option`s (a joint trace each; entry = first row, exit = last row) | stage `ops` in `problem.py` |
| minimum duration d_j | `Action.min_duration` | time floors in `retime.py` |
| swept volume B_j | the spheres along the option's trace | `spheres.py`, `table.py` |
| mode transition T_a | `Grasp` / `Release` at `effect_tick` | `api/_modes.py` |
| move | the travel cuArms plans between actions | roadmap edges in `candidates.py` |
| cost J | `Cost(makespan, completion, distance, metric)` | `cost.py`, `distance.py` |

## The algorithm

cuArms splits the problem into three phases (Algorithm 1): per-robot **multi-modal roadmaps**,
**conflict-driven search** over the robots' joint state, and **anytime refinement**. Reusable
single-robot geometry is separated from the interactions between robots, and every phase is
built around batched GPU geometry.

### 1. Multi-modal roadmaps (Sec. 4.1)

| Step | Code |
|---|---|
| A probabilistic roadmap per robot, sampled and certified against the static scene on the GPU, stored on the GPU. Every edge has the same number of ticks, so robots on different edges stay time-aligned. | `roadmap.py`, `roadmap_builder.py`, `static_validity.py` |
| Each robot's collision spheres at every node and edge tick (the sphere pool), computed once. | `spheres.py`, `roadmap_builder.py` |
| A **mode-validity mask** per robot and mode: which nodes and edges stay clear of the objects resting in that mode, and carry a held object clear of the scene. Objects affect a uniform roadmap sparsely, so all modes share one roadmap. | `validity.py`, `api/_modes.py` |
| Skill nodes and edges: each option's entry and exit configurations become nodes, joined by an edge that performs the skill and its mode transition. Durations round up to whole edge intervals. | `roadmap.py` (required nodes and repair), `candidates.py` |
| Heuristic cost-to-go per node and stage: backward Dijkstra from the stage's targets on the base roadmap, plus a bound on the remaining skills and travel; a separate cost to a yield node for robots blocked by precedence. | `heuristic.py`, `lacam.py` (`_yield_cost`) |

### 2. GPU-accelerated conflict-driven search (Sec. 4.2)

cuArms extends LaCAM, a lazy depth-first search whose successors come from PIBT, one round of
priority-inheritance conflict resolution.

| Step | Code |
|---|---|
| A search node is the joint state: every robot's roadmap node and current action (stage). The joint state fixes the mode and which actions the skeleton allows next. | `lacam.py` |
| A constraint queue per node forces some robots' choices, so LaCAM revisits a node to try other successors without enumerating every combination. | `lacam.py` (`constraint_tree`, `_extend_constraints`) |
| Each robot expands a ranked list of candidates for the round: roadmap moves, waits, and skills whose robots are all at their entry nodes and unblocked. Skills rank first, then low cost-to-go. | `candidates.py` (`rank_advancing_first`, `select_candidates`) |
| **The key change from LaCAM:** every pair of candidates of different robots is checked for collision up front, in one GPU batch, before PIBT runs. Moves compare tick by tick; skills compare as their swept volume. | `table.py`, `overlap.py` (Triton kernel) |
| PIBT then resolves conflicts by priority inheritance and backtracking, reading only the Boolean conflict table: no geometry, no GPU launches, no synchronization. Robots sharing a skill (a carry or handover) commit together. | `pibt.py`, `_pibt_native.pyx` |
| The search ends when every robot has finished its stages; the path becomes a timed plan. | `segments.py`, `retime.py` |

### 3. Anytime refinement (Sec. 4.3)

| Step | Code |
|---|---|
| For every move, enumerate straight joint-space shortcuts and batch-check them against the static scene and the objects of their mode. | `refine/moves/shortcut.py` |
| Sample a large batch of shortcut edits from the valid chords: a *path* edit keeps the rest of the robot's timing, and a *prioritized* edit slides the robot's later plan earlier. Certify all of them against the other robots' paths in one GPU batch. | `refine/moves/`, `refine/certify.py` |
| Combine certified edits with disjoint tick spans (the set with the largest summed gain, plus random sets), price each set exactly, and accept one only if it lowers J. | `refine/select.py`, `refine/engine.py` |
| Alternative refiners (Algorithm 3): re-solve with an optimizing LaCAM on a small roadmap built around the plan, or replan one robot against the others. | `refine/rebuild.py`, `refine/sipp_refiner.py` (`RefineConfig.algorithm`) |

### Schedule-then-coordinate (Sec. 5)

A task-level scheduler proposes skeletons and cuArms grounds them. All skeletons solved on one
`Planner` share its roadmaps: a new skeleton adds only its own skill nodes, edges connecting each
robot's consecutive skill nodes where the straight path between them is clear of the obstacles
(each mode's mask then checks them against that mode's objects), and the masks of any new
modes (`skeletons.py`, `api/_problems.py`). `Planner.reset(scene)` moves to another scene of the same cell (other starts or
objects) and keeps the worlds and solvers.

## Beyond the paper's pseudocode

- **Compile and preflight** (`api/_compile.py`, `preflight.py`). Inconsistent skeletons (a grasp
  where no object rests, a release without support, cyclic orders, unreachable actions) fail
  before search with an error naming the action.
- **Rounds and ticks** (`candidates.py`, `segments.py`). One search step is a round of a fixed
  number of ticks; a robot fills it with edges, waits, and skills.
- **Retiming** (`retime.py`). Each tick lasts as long as the slowest robot's motion needs at
  its velocity limits; ticks where everyone is still cost nothing.
- **Temporal plan graph** (`tpg/`, `postprocess.py`). Keeps each robot's path and the order in
  which robots pass through shared space, and starts every step as early as that order allows.
- **Anytime API** (`api/planner.py`). `Run` yields the first plan, then each improvement, until
  the deadline or convergence.

## Configuration, profiling, tests

`config.Config` holds every setting and is passed explicitly. `api/planner.py:canonical_config`
is the preset each `Planner` uses: 1024 roadmap nodes per arm, 20 neighbors, `k_top=20`
candidates per robot and round, the shortcut refiner, and TPG scheduling. Examples that
reproduce a paper setting pass it explicitly (`applications/tabletop.py`: 512 nodes).
`cuarms.profiling.phase_report()` gives wall time per phase.

```bash
pytest -m "not slow"   # unit tests (most need a GPU); tests/toy.py builds problems without cuRobo
pytest                 # plus real-scene checks (minutes)
```
