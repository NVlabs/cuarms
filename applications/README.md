# cuArms applications

The paper's benchmarks, each with its task planner and data, and a one-page pick-and-place.
Each application builds its scenes, gets skeletons from its task planner, plans them on one
cuArms planner, checks the best plan with `validate.py`, an independent validator (joint
limits, collisions with held and resting objects, grasp, release, and support consistency,
the task goal), and then plays it in a window (`--headless`: no window; `-v`: a GIF). Run them
from this directory.

| Script | Task | Task planner | Data |
|---|---|---|---|
| `roboballet.py` | 4 or 8 weld-tool Pandas reach 10 or 40 weld targets | `roboballet_assignment.py` | `roboballet_data/`: cells, targets, IK; `models/` |
| `tabletop.py` | Frankas hold, stack, pack, or unpack 2-8 cubes | `tabletop_sampler.py` | `tabletop_data/`: the paper's instances |
| `pick_and_place.py` | Two Frankas each move a cube: the API on one page | the actions built in the script | none |

```bash
python roboballet.py --num-arms 4 --targets 10 --episode 0 --seed 0            # plan, then a window
python roboballet.py --num-arms 8 --targets 40 --episode 0 1 --headless -v --out results/rb8
python tabletop.py -t stack -n 2 3 4 -s 0 1 2 --headless --out results/stack
python pick_and_place.py --gif plan.gif
python validate.py problem.json plan.json   # a saved scene and task, and a saved plan
```

A trial prints one `skeleton)` line per skeleton (its first plan, the refined plan, the best
so far), a `time)` line (sampling skeletons, roadmaps, search, refinement, scheduling), and a
`result)` line (makespan, cost and its terms, the validator's verdict); several trials end with
a `summary)` of medians. For example:

```
skeleton) #0 1/16 schedule=a0[9,2];a1[0,6];a2[5,8,1];a3[3,7,4] | first mk=8.646 cost=47.712 (dt=0.34s) | solved mk=5.885 soc=20.478 sod=60.226 cost=32.386 | BEST #0 (dt=2.44s)
skeleton) #1 2/16 changed=a0[2,6];a1[9,0] | first mk=8.646 cost=48.065 (dt=0.16s) | solved mk=5.795 soc=21.188 sod=69.698 cost=33.953 | best=#0 cost=32.386 (dt=2.98s)
...
time) skeletons=0.00s roadmaps=0.38s search=0.21s refinement=6.77s scheduling=1.57s other=1.70s total=10.63s
result) solved episode=0 seed=0 makespan=5.551s cost=31.969 soc=20.044s sod=63.739 reached=10/10 skeletons=4/4 selected=#3 planning=10.630s
```

`mk` is the makespan, `soc` the sum of the robots' finish times, `sod` the summed path length
(`roboballet.py`: of the collision spheres), and `cost` their weighted sum. `--out DIR` writes
`rows.jsonl` and each trial's `problem.json` and best `plan.json`.

- `skeleton_search.py` is the applications' common trial: plan each skeleton (search, then a
  fixed refinement time, as in the paper) on one planner whose roadmaps every skeleton shares,
  keep the cheapest plan, and validate it.
- Both take every planner setting as a flag; `--help` shows the paper's values (10 s search
  per skeleton, refinement 2 s or 6 s (RoboBallet) and 2 s for pack, 1 s otherwise (tabletop),
  `--k-top`, `--roadmap-nodes`, `--refine-algo`, ...). The RoboBallet window and video draw each
  weld target as a frame that vanishes once welded, and the robots' collision spheres
  translucent (`--no-collision-overlay`).
- The paper's tabletop experiments used ScheduleStream as the task planner;
  `tabletop_sampler.py` replaces it here, on the same instances and budgets.
- The task planners are simple and replaceable: `roboballet_assignment.py` assigns weld
  targets to arms by rounds of Hungarian matching (`--skeleton-pool diverse`: the most
  different schedules first); `tabletop_sampler.py` grasps every cube from above, samples free
  spots on the goal surface, and gives each cube to the capable arm with the fewest cubes so far.
- A skeleton the planner rejects before searching (e.g. cyclic orders) does not count toward
  `--skeletons`; it is logged as `rejected`.
- `models/` holds the RoboBallet weld-tool Panda as a cuRobo config and URDF; scenes name them
  by path.
