# cuArms

**GPU-Accelerated Conflict-Based Planning for Multi-Arm Manipulation**

cuArms plans coordinated, collision-free motion for several robot arms on the GPU. You
describe what each robot does as a skeleton of actions: grasps, releases, handovers, carries,
and dwells. cuArms finds the motions between those actions on per-arm roadmaps, coordinates
the arms with LaCAM/PIBT search over GPU collision tables, and keeps improving the plan
(makespan, completion times, path length) until your deadline.

<p align="center">
  <img src="docs/media/tabletop_pack4.gif" width="45%" alt="Two Frankas pack four cubes onto a platform">
  <img src="docs/media/roboballet_4r10t.gif" width="45%" alt="Four weld-tool Pandas reach ten weld targets">
</p>

## Results

The applications plan the paper's benchmark instances with the paper's budgets, on one NVIDIA RTX
PRO 6000 Blackwell (medians per object count; the planning time includes every skeleton tried
and its refinement):

| Benchmark | Instances | Time to first plan | Final makespan | Planning time |
|---|---|---|---|---|
| Tabletop pack (2 arms) | 2, 3, 4, 6, 8 cubes × 5 seeds | 0.4 to 2.1 s | 3.4 to 14.3 s | 37 to 71 s |
| Tabletop unpack (2 arms) | 2, 3, 4, 6, 8 cubes × 5 seeds | 0.6 to 1.6 s | 3.3 to 13.3 s | 23 to 49 s |
| Tabletop stack (2 arms) | 2, 3, 4 cubes × 5 seeds | 0.4 to 1.0 s | 4.8 to 7.3 s | 4 to 11 s |
| Tabletop hold | 2, 3, 4 arms × 5 seeds | 0.3 to 1.0 s | 2.1 to 2.6 s | 1 to 2 s |
| RoboBallet, 4 arms × 10 targets | 10 episodes × 3 seeds | 0.2 s | 5.8 s | 39 s |
| RoboBallet, 4 arms × 40 targets | 10 episodes × 2 seeds | 0.6 s | 17.2 s | 114 s |
| RoboBallet, 8 arms × 40 targets | 10 episodes | 1.0 s | 14.5 to 16.4 s | 113 to 119 s |

An independent validator (`applications/validate.py`) checks every plan; all 140 plans above are
valid and complete their tasks. Refinement runs for a fixed time, so the final makespans vary
from run to run (most on 8 arms; its range is over four runs). The tabletop skeletons come from
the application's own sampler (`tabletop_sampler.py`); the paper's tabletop experiments used
ScheduleStream as the task planner.

## Installation

Requirements: Linux, an NVIDIA GPU, Python 3.11 or newer, git, and a C compiler (cuArms
builds one Cython extension at install time).

With [uv](https://docs.astral.sh/uv/) (recommended), pick the CUDA version your driver
supports:

```bash
git clone -b dev https://gitlab-master.nvidia.com/srl/cuarms.git && cd cuarms   # NVIDIA-internal for now
uv sync --extra cu13 --extra render     # or --extra cu12; render: images and videos
source .venv/bin/activate
```

uv installs cuRobo from the revision pinned in `pyproject.toml`, and torch from PyTorch's
index for that CUDA version. With pip, install torch for your CUDA version and cuRobo first
(pip does not read uv's pinned sources):

```bash
pip install "nvidia-curobo[cu13] @ git+https://github.com/NVlabs/curobo.git@a35a708ecfbb26eb9ab2d7ef22c65919c4fae4a9"
pip install ".[render]"
```

Or build the container, which holds everything (CUDA 12; add `--build-arg CUDA=cu13` for
CUDA 13):

```bash
docker build -t cuarms .
docker run --gpus all --rm cuarms python applications/roboballet.py --headless
```

Rendering uses OpenGL through EGL (or a display) and GLU: on Ubuntu, `apt install libegl1
libgl1 libglu1-mesa`. It writes GIFs as installed. Other video formats need a video backend for
imageio, which cuArms neither ships nor requires: install one whose codecs your license allows.

## Getting started

Run the paper's benchmarks, each with its task planner and data; each plans, validates, and
then plays the best plan in a window (`--headless`: no window, `-v`: a GIF):

```bash
cd applications
python roboballet.py --num-arms 4 --targets 10 --episode 0 --seed 0   # four weld-tool Pandas, ten targets
python tabletop.py -t pack -n 2 -s 0                                  # two Frankas pack cubes
```

Each prints one line per skeleton (its first plan, the refined plan, the best so far), a time
breakdown, and the result (makespan, cost, the validator's verdict); see
[applications/README.md](applications/README.md). To look at a saved plan again:

```bash
python -m cuarms.api.render problem.json plan.json --out plan.gif   # or --show for a window
```

## Your own robot and task

`applications/pick_and_place.py` is the whole workflow on one page: a scene (robots, obstacles,
objects), actions built with the geometry tools (IK, Cartesian paths, collision checks), a
skeleton that orders them, `Planner.solve`, and the validator.

- [docs/api.md](docs/api.md): how to use cuArms (scenes, actions and skeletons, handovers and
  carries, costs, geometry, rendering, validation), then every public name
- [docs/architecture.md](docs/architecture.md): the paper's algorithm, mapped onto the code
- [skills/planning-with-cuarms](skills/planning-with-cuarms/SKILL.md): the workflow as an
  Agent Skill for coding agents

A robot is `"franka"`, a cuRobo robot config, or a URDF. Bake a URDF once to choose its tool
frame and review its collision spheres:
`python -m cuarms.api.robots arm.urdf --tool-frame tool0 --out arm.yml`.

## Applications

| Script (in `applications/`) | Task | Task planner and data |
|---|---|---|
| `roboballet.py` | 4 or 8 weld-tool Pandas reach 10 or 40 weld targets | `roboballet_assignment.py`, `roboballet_data/` |
| `tabletop.py` | Frankas hold, stack, pack, or unpack cubes (the paper's instances) | `tabletop_sampler.py`, `tabletop_data/` |
| `pick_and_place.py` | Two Frankas each move a cube: the API on one page | built in code |

## Tests

```bash
uv sync --extra cu13 --extra render --extra test
pytest -m "not slow"   # unit tests (most need a GPU)
pytest                 # plus real-scene checks (minutes)
```

## Contributions

This project is currently not accepting contributions.

## License

cuArms is released under the [NVIDIA License, 22 March 2022](https://developer.download.nvidia.com/licenses/NVIDIA-OneWay-Noncommercial-License-22Mar2022.pdf); see [LICENSE](LICENSE). Every source
file carries an `SPDX-License-Identifier` line. The RoboBallet example's robot model, scenes,
and task sets derive from RoboBallet (Google LLC, CC-BY-4.0), franka_ros, and VAMP; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{huang2026cuarms,
  title={cuArms: GPU-Accelerated Conflict-Based Planning for Multi-Arm Manipulation},
  author={Huang, Philip and Ramos, Fabio and Li, Jiaoyang and Garrett, Caelan and Johannsmeier, Lars},
  year={2026}
}
```
