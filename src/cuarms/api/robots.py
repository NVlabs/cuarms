# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Robot models: load what a scene's `Robot.model` names as one single-arm cuRobo config.

A model is "franka" (cuRobo's packaged Panda), a path to a cuRobo robot config (.yml, .yaml,
or .json), or a path to a URDF. A config names the URDF, the tool frame, and the collision
spheres the planner checks; a URDF alone gets spheres fitted by cuRobo's RobotBuilder (cached
on disk) and its last link as the tool frame. To choose the tool frame or review the spheres,
bake the URDF into a config once and use that:

    python -m cuarms.api.robots my_arm.urdf --tool-frame tool0 --out my_arm.yml

A config's `urdf_path` is absolute, relative to the config file, or relative to cuRobo's
assets (as in cuRobo's own configs). A URDF's mesh paths are absolute, relative to the URDF,
or start with `${CUROBO_ASSETS}/` for meshes that ship with cuRobo.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path

FRANKA = "franka"
CONFIG_SUFFIXES = (".yml", ".yaml", ".json")
CUROBO_ASSETS = "${CUROBO_ASSETS}"


def franka() -> dict:
    """cuRobo's Franka Panda with a `tool_link` frame (`ee_link` yawed -90 degrees) and
    collision-sphere slots for an attached object."""
    from curobo._src.util_file import get_robot_configs_path, join_path, load_yaml
    from curobo.content import get_assets_path

    from cuarms.world.objects import SphereConfig
    from cuarms.world.poses import create_pose, to_matrix
    from cuarms.world.urdf import load_robot_yourdf

    config = load_yaml(join_path(get_robot_configs_path(), "franka.yml"))
    kinematics = config["robot_cfg"]["kinematics"]
    slots = kinematics.setdefault("extra_collision_spheres", {})
    slots["attached_object"] = max(slots.get("attached_object", 0), SphereConfig().num_spheres)
    yourdf = load_robot_yourdf(join_path(str(get_assets_path()), kinematics["urdf_path"]), load_meshes=False)
    yourdf.add_frame("tool_link", parent="ee_link", pose=to_matrix(create_pose(yaw=-math.pi / 2)))
    kinematics["urdf_path"] = yourdf.export()
    kinematics["tool_frames"] = ["tool_link"]
    return config


def load(model: str) -> dict:
    """The cuRobo config `model` names ("franka", or a config or URDF path)."""
    if model == FRANKA:
        return franka()
    path = Path(model).expanduser().resolve()
    if path.suffix == ".urdf":
        path = _cached_config(path)
    elif path.suffix not in CONFIG_SUFFIXES:
        raise ValueError(f"robot model {model!r}: expected {FRANKA!r}, a cuRobo config "
                         f"({', '.join(CONFIG_SUFFIXES)}), or a URDF")
    if not path.is_file():
        raise FileNotFoundError(f"robot model {model!r}: no file at {path}")
    return read_config(path)


def read_config(path: Path) -> dict:
    """A cuRobo robot config file as cuRobo's `robot_cfg` layout, its URDF made loadable."""
    from curobo.content import get_assets_path

    if path.suffix == ".json":
        data = json.loads(path.read_text())
    else:
        from curobo._src.util_file import load_yaml

        data = load_yaml(str(path))
    config = data if "robot_cfg" in data else {"robot_cfg": data}  # RobotBuilder saves `kinematics` alone
    kinematics = config["robot_cfg"]["kinematics"]
    urdf = Path(os.path.expanduser(kinematics["urdf_path"]))
    if not urdf.is_absolute():
        beside = path.parent / urdf
        urdf = beside if beside.is_file() else Path(get_assets_path()) / urdf
    kinematics["urdf_path"] = resolved_urdf(urdf)
    return config


def resolved_urdf(urdf: Path) -> str:
    """`urdf` with every mesh path absolute, written once to a cache file; its path."""
    from curobo.content import get_assets_path

    text = urdf.read_text()

    def absolute(match: re.Match) -> str:
        name = match.group(1).replace(CUROBO_ASSETS, str(get_assets_path()))
        if "://" not in name and not os.path.isabs(name):
            name = str((urdf.parent / name).resolve())
        return f'filename="{name}"'

    return str(_cache_file(re.sub(r'filename="([^"]+)"', absolute, text), urdf.stem, ".urdf"))


def _cached_config(urdf: Path, tool_frame: str | None = None) -> Path:
    """The config RobotBuilder fits for `urdf`, built on first use and cached by content."""
    key = hashlib.sha256(urdf.read_bytes() + str(tool_frame).encode()).hexdigest()[:16]
    path = _cache_dir() / f"{urdf.stem}-{key}.yml"
    if not path.is_file():
        build_config(urdf, path, tool_frame)
    return path


def build_config(urdf: Path, out: Path, tool_frame: str | None = None) -> None:
    """Fit collision spheres and a self-collision matrix to `urdf` with cuRobo's RobotBuilder
    and save the config to `out` (its `urdf_path` relative to `out` when it can be)."""
    from curobo._src.util_file import load_yaml, write_yaml
    from curobo.robot_builder import RobotBuilder

    urdf, out = urdf.resolve(), out.resolve()
    builder = RobotBuilder(str(urdf), asset_path=str(urdf.parent),
                           tool_frames=[tool_frame] if tool_frame else None)
    builder.fit_collision_spheres()
    builder.compute_collision_matrix()
    builder.save(builder.build(), str(out))
    data = load_yaml(str(out))
    data["kinematics"]["urdf_path"] = os.path.relpath(urdf, out.parent)
    data["kinematics"]["asset_root_path"] = ""  # mesh paths resolve against the URDF (read_config)
    write_yaml(data, str(out))


def _cache_dir() -> Path:
    folder = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "cuarms" / "robots"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def _cache_file(text: str, stem: str, suffix: str) -> Path:
    """`text` in a content-addressed file under the temp directory (written atomically once)."""
    folder = Path(tempfile.gettempdir()) / "cuarms_robots"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stem}-{hashlib.sha256(text.encode()).hexdigest()[:12]}{suffix}"
    if not path.exists():
        handle, partial = tempfile.mkstemp(dir=folder, suffix=suffix)
        with os.fdopen(handle, "w") as f:
            f.write(text)
        os.replace(partial, path)
    return path


def save_config(config: dict, name: str = "robot") -> str:
    """Save a cuRobo robot config built in code (`robot_cfg` layout) to a content-addressed
    file and return its path, for `Robot.model`."""
    from curobo._src.util_file import write_yaml

    text = json.dumps(config, sort_keys=True)
    path = _cache_dir() / f"{name}-{hashlib.sha256(text.encode()).hexdigest()[:12]}.yml"
    if not path.is_file():
        write_yaml(json.loads(text), str(path))
    return str(path)


def export_model(model: str, directory: Path, name: str) -> str:
    """Copy `model`'s config, URDF, and the meshes the URDF references (not cuRobo's own) into
    `directory`/models/`name`/, with relative paths; the new config's path relative to `directory`."""
    from curobo._src.util_file import write_yaml

    if model == FRANKA:
        return model
    source = Path(model).expanduser().resolve()
    if source.suffix == ".urdf":
        source = _cached_config(source)
    config = read_config(source)  # its URDF has absolute mesh paths
    urdf = Path(config["robot_cfg"]["kinematics"]["urdf_path"]).read_text()
    meshes = sorted({m for m in re.findall(r'filename="([^"]+)"', urdf)
                     if os.path.isabs(m) and not m.startswith(str(_curobo_assets()))})
    root = Path(os.path.commonpath([os.path.dirname(m) for m in meshes])) if meshes else None
    target = Path(directory) / "models" / name
    target.mkdir(parents=True, exist_ok=True)
    for mesh in meshes:
        dest = target / "meshes" / Path(mesh).relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        for path in [Path(mesh), *Path(mesh).parent.glob("*.mtl")]:  # an .obj's materials
            shutil.copyfile(path, dest.parent / path.name)
        urdf = urdf.replace(f'filename="{mesh}"', f'filename="meshes/{Path(mesh).relative_to(root)}"')
    urdf = urdf.replace(f'filename="{_curobo_assets()}/', f'filename="{CUROBO_ASSETS}/')
    (target / f"{name}.urdf").write_text(urdf)
    config["robot_cfg"]["kinematics"]["urdf_path"] = f"{name}.urdf"
    write_yaml(config, str(target / f"{name}.yml"))
    return str(Path("models") / name / f"{name}.yml")


def _curobo_assets() -> Path:
    from curobo.content import get_assets_path

    return Path(get_assets_path())


def compose(models: list[str], bases: list) -> dict:
    """One cuRobo config for robots `models` mounted at curobo Poses `bases`."""
    from cuarms.world.compose import combine_robot_configs

    return combine_robot_configs([load(model) for model in models], bases)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit a cuRobo robot config (collision spheres, "
                                                 "self-collision matrix) to a URDF.")
    parser.add_argument("urdf", type=Path)
    parser.add_argument("--tool-frame", help="the link actions place (default: the URDF's last link)")
    parser.add_argument("--out", type=Path, required=True, help="the config to write (.yml)")
    args = parser.parse_args()
    build_config(args.urdf, args.out, args.tool_frame)
    print(f"wrote {args.out}; check its spheres with cuarms.Geometry or `python -m cuarms.api.render`")


if __name__ == "__main__":
    main()
