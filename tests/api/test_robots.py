# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Robot models are "franka", a cuRobo config file, or a URDF; scenes resolve relative model
paths against their file's directory and export self-contained copies."""
import re
import shutil
from pathlib import Path

import pytest
import yaml

import cuarms
from cuarms.api import robots

FRANKA_START = (0.0, -1.3, 0.0, -2.5, 0.0, 1.0, 0.0)


def franka_config_file(directory: Path) -> Path:
    """cuRobo's packaged Franka as a config file, its URDF and meshes beside it (relative paths)."""
    from curobo.content import get_assets_path

    source = Path(get_assets_path()) / "robot" / "franka_description"
    shutil.copytree(source / "meshes", directory / "meshes")
    shutil.copy(source / "franka_panda.urdf", directory / "franka_panda.urdf")
    config = robots.franka()
    config["robot_cfg"]["kinematics"]["urdf_path"] = "franka_panda.urdf"
    path = directory / "arm.yml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def mesh_paths(config: dict) -> list[str]:
    return re.findall(r'filename="([^"]+)"', Path(config["robot_cfg"]["kinematics"]["urdf_path"]).read_text())


def test_a_config_file_resolves_its_urdf_and_meshes(tmp_path):
    config = robots.load(str(franka_config_file(tmp_path)))
    assert Path(config["robot_cfg"]["kinematics"]["urdf_path"]).is_file()
    assert mesh_paths(config) and all(Path(p).is_absolute() and Path(p).is_file() for p in mesh_paths(config))


def test_curobo_assets_placeholder_resolves(tmp_path):
    from curobo.content import get_assets_path

    urdf = tmp_path / "arm.urdf"
    urdf.write_text('<robot name="a"><link name="l"><visual><geometry><mesh filename="${CUROBO_ASSETS}/robot/'
                    'franka_description/meshes/visual/link0.dae"/></geometry></visual></link></robot>')
    (path,) = mesh_paths({"robot_cfg": {"kinematics": {"urdf_path": robots.resolved_urdf(urdf)}}})
    assert Path(path) == Path(get_assets_path()) / "robot/franka_description/meshes/visual/link0.dae"


def test_unknown_suffix_and_missing_file_are_errors(tmp_path):
    with pytest.raises(ValueError, match="expected 'franka'"):
        robots.load("frank")
    with pytest.raises(FileNotFoundError):
        robots.load(str(tmp_path / "missing.yml"))


def test_scenes_resolve_relative_models_against_their_root_and_export_them(tmp_path):
    franka_config_file(tmp_path)
    scene = cuarms.Scene(robots=(cuarms.Robot("arm0", "arm.yml", (0, 0, 0, 1, 0, 0, 0), FRANKA_START),))
    loaded = cuarms.Scene.from_dict(scene.to_dict(), root=tmp_path)
    assert loaded.robots[0].model == str(tmp_path / "arm.yml")
    exported = loaded.exported(tmp_path / "problem")
    assert exported.robots[0].model == "models/arm/arm.yml"
    original = robots.load(loaded.robots[0].model)["robot_cfg"]["kinematics"]
    copy = robots.load(str(tmp_path / "problem" / exported.robots[0].model))["robot_cfg"]["kinematics"]
    assert {k: v for k, v in copy.items() if k != "urdf_path"} == {k: v for k, v in original.items() if k != "urdf_path"}
    assert all(p.startswith(str(tmp_path / "problem")) for p in mesh_paths({"robot_cfg": {"kinematics": copy}}))


def test_save_config_names_files_by_content():
    config = robots.franka()
    assert robots.save_config(config, "arm") == robots.save_config(config, "arm")
    config["robot_cfg"]["kinematics"]["cspace"]["default_joint_position"][0] += 0.1
    assert robots.save_config(config, "arm") != robots.save_config(robots.franka(), "arm")


@pytest.mark.slow
def test_a_urdf_gets_fitted_spheres(tmp_path):
    from curobo.content import get_assets_path

    urdf = Path(get_assets_path()) / "robot" / "franka_description" / "franka_panda.urdf"
    out = tmp_path / "fitted.yml"
    robots.build_config(urdf, out, tool_frame="panda_hand")
    kinematics = robots.load(str(out))["robot_cfg"]["kinematics"]
    assert kinematics["tool_frames"] == ["panda_hand"] and sum(map(len, kinematics["collision_spheres"].values())) > 10
