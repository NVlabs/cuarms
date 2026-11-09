# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""cuarms.world.compose.combine_robot_configs on fabricated mini-configs: field-union
completeness, per-DOF fill rule, buffer baking, loud bails, and inputs left unmutated."""
import copy
import os

import pytest

from cuarms.world.compose import PER_DOF_KEYS, combine_robot_configs
from cuarms.world.poses import create_pose


# --------------------------------------------------------------------------- #
# Fabricated mini-configs that walk EVERY merged field                         #
# --------------------------------------------------------------------------- #

_MINI_URDF = """<robot name="mini">
  <link name="base"/>
  <link name="upper"/>
  <link name="finger"/>
  <link name="tcp"/>
  <joint name="shoulder" type="revolute">
    <parent link="base"/><child link="upper"/>
    <axis xyz="0 0 1"/><limit lower="-1.5" upper="1.5" effort="10" velocity="1"/>
  </joint>
  <joint name="finger_joint" type="revolute">
    <parent link="upper"/><child link="finger"/>
    <axis xyz="0 1 0"/><limit lower="0" upper="0.5" effort="10" velocity="1"/>
  </joint>
  <joint name="tcp_fixed" type="fixed">
    <parent link="upper"/><child link="tcp"/>
    <origin xyz="0 0 0.1" rpy="0 0 0"/>
  </joint>
</robot>
"""


def _mini_urdf_path(tmp_path, name="mini.urdf", body=_MINI_URDF):
    path = tmp_path / name
    path.write_text(body)
    return str(path)


def _full_config(urdf_path, buffer=0.0):
    """Carries every field compose merges (the full list of merged fields)."""
    return {"robot_cfg": {"kinematics": {
        "base_link": "base",
        "urdf_path": urdf_path,
        "tool_frames": ["tcp"],
        "collision_sphere_buffer": buffer,
        "asset_root_path": "/nonexistent/assets",
        "use_global_cumul": True,
        "cspace": {
            "joint_names": ["shoulder", "finger_joint"],
            "cspace_distance_weight": [1.0, 0.9],
            "null_space_weight": [1.0, 1.0],
            "default_joint_position": [0.0, 0.1],
            "acceleration_scale": [0.8, 0.8],
            "jerk_scale": [0.7, 0.7],
            "velocity_scale": [0.9, 0.9],
            "null_space_maximum_distance": [0.3, 0.3],
            "max_acceleration": [10.0, 10.0],
            "max_jerk": [400.0, 400.0],
            "position_limit_clip": 0.0,
        },
        "collision_link_names": ["base", "upper", "finger"],
        "grasp_contact_link_names": ["finger"],
        "mesh_link_names": ["base", "upper"],
        "collision_spheres": {
            "base": [{"center": [0.0, 0.0, 0.0], "radius": 0.05}],
            "upper": [{"center": [0.0, 0.0, 0.05], "radius": 0.04}],
            "finger": [{"center": [0.0, 0.0, 0.02], "radius": 0.01}],
        },
        "self_collision_buffer": {"base": 0.0, "upper": 0.01},
        "self_collision_ignore": {"base": ["upper"], "upper": ["finger"]},
        "lock_joints": {"finger_joint": 0.2},
        "finger_limits": {"finger_joint": (0.0, 0.4)},
        "extra_collision_spheres": {"attached_object": 4},
        "extra_links": {"attached_object": {
            "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
            "joint_name": "attach_joint",
            "joint_type": "FIXED",
            "link_name": "attached_object",
            "parent_link_name": "upper",
        }},
    }}}


def _scalar_config(urdf_path):
    """Franka-shaped: scalar max_acceleration/max_jerk, no *_scale keys (neutral fill)."""
    return {"robot_cfg": {"kinematics": {
        "base_link": "base",
        "urdf_path": urdf_path,
        "tool_frames": ["tcp"],
        "collision_sphere_buffer": 0.0,
        "use_global_cumul": True,
        "cspace": {
            "joint_names": ["shoulder", "finger_joint"],
            "cspace_distance_weight": [1.0, 1.0],
            "null_space_weight": [1.0, 1.0],
            "default_joint_position": [0.2, 0.0],
            "max_acceleration": 15.0,
            "max_jerk": 500.0,
        },
        "collision_link_names": ["base", "upper"],
        "collision_spheres": {
            "base": [{"center": [0.0, 0.0, 0.0], "radius": 0.06}],
            "upper": [{"center": [0.0, 0.0, 0.05], "radius": 0.03}],
        },
        "self_collision_buffer": {"base": 0.0},
        "self_collision_ignore": {"base": ["upper"]},
        "lock_joints": {"finger_joint": 0.04},
    }}}


def _kin(config):
    return config["robot_cfg"]["kinematics"]


def test_field_union_completeness(tmp_path):
    urdf = _mini_urdf_path(tmp_path)
    merged = _kin(combine_robot_configs(
        [_full_config(urdf), _scalar_config(urdf)], [create_pose(), create_pose(y=1.0)],
    ))

    cspace = merged["cspace"]
    assert cspace["joint_names"] == [
        "arm0_shoulder", "arm0_finger_joint", "arm1_shoulder", "arm1_finger_joint"]
    for key in PER_DOF_KEYS:
        assert len(cspace[key]) == 4, key
    # scalar broadcast to the CONTRIBUTING config's DOF count
    assert cspace["max_acceleration"] == [10.0, 10.0, 15.0, 15.0]
    assert cspace["max_jerk"] == [400.0, 400.0, 500.0, 500.0]
    # documented neutral fill for configs missing the key entirely
    assert cspace["acceleration_scale"] == [0.8, 0.8, 1.0, 1.0]
    assert cspace["jerk_scale"] == [0.7, 0.7, 1.0, 1.0]
    assert cspace["velocity_scale"] == [0.9, 0.9, 1.0, 1.0]
    assert cspace["null_space_maximum_distance"] == [0.3, 0.3, 0.1, 0.1]
    assert cspace["position_limit_clip"] == 0.0  # consistent scalar passthrough

    assert merged["collision_link_names"] == [
        "arm0_base", "arm0_upper", "arm0_finger", "arm1_base", "arm1_upper"]
    assert merged["grasp_contact_link_names"] == ["arm0_finger"]
    assert merged["mesh_link_names"] == ["arm0_base", "arm0_upper"]
    assert set(merged["collision_spheres"]) == {
        "arm0_base", "arm0_upper", "arm0_finger", "arm1_base", "arm1_upper"}
    assert merged["self_collision_buffer"] == {"arm0_base": 0.0, "arm0_upper": 0.01, "arm1_base": 0.0}
    assert merged["self_collision_ignore"] == {
        "arm0_base": ["arm0_upper"], "arm0_upper": ["arm0_finger"], "arm1_base": ["arm1_upper"]}
    assert merged["lock_joints"] == {"arm0_finger_joint": 0.2, "arm1_finger_joint": 0.04}
    assert merged["finger_limits"] == {"arm0_finger_joint": (0.0, 0.4)}
    assert merged["extra_collision_spheres"] == {"arm0_attached_object": 4}
    assert merged["extra_links"] == {"arm0_attached_object": {
        "fixed_transform": [0, 0, 0, 1, 0, 0, 0],
        "joint_name": "attach_joint",
        "joint_type": "FIXED",
        "link_name": "arm0_attached_object",
        "parent_link_name": "arm0_upper",
    }}
    assert merged["tool_frames"] == ["arm0_tcp", "arm1_tcp"]
    assert merged["base_link"] == "world_link"
    assert "asset_root_path" not in merged
    assert merged["collision_sphere_buffer"] == 0.0
    assert merged["use_global_cumul"] is True
    assert os.path.exists(merged["urdf_path"])


def test_missing_per_dof_key_without_neutral_bails(tmp_path):
    urdf = _mini_urdf_path(tmp_path)
    incomplete = _scalar_config(urdf)
    del _kin(incomplete)["cspace"]["cspace_distance_weight"]
    with pytest.raises(ValueError, match="cspace_distance_weight"):
        combine_robot_configs([_full_config(urdf), incomplete], [create_pose(), create_pose(y=1.0)])


def test_buffer_baked_into_radii_and_self_collision(tmp_path):
    urdf = _mini_urdf_path(tmp_path)
    merged = _kin(combine_robot_configs(
        [_full_config(urdf, buffer=0.02), _scalar_config(urdf)],
        [create_pose(), create_pose(y=1.0)],
    ))
    # cuRobo semantics mirrored: radii += buffer, per-link self_collision_buffer -= buffer.
    assert merged["collision_spheres"]["arm0_base"][0]["radius"] == pytest.approx(0.07)
    assert merged["collision_spheres"]["arm0_finger"][0]["radius"] == pytest.approx(0.03)
    assert merged["collision_spheres"]["arm1_base"][0]["radius"] == pytest.approx(0.06)
    assert merged["self_collision_buffer"] == {
        "arm0_base": pytest.approx(-0.02), "arm0_upper": pytest.approx(-0.01),
        "arm0_finger": pytest.approx(-0.02), "arm1_base": 0.0,
    }
    assert merged["collision_sphere_buffer"] == 0.0


def test_unresolvable_mesh_bails(tmp_path):
    body = _MINI_URDF.replace(
        "<link name=\"upper\"/>",
        "<link name=\"upper\"><visual><geometry>"
        "<mesh filename=\"missing_mesh.stl\"/></geometry></visual></link>",
    )
    urdf = _mini_urdf_path(tmp_path, "mini_mesh.urdf", body)
    with pytest.raises(ValueError, match="unresolvable mesh"):
        combine_robot_configs([_full_config(urdf)], [create_pose()])


def test_inputs_not_mutated(tmp_path):
    urdf = _mini_urdf_path(tmp_path)
    config = _full_config(urdf, buffer=0.01)
    snapshot = copy.deepcopy(config)
    combine_robot_configs([config, config], [create_pose(), create_pose(y=1.0)])
    assert config == snapshot
