# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Merge single-arm cuRobo robot configs into one multi-arm config.

Arms are prefixed `arm{i}_` in order and mounted at their base poses under one world link;
kinematics fields that differ between robots are merged by fixed rules. Every multi-arm
World is built this way.
"""
from __future__ import annotations

import copy
import os
from typing import Any, Dict, List

from curobo.types import Pose

from cuarms.world.urdf import WORLD_LINK, Yourdf, combine_yourdfs, load_robot_yourdf

# Per-DOF cspace keys are unioned across configs: a config carrying a scalar broadcasts
# it to its own DOF count; a config missing a key fills the documented neutral
# (identity scaling; null-space pull capped at roadmap-edge scale). Anything else bails.
PER_DOF_KEYS = (
    "cspace_distance_weight",
    "null_space_weight",
    "default_joint_position",
    "acceleration_scale",
    "jerk_scale",
    "velocity_scale",
    "null_space_maximum_distance",
    "max_acceleration",
    "max_jerk",
)
NEUTRAL_PER_DOF = {
    "acceleration_scale": 1.0,
    "jerk_scale": 1.0,
    "velocity_scale": 1.0,
    "null_space_maximum_distance": 0.1,
}

_NAME_LIST_FIELDS = ("collision_link_names", "grasp_contact_link_names", "mesh_link_names")
_KEYED_DICT_FIELDS = (
    "collision_spheres", "self_collision_buffer", "extra_collision_spheres",
    "lock_joints", "finger_limits",
)
# Single-name fields a composite cannot carry; callers pop them deliberately.
_REJECTED_FIELDS = ("ee_link", "link_names")
# asset_root_path has no composite value: mesh refs must already be absolute (checked).
_DROPPED_FIELDS = ("asset_root_path", "use_usd_kinematics", "load_collision_spheres", "num_envs", "debug")
_MERGED_FIELDS = (
    ("cspace", "tool_frames", "urdf_path", "base_link", "collision_sphere_buffer",
     "self_collision_ignore", "extra_links") + _NAME_LIST_FIELDS + _KEYED_DICT_FIELDS
)


def _kinematics(config: Dict) -> Dict:
    return config["robot_cfg"]["kinematics"]


def _prefix_str_list(values: list, prefix: str) -> list:
    return [f"{prefix}{v}" if isinstance(v, str) else v for v in values]


def _arm_yourdf(kin: Dict, prefix: str) -> Yourdf:
    """Load one config's robot-rooted URDF; every mesh ref must be absolute + on disk
    (the composite has no single asset root the refs could resolve against)."""
    yourdf = load_robot_yourdf(kin["urdf_path"], load_meshes=False)
    for link in yourdf.robot.links:
        for shape in link.visuals + link.collisions:
            mesh = shape.geometry.mesh if shape.geometry is not None else None
            if mesh is None or mesh.filename == "unknown_file":
                continue
            if not (os.path.isabs(mesh.filename) and os.path.exists(mesh.filename)):
                raise ValueError(
                    f"unresolvable mesh reference {mesh.filename!r} in {kin['urdf_path']!r}"
                )
    if prefix:
        yourdf.apply_prefix(prefix)
    return yourdf


def _baked_config(kin: Dict) -> Dict:
    """Fold the config's own collision_sphere_buffer into it, mirroring cuRobo's exact
    semantics (kinematics_loader.py): sphere radii += buffer AND per-link
    self_collision_buffer -= buffer (the buffer pads world collision only)."""
    spheres = kin.get("collision_spheres")
    if not isinstance(spheres, dict):
        raise ValueError(f"collision_spheres must be an inline dict, got {type(spheres).__name__}")
    buffer = float(kin.get("collision_sphere_buffer") or 0.0)
    if not buffer:
        return kin
    padded = {
        link: [{**sphere, "radius": sphere["radius"] + buffer} for sphere in entries]
        for link, entries in spheres.items()
    }
    self_buffer = dict(kin.get("self_collision_buffer") or {})
    for link in kin.get("collision_link_names") or list(spheres):
        if link in spheres:
            self_buffer[link] = self_buffer.get(link, 0.0) - buffer
    return {**kin, "collision_spheres": padded, "self_collision_buffer": self_buffer}


def _merged_cspace(cspaces: List[Dict], prefixes: List[str]) -> Dict:
    dofs = [len(c["joint_names"]) for c in cspaces]
    merged: Dict[str, Any] = {
        "joint_names": [f"{p}{j}" for p, c in zip(prefixes, cspaces) for j in c["joint_names"]],
    }
    for key in PER_DOF_KEYS:
        if not any(key in c for c in cspaces):
            continue
        values: List[Any] = []
        for i, (cspace, dof) in enumerate(zip(cspaces, dofs)):
            entry = cspace.get(key)
            if isinstance(entry, (list, tuple)):
                if len(entry) != dof:
                    raise ValueError(f"cspace[{key}] has {len(entry)} entries for {dof} joints")
                values.extend(entry)
            elif entry is not None:
                values.extend([float(entry)] * dof)  # scalar broadcast to this config's DOFs
            elif key in NEUTRAL_PER_DOF:
                values.extend([NEUTRAL_PER_DOF[key]] * dof)
            else:
                raise ValueError(f"cspace[{key}] missing from config {i} and has no documented neutral")
        merged[key] = values
    scalar_keys = {k for c in cspaces for k in c} - set(PER_DOF_KEYS) - {"joint_names"}
    for key in sorted(scalar_keys):
        present = [c[key] for c in cspaces if key in c]
        if any(v != present[0] for v in present[1:]):
            raise ValueError(f"conflicting cspace[{key}] across configs: {present}")
        merged[key] = copy.deepcopy(present[0])
    return merged


def _merged_field(kins: List[Dict], prefixes: List[str], field: str, prefix_values: bool = False):
    entries = [kin.get(field) for kin in kins]
    if not any(isinstance(e, dict) for e in entries):
        if any(e != entries[0] for e in entries[1:]):
            raise ValueError(f"conflicting non-dict {field!r} across configs: {entries}")
        return copy.deepcopy(entries[0])
    merged: Dict[str, Any] = {}
    for prefix, entry in zip(prefixes, entries):
        for key, value in (entry or {}).items():
            merged[f"{prefix}{key}"] = (
                _prefix_str_list(value, prefix) if prefix_values else copy.deepcopy(value)
            )
    return merged


def _merged_extra_links(kins: List[Dict], prefixes: List[str]) -> Dict:
    merged: Dict[str, Any] = {}
    for prefix, kin in zip(prefixes, kins):
        for name, spec in (kin.get("extra_links") or {}).items():
            spec = copy.deepcopy(spec)
            for name_field in ("link_name", "parent_link_name"):
                if isinstance(spec.get(name_field), str):
                    spec[name_field] = f"{prefix}{spec[name_field]}"
            merged[f"{prefix}{name}"] = spec
    return merged


def _assert_composed(merged: Dict, kins: List[Dict], prefixes: List[str]) -> None:
    joint_names = merged["cspace"]["joint_names"]
    for key in PER_DOF_KEYS:
        if key in merged["cspace"]:
            assert len(merged["cspace"][key]) == len(joint_names), key
    locked = set(merged.get("lock_joints") or {})
    for i, (kin, prefix) in enumerate(zip(kins, prefixes)):
        # World's structural naming contract: arm i == tool_frames[i] == prefix arm{i}_.
        assert merged["tool_frames"][i] == f"{prefix}{kin['tool_frames'][0]}", (i, merged["tool_frames"])
        own = [j for j in joint_names if j.startswith(prefix)] if prefix else list(joint_names)
        assert own == [f"{prefix}{j}" for j in kin["cspace"]["joint_names"]], (i, own)
        active = [j for j in own if j not in locked]
        expected = [
            f"{prefix}{j}" for j in kin["cspace"]["joint_names"]
            if j not in (kin.get("lock_joints") or {})
        ]
        assert active == expected, (i, active, expected)


def combine_robot_configs(configs: List[Dict], base_poses: List[Pose]) -> Dict:
    """Merge single-arm robot configs (agent order) into one composite planning config.

    Configs are never mutated (they may alias one dict). ``configs[i]`` gets prefix
    ``arm{i}_`` (no prefix for a single config, matching the homogeneous loaders) and
    its URDF is mounted at ``base_poses[i]`` under ``world_link``. Each config's
    ``collision_sphere_buffer`` is baked into that robot's spheres (merged scalar 0.0).
    """
    if not configs or len(configs) != len(base_poses):
        raise ValueError(f"{len(configs)} configs vs {len(base_poses)} base poses")
    kins = [_kinematics(config) for config in configs]
    prefixes = [f"arm{i}_" if len(configs) > 1 else "" for i in range(len(configs))]
    for kin in kins:
        rejected = [field for field in _REJECTED_FIELDS if kin.get(field)]
        if rejected:
            raise ValueError(f"single-name fields {rejected} cannot be composed; pop them first")
        if len(kin.get("tool_frames") or []) != 1:
            raise ValueError(f"each config needs exactly one tool frame, got {kin.get('tool_frames')}")

    composite = combine_yourdfs(
        [_arm_yourdf(kin, prefix) for kin, prefix in zip(kins, prefixes)], list(base_poses),
    )

    merged: Dict[str, Any] = {}
    for kin in kins:  # single-valued passthrough: consistent across carriers, or loud
        for key, value in kin.items():
            if key in _MERGED_FIELDS or key in _DROPPED_FIELDS:
                continue
            if key in merged and merged[key] != value:
                raise ValueError(f"conflicting values for {key!r}: {merged[key]!r} vs {value!r}")
            merged.setdefault(key, copy.deepcopy(value))
    merged["cspace"] = _merged_cspace([kin["cspace"] for kin in kins], prefixes)
    for field in _NAME_LIST_FIELDS:
        if not any(field in kin for kin in kins):
            continue
        entries = [kin.get(field) for kin in kins]
        if any(isinstance(entry, list) for entry in entries):
            merged[field] = [
                f"{prefix}{name}"
                for prefix, entry in zip(prefixes, entries) for name in (entry or [])
            ]
        elif any(entry != entries[0] for entry in entries[1:]):
            raise ValueError(f"conflicting non-list {field!r} across configs: {entries}")
        else:
            merged[field] = copy.deepcopy(entries[0])
    baked = [_baked_config(kin) for kin in kins]  # may add self_collision_buffer -> gate on baked
    for field in _KEYED_DICT_FIELDS:
        if any(field in kin for kin in baked):
            merged[field] = _merged_field(baked, prefixes, field)
    if any("self_collision_ignore" in kin for kin in kins):
        merged["self_collision_ignore"] = _merged_field(
            kins, prefixes, "self_collision_ignore", prefix_values=True,
        )
    if any("extra_links" in kin for kin in kins):
        merged["extra_links"] = _merged_extra_links(kins, prefixes)
    merged["collision_sphere_buffer"] = 0.0  # baked per config above
    merged["tool_frames"] = [f"{prefix}{kin['tool_frames'][0]}" for prefix, kin in zip(prefixes, kins)]
    merged["urdf_path"] = composite.export()
    merged["base_link"] = WORLD_LINK

    _assert_composed(merged, kins, prefixes)
    return {"robot_cfg": {"kinematics": merged}}
