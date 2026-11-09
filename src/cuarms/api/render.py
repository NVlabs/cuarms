# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-2022-03-22
"""Render a scene, or a plan in it, from any camera: images and videos.

    from cuarms.api.render import Camera, Renderer

    renderer = Renderer(scene)
    image = renderer.image(solution, t=1.5)                      # [H, W, 3] uint8, camera "iso"
    image = renderer.image(solution, t=1.5, camera=["front", "top"])  # views side by side
    image = renderer.image(camera=Camera(eye=(1.2, -0.8, 1.0), target=(0.5, 0.0, 0.3)))
    renderer.video(solution, "plan.gif", camera="front")
    renderer.show(solution)                                     # a window: the plan, looping

    python -m cuarms.api.render problem.json [plan.json] --out view.png [--t 1.5] [--camera iso,top]
    python -m cuarms.api.render problem.json plan.json --out plan.gif [--camera front] [--speed 0.5]
    python -m cuarms.api.render problem.json plan.json --show [--speed 0.5]

GIF works as installed. Other video formats (MP4, WebM, ...) need a video backend for imageio,
which cuArms neither ships nor requires: install one whose codecs your license allows.

A plan is a Solution, its saved JSON (a dict), or None for the start
configurations. Motion is linear in joint space between waypoints; held objects
follow the tool from their grasp to their release (a second grasp is a handover).

Cameras: a Camera(eye, target, up, fov) in world coordinates, or a preset name
framing the whole scene: "front" (from -y), "back" (+y), "left" (-x),
"right" (+x), "top", "iso" (from +x -y, above). `renderer.camera(name)` returns
the preset as a Camera, to move or zoom from. A list of cameras tiles the views,
two per row.

Drawn with trimesh's viewer from the World's trimesh scene (robot meshes in their own
colors; a shape in its `color`, else obstacles in their own and objects in evenly spaced hues),
offscreen (pyglet with OpenGL; EGL when there is no display). Each robot's label and tool path use
its color (the path faint over the whole plan, solid up to t). `markers` are
points [3], drawn as translucent red balls, or poses [7], drawn as a ball and the pose's
axes; a Marker vanishes at a time. `highlight` tints shapes green by id. `spheres=True`
draws the robots as their collision spheres (what the planner checks) instead of their
meshes; `collision_overlay=True` draws those spheres translucent over the meshes.
"""
from __future__ import annotations

import argparse
import colorsys
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from cuarms.api.kinematics import arm_fk, pose_matrix
from cuarms.api.scene import Scene, build_world

ROBOT_RGB = np.array([(31, 119, 180), (230, 85, 13), (44, 160, 44), (148, 103, 189),
                      (140, 86, 75), (227, 119, 194), (23, 190, 207), (188, 189, 34)]) / 255
HIGHLIGHT = (0.55, 0.75, 0.55)
MARKER_RGBA, OVERLAY_RGBA = (230, 60, 60, 150), (220, 220, 220, 60)  # translucent
MARKER_RADIUS, AXIS_LENGTH = 0.012, 0.06  # m
BACKGROUND = (200 / 255, 200 / 255, 225 / 255)  # trimesh's viewer background
PRESETS = {"front": (0, -1, 0.3), "back": (0, 1, 0.3), "left": (-1, 0, 0.3), "right": (1, 0, 0.3),
           "top": (0, 0, 1), "iso": (1, -1, 0.8)}
FRAME_MARGIN = 0.15  # m around the start scene in the presets
TRACE_HZ = 100.0


@dataclass(frozen=True)
class Camera:
    """A pinhole camera at `eye` looking at `target` (meters, world frame); `fov` is the
    vertical field of view in degrees."""

    eye: tuple
    target: tuple
    up: tuple = (0.0, 0.0, 1.0)
    fov: float = 40.0

    near: float = 0.02  # m
    far: float = 50.0

    def world_from_camera(self) -> np.ndarray:
        """The camera's pose [4, 4] (OpenGL convention: it looks down -z, +y up)."""
        eye, target = np.asarray(self.eye, dtype=float), np.asarray(self.target, dtype=float)
        f = (target - eye) / np.linalg.norm(target - eye)
        up = np.asarray(self.up, dtype=float)
        if np.linalg.norm(np.cross(f, up)) < 1e-6:  # looking along `up`
            up = np.array([0.0, 1.0, 0.0])
        s = np.cross(f, up) / np.linalg.norm(np.cross(f, up))
        pose = np.eye(4)
        pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = s, np.cross(s, f), -f, eye
        return pose

    def clip_from_world(self, aspect: float) -> np.ndarray:
        c = 1 / math.tan(math.radians(self.fov) / 2)
        depth = [-(self.far + self.near) / (self.far - self.near), -2 * self.far * self.near / (self.far - self.near)]
        proj = np.array([[c / aspect, 0, 0, 0], [0, c, 0, 0], [0, 0, *depth], [0, 0, -1, 0]])
        return proj @ np.linalg.inv(self.world_from_camera())


@dataclass(frozen=True)
class Marker:
    """A red ball at `at` (a point [3] or a pose [7]), drawn until time `until` (s)."""

    at: tuple
    until: float = math.inf


class PlanTrajectory:
    """A plan as a function of time: joint-space interpolation of its paths, and the
    objects' poses (held objects follow the tool). `plan` is a Solution, its saved JSON,
    or None; `fk` maps robot ids to kinematics.arm_fk of a world with the scene's robots."""

    def __init__(self, scene: Scene, plan, fk: dict):
        if plan is None:
            plan = {"times": [0.0], "paths": {r.id: [r.start] for r in scene.robots}}
        get = plan.get if isinstance(plan, dict) else lambda key, default=None: getattr(plan, key, default)
        self.scene, self.fk = scene, fk
        self.times = np.asarray(get("times"), dtype=float)
        self.paths = {r.id: np.asarray(get("paths")[r.id], dtype=float) for r in scene.robots}
        self.events = sorted(get("events", None) or [], key=lambda e: e["time"])
        self.makespan = float(self.times[-1])

    def q(self, robot: str, ts) -> np.ndarray:
        """Configurations [N, dof] at times `ts`."""
        ts = np.clip(np.atleast_1d(np.asarray(ts, dtype=float)), 0.0, self.makespan)
        path = self.paths[robot]
        if len(self.times) == 1:
            return np.repeat(path[:1], len(ts), 0)
        i = np.clip(np.searchsorted(self.times, ts, side="right") - 1, 0, len(self.times) - 2)
        a = (ts - self.times[i]) / np.maximum(self.times[i + 1] - self.times[i], 1e-12)
        return path[i] + np.clip(a, 0, 1)[:, None] * (path[i + 1] - path[i])

    def tool(self, robot: str, ts) -> tuple[np.ndarray, np.ndarray]:
        """Tool poses [N, 7] and collision spheres [N, S, 4] at times `ts`."""
        spheres, tools = self.fk[robot](torch.as_tensor(self.q(robot, ts), dtype=torch.float32))
        return tools.cpu().numpy().astype(float), spheres.cpu().numpy().astype(float)

    def objects(self, t: float) -> dict[str, np.ndarray]:
        """World matrices [4, 4] of the movable objects at time t."""
        def tool(robot, at):
            return pose_matrix(self.tool(robot, [at])[0][0])

        out = {}
        for shape in self.scene.objects:
            pose, holder = pose_matrix(shape.pose), None  # holder: (robot, ee_T_obj)
            if shape.feeder and not any(e["obj"] == shape.id and e["time"] <= t for e in self.events):
                out[shape.id] = np.diag([0.0, 0.0, 0.0, 1.0])  # not supplied yet: collapsed, unseen
                out[shape.id][:3, 3] = shape.pose[:3]
                continue
            for e in (e for e in self.events if e["obj"] == shape.id and e["time"] <= t):
                if e["kind"] == "grasp":
                    if e.get("ee_T_obj") is not None:
                        ee_T_obj = pose_matrix(e["ee_T_obj"])
                    else:
                        current = tool(holder[0], e["time"]) @ holder[1] if holder else pose
                        ee_T_obj = np.linalg.inv(tool(e["robot"], e["time"])) @ current
                    holder = (e["robot"], ee_T_obj)
                elif e["kind"] == "release" and holder is not None and holder[0] == e["robot"]:
                    pose, holder = tool(holder[0], e["time"]) @ holder[1], None
            out[shape.id] = tool(holder[0], t) @ holder[1] if holder else pose
        return out


class Renderer:
    """Renders one scene; build it once and render any number of plans and times."""

    def __init__(self, scene: Scene, *, spheres: bool = False, collision_overlay: bool = False):
        import trimesh

        self.scene = scene
        self.collision_overlay = collision_overlay
        self.robots = [r.id for r in scene.robots]
        self.world = world = build_world(scene, visual=not spheres)
        self.arms = dict(zip(self.robots, world.arms, strict=True))
        self._fk = {r: arm_fk(world, a) for r, a in self.arms.items()}
        graph = world.scene.graph
        self.spheres = spheres or not any(self._robot_of(n) is not None for n in graph.nodes_geometry)
        if self.spheres and not spheres:
            print("render) no robot visual meshes; drawing collision spheres", file=sys.stderr)
        colors = {shape.id: colorsys.hsv_to_rgb(i / len(scene.objects), 1.0, 1.0)  # distinct, saturated:
                  for i, shape in enumerate(scene.objects)}  # clear of the background
        colors |= {shape.id: shape.color for shape in (*scene.objects, *scene.obstacles) if shape.color}
        for name, rgb in colors.items():
            world.scene.geometry[graph[name][1]].visual.face_colors = (*[int(255 * c) for c in rgb], 255)
        self._ball = trimesh.creation.icosphere(subdivisions=2)
        start = PlanTrajectory(scene, None, self._fk)  # framed on the shapes and the robots at start
        robots = np.concatenate([start.tool(r, [0.0])[1][0] for r in self.robots])
        robots = robots[robots[:, 3] > 0]
        low = np.minimum(world.scene.bounds[0], (robots[:, :3] - robots[:, 3:]).min(0)) - FRAME_MARGIN
        high = np.maximum(world.scene.bounds[1], (robots[:, :3] + robots[:, 3:]).max(0)) + FRAME_MARGIN
        self.center = (low + high) / 2
        self.distance = 0.4 * np.linalg.norm(high - low) / math.sin(math.radians(Camera.fov) / 2)
        self._viewers = {}  # image size -> offscreen trimesh viewer

    # Public API.

    def camera(self, name: str) -> Camera:
        """The preset `name` (see PRESETS) framing the whole scene."""
        if name not in PRESETS:
            raise ValueError(f"unknown camera {name!r}; presets: {sorted(PRESETS)}")
        direction = np.asarray(PRESETS[name], dtype=float)
        eye = self.center + self.distance * direction / np.linalg.norm(direction)
        up = (0.0, 1.0, 0.0) if name == "top" else (0.0, 0.0, 1.0)
        return Camera(tuple(eye.tolist()), tuple(self.center.tolist()), up)

    def image(self, plan=None, t: float = 0.0, camera: str | Camera | Sequence = "iso",
              size: tuple[int, int] = (640, 480), *, markers: Sequence = (),
              highlight: Sequence[str] = (), trace: bool = True, labels: bool = True) -> np.ndarray:
        """The scene at time t of `plan` ([H, W, 3] uint8); one tile per camera, two per row.
        `trace`: draw the tool paths; `labels`: the robot ids and the time."""
        return self._image(self._plan(plan), t, camera, size, markers, highlight, trace, labels)

    def video(self, plan, path: str | Path, camera: str | Camera | Sequence = "iso",
              size: tuple[int, int] = (640, 480), *, fps: float = 30.0, speed: float = 1.0,
              hold: float = 0.5, markers: Sequence = (), highlight: Sequence[str] = (),
              trace: bool = True, labels: bool = True) -> Path:
        """Write the plan as a video (GIF; other formats need an imageio video backend); `speed` < 1 slows it
        down; the first and last frames are held `hold` seconds."""
        import imageio.v2 as imageio

        plan, path = self._plan(plan), Path(path)
        ts = np.arange(0.0, plan.makespan + 1e-9, speed / fps)
        ts = np.r_[np.zeros(round(hold * fps)), ts, np.full(round(hold * fps), plan.makespan)]
        if path.suffix == ".gif":
            writer = imageio.get_writer(path, duration=1000 / fps, loop=0)
        else:
            writer = imageio.get_writer(path, fps=fps)  # the format's encoder in the backend you installed
        with writer:
            for t in ts:
                writer.append_data(self._image(plan, float(t), camera, size, markers, highlight, trace, labels))
        return path

    def show(self, plan=None, *, camera: str | Camera = "iso", speed: float = 1.0, markers: Sequence = (),
             highlight: Sequence[str] = ()) -> None:
        """Play the plan in a window until it is closed, looping (drag to orbit, scroll to zoom),
        starting from `camera`. Needs a display."""
        import time

        from trimesh.viewer import SceneViewer

        plan, started, undo = self._plan(plan), time.monotonic(), []

        def advance(scene) -> None:
            for step in undo:
                step()
            t = (time.monotonic() - started) * speed % plan.makespan if plan.makespan > 0 else 0.0
            undo[:] = self._pose(plan, t, markers, highlight)

        (_, cam), = self._resolve(camera)
        self.world.scene.camera.fov = (cam.fov * 4 / 3, cam.fov)
        self.world.scene.camera_transform = cam.world_from_camera()
        SceneViewer(self.world.scene, callback=advance, caption="cuArms", start_loop=True,
                    background=(*[int(255 * c) for c in BACKGROUND], 255))

    def annotations(self, problem: dict, plan=None) -> tuple[list, list]:
        """task_annotations(problem); with `plan`, each weld target is a Marker that vanishes
        once a robot's tool has held it for its dwell (the validator's criterion)."""
        markers, highlight = task_annotations(problem)
        task = problem.get("task", {})
        if plan is None or task.get("kind") != "weld":
            return markers, highlight
        trajectory = self._plan(plan)
        ts = np.arange(0.0, trajectory.makespan + 1 / TRACE_HZ, 1 / TRACE_HZ)
        tools = [trajectory.tool(r, ts)[0] for r in self.robots]
        targets = task["targets"]
        welds = [Marker(tuple(target["pose"]), _held_at(tools, ts, target, *task["tolerance"])) for target in targets]
        return welds + markers[len(targets):], highlight

    def _plan(self, plan) -> PlanTrajectory:
        return plan if isinstance(plan, PlanTrajectory) else PlanTrajectory(self.scene, plan, self._fk)

    def _robot_of(self, node) -> int | None:
        link = self.world.scene.graph.transforms.parents.get(node, "")
        return next((i for i, a in enumerate(self.arms.values()) if link.startswith(a + "_")), None)

    def _resolve(self, camera) -> list[tuple[str, Camera]]:
        cameras = [camera] if isinstance(camera, (str, Camera)) else list(camera)
        return [(c, self.camera(c)) if isinstance(c, str) else ("", c) for c in cameras]

    def _pose(self, plan: PlanTrajectory, t: float, markers, highlight) -> list:
        """Put the scene at time t; returns how to undo the frame's extras (added nodes,
        highlighted meshes' visuals)."""
        scene = self.world.scene
        for r in self.robots:
            self.world.set_joint_positions(self.world.get_arm_joints(self.arms[r]), plan.q(r, t)[0])
        for obj, matrix in plan.objects(t).items():
            scene.graph.update(frame_to=obj, matrix=matrix)
        added, restore, meshes = [], [], []
        if self.spheres or self.collision_overlay:
            for i, r in enumerate(self.robots):
                rgba = (*(255 * ROBOT_RGB[i % len(ROBOT_RGB)]).astype(int), 255) if self.spheres else OVERLAY_RGBA
                meshes.append(self._balls(plan.tool(r, [t])[1][0], rgba))
        shown = [np.asarray(m.at if isinstance(m, Marker) else m, dtype=float) for m in markers
                 if not (isinstance(m, Marker) and t >= m.until)]
        if shown:
            points = np.stack([p[:3] for p in shown])
            meshes.append(self._balls(np.c_[points, np.full(len(points), MARKER_RADIUS)], MARKER_RGBA))
            meshes += [self._axes(p) for p in shown if len(p) == 7]
        for mesh in meshes:
            added.append(f"_render_{len(added)}")
            scene.add_geometry(mesh, geom_name=added[-1])
        unknown = set(highlight) - set(scene.graph.nodes_geometry)
        if unknown:
            raise ValueError(f"cannot highlight {sorted(unknown)}: not shapes of the scene")
        for node in highlight:
            mesh = scene.geometry[scene.graph[node][1]]
            restore.append((mesh, mesh.visual.copy()))
            mesh.visual.face_colors = (*[int(255 * c) for c in HIGHLIGHT], 255)
        return [lambda: scene.delete_geometry(added)] + [lambda m=m, v=v: setattr(m, "visual", v) for m, v in restore]

    def _balls(self, spheres: np.ndarray, rgba: tuple):
        """One mesh of the spheres [N, 4] with positive radii, in color `rgba` (0-255)."""
        import trimesh

        spheres, unit = spheres[spheres[:, 3] > 0], self._ball
        vertices = (spheres[:, None, :3] + spheres[:, None, 3:] * unit.vertices[None]).reshape(-1, 3)
        faces = (unit.faces[None] + len(unit.vertices) * np.arange(len(spheres))[:, None, None]).reshape(-1, 3)
        return trimesh.Trimesh(vertices, faces, face_colors=rgba, process=False)

    @staticmethod
    def _axes(pose: np.ndarray):
        """The pose's x, y, z axes (red, green, blue)."""
        import trimesh

        return trimesh.creation.axis(origin_size=0.008, axis_length=AXIS_LENGTH, transform=pose_matrix(pose))

    def _draw(self, cam: Camera, size: tuple[int, int]) -> np.ndarray:
        """The scene from `cam`, [H, W, 3] uint8, drawn by trimesh's viewer."""
        from io import BytesIO

        from PIL import Image

        width, height = size
        viewer = self._viewer(size)
        scene = self.world.scene
        fov_x = math.degrees(2 * math.atan(math.tan(math.radians(cam.fov) / 2) * width / height))
        scene.camera.fov = (fov_x, cam.fov)
        scene.camera.z_near, scene.camera.z_far = cam.near, cam.far
        scene.camera_transform = cam.world_from_camera()
        viewer.switch_to()
        viewer._update_perspective(width, height)
        viewer.dispatch_events()
        viewer.on_draw()  # called directly: pyglet drops a new window's first dispatched on_draw
        image = Image.open(viewer.save_image(BytesIO())).convert("RGB")  # the drawn back buffer
        viewer.flip()
        return np.asarray(image if image.size == size else image.resize(size))

    def _viewer(self, size: tuple[int, int]):
        """An offscreen trimesh SceneViewer of the scene at `size` (headless without a display)."""
        if size not in self._viewers:
            import os

            import pyglet

            if not os.environ.get("DISPLAY"):
                pyglet.options["headless"] = True  # EGL: no X server needed
            from trimesh.viewer import SceneViewer

            class Viewer(SceneViewer):
                def on_resize(self, width, height):
                    """Resize without the base class's reset of the camera to its mouse trackball."""
                    self._update_perspective(width, height)
                    self.scene.camera.resolution = (width, height)

            # A callback makes every draw re-upload changed meshes (markers, highlights, spheres).
            self._viewers[size] = Viewer(self.world.scene, start_loop=False, visible=False, resolution=size,
                                         background=(*[int(255 * c) for c in BACKGROUND], 255),
                                         callback=lambda scene: None)
        return self._viewers[size]

    def _image(self, plan: PlanTrajectory, t, camera, size, markers, highlight, trace, labels) -> np.ndarray:
        from PIL import Image, ImageDraw

        undo = self._pose(plan, t, markers, highlight)
        traces = {}
        if trace and plan.makespan > 0:
            grid = np.unique(np.r_[plan.times, np.arange(0, plan.makespan, 1 / TRACE_HZ)])
            traces = {r: (grid, plan.tool(r, grid)[0][:, :3]) for r in self.robots}
        tiles = []
        for name, cam in self._resolve(camera):
            clip_from_world = cam.clip_from_world(size[0] / size[1])
            tile = Image.fromarray(self._draw(cam, size)).convert("RGBA")
            overlay = Image.new("RGBA", tile.size)
            draw = ImageDraw.Draw(overlay)
            for i, r in enumerate(self.robots):
                rgb = tuple(int(c * 255) for c in ROBOT_RGB[i % len(ROBOT_RGB)])
                if r in traces:
                    grid, points = traces[r]
                    pts = _project(points, clip_from_world, size)
                    visible = np.isfinite(pts).all(1)
                    draw.line(pts[visible].ravel().tolist(), fill=rgb + (70,), width=2)
                    draw.line(pts[visible & (grid <= t)].ravel().tolist(), fill=rgb + (230,), width=2)
                x, y = _project([self.scene.robots[i].base[:3]], clip_from_world, size)[0]
                if labels and np.isfinite([x, y]).all():
                    draw.text((x, y), r, fill=rgb + (255,), font=_font(15), anchor="mm",
                              stroke_width=2, stroke_fill=(255, 255, 255, 255))
            if labels:
                label = f"{name}   t = {t:.2f} s / {plan.makespan:.2f} s".lstrip()
                draw.text((8, 6), label, fill=(20, 20, 20, 255), font=_font(16),
                          stroke_width=2, stroke_fill=(255, 255, 255, 255))
            tiles.append(np.asarray(Image.alpha_composite(tile, overlay).convert("RGB")))
        for step in undo:
            step()
        cols = min(2, len(tiles))
        tiles += [np.full_like(tiles[0], 255)] * (-len(tiles) % cols)
        return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def _project(points, clip_from_world, size) -> np.ndarray:
    """World points [N, 3] -> pixels [N, 2] (NaN behind the camera)."""
    h = np.c_[np.asarray(points, dtype=float), np.ones(len(points))] @ clip_from_world.T
    ndc = h[:, :2] / np.where(h[:, 3:] > 1e-6, h[:, 3:], np.nan)
    return np.c_[(ndc[:, 0] + 1) / 2 * size[0], (1 - ndc[:, 1]) / 2 * size[1]]


def _font(size: int):
    from PIL import ImageFont

    try:
        from matplotlib import font_manager
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


def _held_at(tools: list[np.ndarray], ts: np.ndarray, target: dict, position: float, angle: float) -> float:
    """The first time some tool [T, 7] has stayed within (position, angle) of the target's pose
    for its dwell; inf if never."""
    goal, dwell = np.asarray(target["pose"], dtype=float), target.get("dwell", 0.0)
    reached = math.inf
    for tool in tools:
        turn = 2.0 * np.arccos(np.clip(np.abs(tool[:, 3:] @ goal[3:]), 0.0, 1.0))
        near = (np.linalg.norm(tool[:, :3] - goal[:3], axis=1) <= position) & (turn <= angle)
        start = None
        for t, inside in zip(ts, near):
            start = (t if start is None else start) if inside else None
            if start is not None and t - start >= dwell - 1e-6:
                reached = min(reached, float(t))
                break
    return reached


def task_annotations(problem: dict) -> tuple[list, list]:
    """(markers, highlight) for a benchmark problem: weld targets and goal poses as markers,
    goal surfaces that are obstacles highlighted (objects keep their own colors)."""
    task = problem.get("task", {})
    obstacles = {o["id"] for o in problem.get("scene", {}).get("obstacles", [])}
    markers = [g["pose"] for g in task.get("targets", [])]
    markers += [g["at"] for g in task.get("goals", {}).values() if "at" in g]
    highlight = sorted({g["on"] for g in task.get("goals", {}).values() if g.get("on") in obstacles})
    return markers, highlight


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Render a problem's scene or a plan in it.")
    parser.add_argument("problem", help="problem.json (its scene, and its task's targets and goals)")
    parser.add_argument("plan", nargs="?", help="a saved Solution; omit for the start configurations")
    parser.add_argument("--out", help=".png for an image; .gif (or a format your imageio backend writes) for a video")
    parser.add_argument("--show", action="store_true", help="play the plan in a window instead (needs a display)")
    parser.add_argument("--camera", default="iso", help=f"comma-separated presets {list(PRESETS)}")
    parser.add_argument("--eye", type=float, nargs=3, help="a custom camera position (overrides --camera)")
    parser.add_argument("--target", type=float, nargs=3, help="where the custom camera looks")
    parser.add_argument("--fov", type=float, default=Camera.fov)
    parser.add_argument("--t", type=float, default=0.0, help="time of the image (s)")
    parser.add_argument("--size", default="640x480", help="WxH per view")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--speed", type=float, default=1.0, help="video playback speed")
    parser.add_argument("--spheres", action="store_true", help="robots as collision spheres")
    parser.add_argument("--no-trace", action="store_true", help="hide the tool paths")
    parser.add_argument("--no-labels", action="store_true", help="hide the robot ids and the time")
    args = parser.parse_args(argv)

    problem = json.loads(Path(args.problem).read_text())
    plan = json.loads(Path(args.plan).read_text()) if args.plan else None
    renderer = Renderer(Scene.from_dict(problem["scene"]), spheres=args.spheres)
    if args.eye:
        camera = Camera(tuple(args.eye), tuple(args.target or renderer.center), fov=args.fov)
    else:
        camera = args.camera.split(",")
    markers, highlight = renderer.annotations(problem, plan)
    if args.show:
        renderer.show(plan, speed=args.speed, markers=markers, highlight=highlight)
        return
    if args.out is None:
        parser.error("--out or --show")
    options = dict(camera=camera, size=tuple(int(v) for v in args.size.lower().split("x")),
                   markers=markers, highlight=highlight, trace=not args.no_trace, labels=not args.no_labels)
    out = Path(args.out)
    if out.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):  # a video
        if plan is None:
            parser.error("a video needs a plan")
        print(renderer.video(plan, out, fps=args.fps, speed=args.speed, **options))
    else:
        from PIL import Image

        Image.fromarray(renderer.image(plan, args.t, **options)).save(out)
        print(out)


if __name__ == "__main__":
    main()
