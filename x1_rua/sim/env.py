"""Deterministic 50 Hz MuJoCo backend for RUA. No SDK, ROS or cloud session."""

import os
from collections import Counter
from copy import copy
from threading import RLock

import mujoco
import numpy as np

from ..config import ARMS, HZ
from ..l0.camera import Frame
from ..l0.device import grip_start
from ..l0.teleop.robot import JointFeedback
from ..l1.robot import Robot
from ..tasks.cocktail import Cocktail
from .layouts import resolve_layout
from .scene import (
    CUP_H,
    CUP_R,
    DESK,
    DROPS,
    DT,
    EMITTER_OFFSET,
    EMITTER_SPEED,
    LEFT,
    OBJECT,
    RIGHT,
    STROKE,
    TABLE_Z,
    build_model,
)
from .shake import DEFAULT_FORWARD_MM, SimShake, shifted_recipe, standard_recipe

SIM_INSTRUCTION = "左手拿起雪克壶，右手拿起透明塑料杯。把酒摇匀后倒进杯里，再把壶和杯子放回桌上"
PHASES = {"replay": "shake", "replayed": "align", "pour": "pour"}  # stages of a run by what the station reports


class SimClock:
    """Let wait(), settling and preparation consume simulated time."""

    def __init__(self, env):
        self.env = env
        self.stopped = False

    def is_set(self):
        return self.stopped

    def set(self):
        self.stopped = True

    def monotonic(self):
        return self.env.tick / HZ

    def wait(self, seconds):
        ticks = max(int(seconds > 0), round(seconds * HZ))
        if self.env.realtime is not None:
            return self.env.realtime.wait(ticks)
        for _ in range(ticks):
            if self.stopped:
                break
            self.env.step()
        return self.stopped


class CocktailEnv:
    # This is an active feedback stream for Robot and Cocktail. No hardware methods.
    live = True
    simulated = True
    stroke = 2 * STROKE

    def __init__(
        self,
        *,
        shaker_xy=None,
        start_joints=None,
        cup_xy=None,
        layout="default",
        obstacle_style="barware-v1",
        log=print,
        shake_forward_mm=DEFAULT_FORWARD_MM,
    ):
        self.start_joints = np.zeros(6) if start_joints is None else np.asarray(start_joints,dtype=float)
        self.shake_forward_mm = float(shake_forward_mm)
        self.shake_recipe = None
        self.layout = layout
        preset = resolve_layout(layout, replay=obstacle_style == "boxes")
        if shaker_xy is None:
            shaker_xy = np.array(preset.shaker) / 1000
        if cup_xy is None:
            cup_xy = np.array(preset.cup) / 1000
        boxes = [(name, box) for name, box in (("barrier", preset.left), ("cup_barrier", preset.right)) if box]
        boxes.extend((f"extra_barrier_{i}", box) for i, box in enumerate(preset.extra))
        if obstacle_style not in ("boxes", "barware-v1"):
            raise ValueError("未知桌面障碍版本")
        self.obstacle_style = obstacle_style
        barware = bool(boxes) and obstacle_style == "barware-v1"
        self.model = build_model(shaker_xy, cup_xy, boxes=boxes, barware=barware, service=preset.service)
        self.barriers = {
            i: g.name for i in range(self.model.ngeom)
            if (g := self.model.geom(i)).contype[0] == DESK
            and g.name.startswith(("barrier", "cup_barrier", "extra_barrier_", "ware_"))
        }
        self.data = mujoco.MjData(self.model)
        self.cameras = self
        self.log = log
        self._renderers = {}
        self.lock = RLock()
        self.realtime = None
        self.queues = None
        self.preview_paths = None
        self._limits = self.model.actuator_ctrlrange[np.r_[0:6, 8:14]]
        self._drop_ids = np.array([self.model.body(f"drop{i}").id for i in range(DROPS)])
        self._bead_ids = np.array([self.model.geom(f"bead{i}").id for i in range(DROPS)])
        self.reset()

    def reset(self):
        if self.realtime is not None:
            raise RuntimeError("请先结束实时仿真")
        self.callback = None
        self.station_snapshot = None
        m, d = self.model, self.data
        mujoco.mj_resetData(m, d)
        m.body_gravcomp[self._drop_ids] = 1
        m.geom_rgba[self._bead_ids, 3] = 0
        self.stage, self.tick = "ready", 0
        self.still_ticks = 0
        self.dispensed, self.open_spout = 0, False
        self.collisions = Counter()
        self.touching = set()
        self.command = np.zeros(14)
        self.command.reshape(2,7)[:,:6] = self.start_joints
        self.command[[6, 13]] = 1
        d.qpos[:16] = d.ctrl[:] = self._ctrl(self.command)
        mujoco.mj_step(m, d, nstep=100)
        mujoco.mj_forward(m, d)
        self.clock = SimClock(self)
        self.robot = Robot(self, SIM_INSTRUCTION, self.clock, None, self.log, lambda *_: None)
        self.task = Cocktail(SIM_INSTRUCTION, self.robot, shake_type=SimShake)
        if self.shake_recipe is None:
            kin = self.robot.plan.kin
            short = standard_recipe(self.task.shake.recipe, kin)
            self.shake_recipe = shifted_recipe(short, kin, self.shake_forward_mm)
        self.task.shake.recipe = self.shake_recipe
        return self.state()

    def _ctrl(self, action):
        if action.shape != (14,) or not np.all(np.isfinite(action)):
            raise ValueError("Expected 14 finite targets")
        q = action.reshape(2, 7)
        if not np.all((q[:, 6] >= 0) & (q[:, 6] <= 1)):
            raise ValueError("Gripper targets must be in [0,1]")
        joints = q[:, :6].ravel()
        if np.any(joints < self._limits[:, 0] - 1e-9) or np.any(joints > self._limits[:, 1] + 1e-9):
            raise ValueError("Joint target outside the X1 limits")
        return np.column_stack((q[:, :6], q[:, 6] * STROKE, -q[:, 6] * STROKE)).ravel()

    def state(self):
        with self.lock:
            q = self.data.qpos[:16].copy().reshape(2, 8)
        opening = np.clip((q[:, 6] - q[:, 7]) / (2 * STROKE), 0, 1)
        return np.column_stack((q[:, :6], opening)).ravel()

    def feedback_revision(self):
        return self.tick

    def joint_feedback(self, side):
        with self.lock:
            return JointFeedback(
                self.state().reshape(2, 7)[ARMS.index(side), :6], round(self.data.time * 1e9)
            )

    def gripper_frames(self, side):
        return ()  # no effort is measured here

    def bind_station(self, robot, task):
        self.robot, self.task = robot, task

    def station_recording(self, recording):
        """The stroke of the simulated vessel: three times up and down, farther from the robot."""
        kin = self.robot.plan.kin
        return shifted_recipe(standard_recipe(recording, kin), kin, self.shake_forward_mm)

    def station_phase(self, phase):
        with self.lock:
            self.stage = PHASES[phase]
            if phase == "pour":
                self.open_spout = True

    def begin(self, cancel, *, constraints):
        if cancel is not self.clock or constraints is not self.task.constraints:
            raise ValueError("仿真任务必须使用本环境的时钟和约束")
        self.gripper_targets = {}

    def start_stream(self, paths):
        if self.preview_paths is not None:
            with self.lock:
                self.preview_paths.update({arm: path.copy() for arm, path in paths.items()})

    def send_tick(self, targets, grips):
        with self.lock:
            action = self.command.copy().reshape(2, 7)
            for side, joints in targets.items():
                action[ARMS.index(side), :6] = joints
            for side, goal in grips.items():
                action[ARMS.index(side), 6] = goal
            self.gripper_targets.update(grips)
            self.step(action.ravel())

    def end(self):
        if self.queues is not None:
            self.queues.close()
            self.queues = None
        with self.lock:
            self.open_spout = False

    def hold(self, arms):
        """Latch moving arms to their measured joints so an aborted move stops pushing."""
        if not arms:
            return
        with self.lock:
            action = self.command.copy().reshape(2, 7)
            measured = self.state().reshape(2, 7)
            limits = self._limits.reshape(2, 6, 2)
            for side in arms:
                k = ARMS.index(side)
                action[k, :6] = np.clip(measured[k, :6], limits[k, :, 0], limits[k, :, 1])
            self.command = action.ravel()
            self.data.ctrl[:] = self._ctrl(self.command)

    def execute(self, paths, grips=None, *, monitor=None):
        """RUA paths carry six joint targets per arm. Other controls remain latched."""
        grips = grips or {}
        start = grip_start(paths)
        least = start + round(0.75 * HZ) if grips else 0
        i = 0
        # A followed path can be replaced while it runs. Read its length and rows every tick.
        try:
            while i < max(least, *map(len, paths.values()), 0):
                if self.clock.is_set():
                    raise InterruptedError("Simulation stopped")
                # Merge only this controller's targets into the latest command. The
                # condition in step releases the lock while both arms await one tick.
                with self.lock:
                    if self.queues and self.queues.abort.is_set():
                        raise ValueError("并行动作已取消")
                    if i == 0 and self.preview_paths is not None:
                        # Keep the latest planned segment per arm for the separate display replica.
                        for side, path in paths.items():
                            self.preview_paths[side] = path.copy()
                    action = self.command.copy().reshape(2, 7)
                    for side, path in paths.items():
                        if i < len(path):
                            if monitor:
                                monitor(side, self.joint_feedback(side), path[max(0, i - 1)])
                            action[ARMS.index(side), :6] = path[i]
                    for side, goal in grips.items() if i >= start else ():
                        k = ARMS.index(side)
                        action[k, 6] = self.task.constraints.gripper_target(side, action[k, 6], goal, 1 / HZ)
                    self.step(action.ravel())
                i += 1
            return i
        except BaseException:
            if i > 0 and paths:
                self.hold(paths)
            raise

    def _emit(self):
        # A sealed shaker stores a finite dose and opens when a pour begins. Then parcels leave
        # the measured spout along its axis, regardless of the cup position.
        d, m = self.data, self.model
        axis = d.body("shaker").xmat.reshape(3, 3)[:, 2]
        if axis[2] > 0.035:
            return
        i = self.dispensed
        j = d.joint(m.body_jntadr[self._drop_ids[i]])
        j.qpos[:3] = d.site("spout").xpos + EMITTER_OFFSET * axis
        j.qvel[:3] = EMITTER_SPEED * axis
        m.body_gravcomp[self._drop_ids[i]] = 0
        m.geom_rgba[self._bead_ids[i], 3] = 1
        self.dispensed += 1

    def step(self, action=None, *, open_spout=None):
        """Advance 20 ms. Action is [left q1..q6, opening, right q1..q6, opening]."""
        with self.lock:
            if action is not None:
                action = np.asarray(action, dtype=float)
                self.data.ctrl[:] = self._ctrl(action)
                self.command = action.copy()
            if open_spout is not None:
                self.open_spout = bool(open_spout)
            if self.realtime is None:
                self._advance()
            else:
                self.realtime.wait(1)
            return self.state()

    def _advance(self):
        if self.open_spout and self.dispensed < DROPS and self.tick % 3 == 0:
            self._emit()
        mujoco.mj_step(self.model, self.data, nstep=round(1 / (HZ * DT)))
        self.tick += 1
        velocity = np.abs(self.data.qvel[:16].reshape(2, 8))
        still = velocity[:, :6].max() < 0.02 and velocity[:, 6:].max() < 0.001
        self.still_ticks = self.still_ticks + 1 if still else 0
        if self.data.warning.number.any():
            raise RuntimeError("MuJoCo numerical warning")
        self._check_contact()
        scene = getattr(self.queues, "scene", None)
        if scene is not None:
            scene.update_body(self.state(), self.data.time)
        if self.callback:
            self.callback(self)

    def _check_contact(self):
        m, d = self.model, self.data
        touching = set()
        for pair in d.contact.geom:
            a, b = pair
            kinds = {m.geom_contype[a], m.geom_contype[b]}
            if not ({LEFT, RIGHT} & kinds) and kinds != {OBJECT}:
                if OBJECT in kinds:
                    obj, surface = (a, b) if m.geom_contype[a] == OBJECT else (b, a)
                    if surface in self.barriers:
                        self.collisions[(self.barriers[surface], m.body(m.geom_bodyid[obj]).name)] += 1
                continue
            if OBJECT in kinds and len(kinds) == 2:
                if m.geom_contype[a] == OBJECT:
                    a, b = b, a
                arm, prop = m.geom(a).name, m.body(m.geom_bodyid[b]).name
                if arm.endswith(("_pad", "_mount")) and (arm.startswith("left_") == (prop == "shaker")):
                    touching.add(arm)
                    continue
            self.collisions[
                tuple(
                    sorted(
                        m.body(m.geom_bodyid[g]).name if m.geom_bodyid[g] else m.geom(g).name for g in pair
                    )
                )
            ] += 1
        self.touching = touching

    def held(self, side):
        prop, half = ("shaker", 0.092) if side == "left" else ("cup", CUP_H / 2)
        above = self.data.body(prop).xpos[2] > TABLE_Z + half + 0.02
        return bool(
            above and all(f"{side}_arm_gripper_{finger}_pad" in self.touching for finger in ("left", "right"))
        )

    def on_table(self):
        with self.lock:
            supported = set()
            for a, b in self.data.contact.geom:
                for surface, obj in ((a, b), (b, a)):
                    if self.model.geom(surface).name in ("table", "mat"):
                        supported.add(self.model.body(self.model.geom_bodyid[obj]).name)
            return all(
                name in supported and self.data.body(name).xmat[8] > 0.99
                for name in ("shaker", "cup")
            )

    def placed(self):
        """The repeat-motion guard also checks finger opening."""
        with self.lock:
            return self.on_table() and bool(np.all(self.state()[[6, 13]] > 0.95))

    def completion(self):
        with self.lock:
            moving = self.queues and any(not job.done() for job in self.queues.jobs.values())
            checks = {
                "poured": self.in_cup() >= 0.9 * DROPS,
                "on_table": self.on_table(),
                "hands_stopped": not moving and self.still_ticks >= round(0.1 * HZ),
            }
            # end() releases the active queue, but the task retains its evidence.
            queues = getattr(self.task, "queues", None)
            if hasattr(queues, "return_checks"):
                checks.update(queues.return_checks())
            return checks

    def in_cup(self):
        cup = self.data.body("cup")
        local = (self.data.xpos[self._drop_ids[: self.dispensed]] - cup.xpos) @ cup.xmat.reshape(3, 3)
        return int(
            np.count_nonzero((np.linalg.norm(local[:, :2], axis=1) < CUP_R) & (abs(local[:, 2]) < CUP_H / 2))
        )

    def render_copy(self):
        """Independent render buffers so OpenGL never holds the physics lock."""
        replica = copy(self)
        # state() on the completed snapshot must not queue behind live physics.
        replica.lock = RLock()
        replica.model = copy(self.model)
        replica.data = mujoco.MjData(replica.model)
        replica._renderers = {}
        self.snapshot(replica)
        return replica

    def snapshot(self, replica):
        # Wait for any reader of the replica before taking the physics lock.
        with replica.lock, self.lock:
            mujoco.mj_copyData(replica.data, self.model, self.data)
            replica.model.geom_rgba[:] = self.model.geom_rgba
            replica.model.body_gravcomp[:] = self.model.body_gravcomp
            replica.dispensed, replica.stage, replica.tick = self.dispensed, self.stage, self.tick
            if self.preview_paths is not None:
                replica.preview_paths = self.preview_paths.copy()

    def body_ids(self, camera, width, height):
        """Map segmented geom pixels to bodies. Other object types keep the -1 sentinel."""
        ids, kinds = self.render(camera, width, height, segmentation=True).transpose(2, 0, 1)
        # Comparing directly with a pybind enum invokes Python for every pixel.
        geom = kinds == int(mujoco.mjtObj.mjOBJ_GEOM)
        bodies = np.full_like(ids, -1)
        bodies[geom] = self.model.geom_bodyid[ids[geom]]
        return bodies

    def render(self, camera="overview", width=960, height=540, depth=False, *, segmentation=False):
        # Blending neighbouring colour-coded IDs can produce nonexistent IDs.
        # Sample depth and segmentation at the same pixel centres, without MSAA.
        sensor = depth or segmentation
        key = (width, height, sensor)
        if key not in self._renderers:
            quality = self.model.vis.quality
            samples = quality.offsamples
            try:
                if sensor:
                    quality.offsamples = 0
                self._renderers[key] = mujoco.Renderer(self.model, height, width)
            finally:
                quality.offsamples = samples
        renderer = self._renderers[key]
        renderer.update_scene(self.data, camera=camera)
        if os.getenv("MUJOCO_GL") == "osmesa":
            # The head RGB input retains the same lighting used for reference
            # matching. Shadow maps have no effect on measured depth.
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = (
                camera not in ("left_wrist", "right_wrist") and not sensor
            )
        if depth:
            renderer.enable_depth_rendering()
        elif segmentation:
            renderer.enable_segmentation_rendering()
        try:
            return renderer.render()
        finally:
            if depth:
                renderer.disable_depth_rendering()
            elif segmentation:
                renderer.disable_segmentation_rendering()

    def frame(self, cam, geometry=True):
        w, h = 640, 360
        cam_id = self.model.camera(cam).id
        fx = h / 2 / np.tan(np.radians(self.model.cam_fovy[cam_id]) / 2)
        k = np.array([[fx, 0, w / 2], [0, fx, h / 2], [0, 0, 1]])
        pose = np.eye(4)
        pose[:3, 3] = self.data.cam_xpos[cam_id]
        pose[:3, :3] = self.data.cam_xmat[cam_id].reshape(3, 3) @ np.diag([1, -1, -1])
        return Frame(
            self.render(cam, w, h),
            self.data.time,
            k,
            pose,
            self.render(cam, w, h, True) if geometry and cam == "head" else None,
        )

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
