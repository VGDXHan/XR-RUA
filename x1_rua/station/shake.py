"""Play a recorded motion with whatever the hand holds. The other arm is independently scheduled."""

from dataclasses import replace

import numpy as np

from .. import skills
from ..config import ARMS
from ..l0.device import Paused, checkpoint
from ..l0.geometry import check_path
from ..l0.motion import Goal, plan
from ..l1.feedback import SETTLE_RAD
from ..l1.plan_view import PlanView, StationDisplay, planning_view
from ..l1.scene import JOINT_TOLERANCE
from ..tasks.cocktail.poses import Attachment, pose
from ..tasks.cocktail.shake import (
    START_STILL_RAD,
    Shake,
    build_left_shake_plan,
    stroke_candidates,
)
from .place import lowest_z

LIFTED_M = 0.02  # over the table before the recording may start


def held_tool(held, item):
    """Pivot of the held body: the middle of its straight wall, as in the recording."""
    _, local, size = held
    height = item["size"][2]
    base = (item.get("wall_height") or height) / 2
    return Attachment.from_box(pose(item["center"]) @ pose([0, 0, base - height / 2]), local, size[2], base)


def place_stroke(planner, frame, base, tool, grips, cancelled):
    """Find a reachable, clear place for the whole motion and a path to its start. Dispatches nothing."""
    last = "没有能放下整段动作的位置"
    row, world = frame.row, frame.world
    for dy, recipe in stroke_candidates(planner, base, tool, world, row, cancelled):
        try:
            start = np.asarray(recipe["start_joints"])
            way = plan(row, world, {"left": Goal(joints=(start,))}, cancelled=cancelled)
            entry = row.copy()
            entry[:6] = way.rows["left"][-1]
            stroke = build_left_shake_plan(
                recipe, entry, settings={}, exit_mode="entry",
                arm_model=planner.kin.chains["left"], gripper_targets=grips,
            ).rows[:, :6]
            check = check_path(planner.kin, world, entry, {"left": stroke})
            if check.ok:
                return recipe, float(dy)
            last = check.reason
        except ValueError as exc:
            last = str(exc)
    raise ValueError(last)


class StationShake(Shake):
    """One playback. It starts at the nearest place where the whole motion has room."""

    def __init__(self, queues, recording):
        self.queues, self.robot = queues, queues.robot
        self.recipe = self.recording = recording

    def _stop(self):
        return self.robot.live_scene.closing() or self.queues.abort.is_set()

    def _ready(self):
        """The hand still has a firm hold of something."""
        checkpoint(self.robot.cancel)
        if "left" not in self.robot.live_scene.held or self.robot.state()["left"].holding is not True:
            raise ValueError("left 没有拿稳物体，先抓稳再回放")

    def _place(self):
        """Search beside perception, on the snapshot that holds the measured grasp."""
        robot, scene = self.robot, self.robot.live_scene
        frame = scene.current()
        self.stroke_frame = frame
        held = frame.world.held["left"]
        table = frame.world.table
        if lowest_z(frame.world, "left", robot.pose("left", frame.row)) <= table.center[0, 2] + table.half[2] + LIFTED_M:
            raise ValueError("手里的物体还挨着桌面，先提起来")
        # The pivot uses the observed body centre when the earlier workspace cannot be verified.
        item = scene.pickup_items["left"]
        if item["center"] is None:
            item = {**item, "center": frame.items[held[0]]["center"]}
        tool = held_tool(held, item)
        grips = dict(robot.goals)
        if not scene.inputs:
            return place_stroke(robot.plan, frame, self.recording, tool, grips, self._stop)
        snapshot = replace(
            frame, raw=None, exposure=None, robot_mask=None, xyz=np.empty((0, 3)), colors=np.empty((0, 3)),
            items={k: {n: v for n, v in obj.items() if n != "cloud"} for k, obj in frame.items.items()},
        )

        def invalid():
            now = scene.frame
            return self._stop() or now is not None and (
                ("left" in now.world.held) != ("left" in frame.world.held)
                or np.max(np.abs(now.row[:7] - frame.row[:7])) > JOINT_TOLERANCE
            )

        try:
            return robot.graph.shake_planner(snapshot, self.recording, tool, grips, cancelled=invalid, timeout=40)
        except Paused:
            if self._stop():
                raise
            raise ValueError("规划期间持物或手臂状态改变，请重试") from None

    def _travel(self, target):
        """A free move of the held body to the start."""
        robot, row = self.robot, self.robot.device.state()
        frame = robot.live_scene.current()
        with planning_view(robot, frame, "left"):
            way = robot.graph.planner.plan(row, frame.world, {"left": Goal(joints=(target,))}, cancelled=self._stop)
        self.queues.send(row, way.rows)

    def __call__(self):
        """Go to the start, confirm it from feedback, then play the recording once."""
        self._ready()
        robot = self.robot
        self.recipe, dy = self._place()
        robot.log(f"回放起点 · 横移 {dy * 1000:.0f} mm")
        target = self.plan(robot.device.state()).start_left
        if np.max(np.abs(target - robot.device.state()[:6])) > SETTLE_RAD:
            self._travel(target)
        measured, stable = self._settled_left()
        row = robot.device.state()
        stable = stable and np.max(np.abs(measured - row[:6])) <= START_STILL_RAD
        plan = self.plan(row)
        ready, detail = self._check_start(row[:6], plan.start_left, stable=stable, phase="回放前复核")
        if not ready:
            raise ValueError(f"没有回放，未确认到达起点，{detail}")
        self._ready()  # the grip may have changed on the way
        robot.log(f"回放 · {plan.routine_name} · {len(plan.rows)} 帧 · {plan.duration_s:.1f} 秒")
        paths = {"left": plan.rows[:, :6]}
        if isinstance(robot.perception, StationDisplay):
            robot.perception.show("left", PlanView(replace(self.stroke_frame, raw=None), ("left",), paths=paths))
        self.queues.send(row, paths)


class Replay:
    def __init__(self, queues):
        self.queues = queues

    def __call__(self, arm, name, *, wait=True):
        if arm not in ARMS or type(wait) is not bool:
            raise ValueError("arm 选择 left 或 right，wait 传布尔值")
        recording = skills.recording(name)
        if arm != recording["arm"]:
            raise ValueError(f"“{name}”只录了 {recording['arm']} 手的动作，{arm} 不能回放")
        queues, device = self.queues, self.queues.robot.device

        def run():
            device.station_phase("replay")
            StationShake(queues, device.station_recording(recording))()
            device.station_phase("replayed")
            return {arm: {"status": "completed", "reason": "", "message": f"“{name}”已播放完"}}

        return queues.submit(arm, "shake", run, wait, lambda: f"播放 {name}")
