"""Cocktail instructions and task-local Python tools."""

import numpy as np
from rua_harness.kernel.host import CallFailed

from ...agent.tools import Effect
from ...agent.types import Verdict
from ...l0.geometry import check_path
from ...l0.planner import rotation_error
from ..base import Task
from ..catalog import COCKTAIL
from .constraints import ShakeOnce, ShakeReadiness
from .poses import Attachment, pour_path, tilt_target
from .shake import Shake

DONE = "COCKTAIL_DONE"
TASK_CONSTRAINTS = (ShakeOnce(), ShakeReadiness(max_opening=0.90))


class Cocktail(Task):
    spec = COCKTAIL
    targets = ("雪克壶", "透明塑料杯")
    proxy = """
    def prepare_shake(self):
        return robot._call("task.prepare_shake", (), {})
    def shake(self):
        return robot._call("task.shake", (), {})
"""

    def __init__(
        self, instruction, robot, *, constraints=TASK_CONSTRAINTS, shake_type=Shake
    ):
        super().__init__(instruction, robot, constraints)
        self.shake = shake_type(robot, self.constraints)
        self.pour_peak = 0.0
        self.release_openings = None
        robot.after_motion = self.observe

    def setup(self, kernel, robot):
        # Scope these RPCs to this task's kernel. Leave the RoboTwin proxy unchanged.
        robot.api.register("task.prepare_shake", self.shake.prepare, Effect.MOTION)
        robot.api.register("task.shake", self.shake, Effect.MOTION)
        if not robot.graph and not getattr(robot.device, "simulated", False):
            self.proxy += """
    def tilt(self, angle, *, dry_run=True):
        return robot._call("task.tilt", (angle,), dict(dry_run=dry_run))
"""
            robot.api.register("task.tilt", self.tilt, Effect.MOTION)
        super().setup(kernel, robot)

    def tilt(self, angle, *, dry_run=True):
        """Turn about the held shaker centre. Never infer a dose or an empty vessel."""
        robot = self.shake.robot
        scene = robot.live_scene
        if not self.shake.completed or not scene:
            raise ValueError("倾倒需要完成摇酒并保留持物场景")
        if type(dry_run) is not bool or type(angle) not in (int, float):
            raise ValueError("angle 用度数，dry_run 用布尔值")
        frame = scene.fresh()
        held = frame.world.held
        if not all(a in held for a in ("left", "right")):
            raise ValueError("请确认壶和杯均已绑定")
        row = robot.device.state()
        tool = Attachment.measured(held["left"], robot.pose("left", row))
        cup = Attachment.measured(held["right"], robot.pose("right", row))
        cup_top = cup.origin[:3, 3] + cup.origin[:3, 2] * held["right"][2][2] / 2
        target = tilt_target(tool, cup_top, angle)
        path = pour_path(robot.plan, row, tool, target, gentle=True)
        check = check_path(robot.plan.kin, frame.world, row, {"left": path})
        if not check.ok:
            raise ValueError(check.reason)
        end = robot.plan.fk("left", path[-1])
        if not dry_run:
            state = robot.state()
            if any(state[a].holding is not True for a in held):
                raise ValueError("未确认双手持稳")
            robot.run_path({"left": path})
            end = robot.pose("left", robot.device.state())
            if (np.linalg.norm(end[:3, 3] - target[:3, 3]) > .008
                    or np.linalg.norm(rotation_error(end[:3, :3], target[:3, :3])) > .06):
                raise CallFailed("Blocked", "倾转后未确认到位，请复核持物姿态")
        body = tool.body_at(end)
        top = body[:3, 3] + body[:3, 2] * held["left"][2][2] / 2
        return {
            "dry_run": dry_run,
            "tilt_deg": float(np.degrees(np.arccos(np.clip(body[2, 2], -1, 1)))),
            "shaker_top": top.tolist(),
            "cup_top": cup_top.tolist(),
            "clearance": check.clearance,
        }

    def observe(self, state, grips):
        self.shake.reset_preparation()
        # X1-VLA uses left wrist J6 for the pour. This is only execution evidence.
        if self.shake.completed:
            self.pour_peak = max(self.pour_peak, abs(float(state[5])))

    def stage(self, robot, state, scene):
        """Current work only. A stage never constitutes evidence of task success."""
        if self.shake.completed:
            if self.pour_peak < 0.8:
                return 5
            if abs(state.left.joints[5]) >= 0.8:
                return 6
            if self.release_openings or all(state[a].gripper > .9 for a in ("left", "right")):
                return 8
            return 7
        if self.shake.prepared_turn is not None:
            return 4
        if self.shake.attempted:
            return 3
        measured = {k for k, (_, _, found) in robot.records.measurements.items() if found}
        if scene and robot.live_scene:
            measured.update(item["label"] for item in scene.items.values()
                            if item.get("visible") or item.get("attached"))
        if all(state[a].holding is True for a in ("left", "right")):
            return 2  # Contact alone does not establish a successful lift.
        return 2 if measured.issuperset(self.targets) else 1

    def evaluate(self):
        return Verdict.UNKNOWN, {
            "playback_completed": self.shake.completed,
            "release_openings": self.release_openings,
            "pour_peak_rad": self.pour_peak,
            "volume_confirmed": False,
        }

    def handoff(self, output, robot):
        if not robot.device.live or output.strip() != DONE:
            return "", False
        if not self.shake.completed:
            return "尚未完成摇酒。", False
        state = robot.state()
        if not all(state[s].gripper > 0.6 for s in ("left", "right")):
            return "请放稳壶和杯并松开双爪。", False
        self.release_openings = {
            side: float(state[side].gripper) for side in ("left", "right")
        }
        if self.pour_peak < 0.8:
            return "模型报告已放回，未观测到典型倒酒转腕，倒酒结果未确认。", True
        return "模型报告已放回，双夹爪已张开。请从画面核对倒酒结果。", True
