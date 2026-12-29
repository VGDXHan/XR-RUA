"""Shared station tools. Sensors and actuator feedback are the only physical evidence."""

from ..agent.tools import Effect
from ..agent.types import Verdict
from ..config import ARMS
from ..l1.feedback import confirm_rest
from ..tasks.base import Task
from ..tasks.catalog import COCKTAIL
from .motion import Motion
from .pour import Pour
from .shake import Replay


class StationTask(Task):
    """The policy selects and combines handbooks while the station executes individual tools."""

    spec = COCKTAIL
    skilled = True
    supports_monitor = True
    kernel_proxy = "rua_harness.benches.robotwin.station"
    enabled_tools = frozenset({
        "find", "goto", "gripper", "grasp", "pour", "shake",
        "motion_status", "find_result", "tracked_object",
    })

    def __init__(self, instruction, robot):
        super().__init__(instruction, robot)
        self.device = robot.device
        if bind := getattr(self.device, "bind_station", None):
            bind(robot, self)

    def setup(self, kernel, robot):
        super().setup(kernel, robot)
        self.device.queues = self.queues = Motion(robot)
        robot.api.register("grasp", self.queues.grasp, Effect.MOTION)
        robot.api.register("pour", Pour(self.queues), Effect.MOTION, skill="pour")
        robot.api.register("shake", Replay(self.queues), Effect.MOTION, skill="shake")
        robot.api.register("motion_status", self.queues.motion_status, Effect.OBSERVE)
        self.finds = self.queues.scene.finds
        robot.api.register("find_result", self.finds.result, Effect.OBSERVE)
        robot.api.bind("find", self.queues.scene.find)
        robot.api.register("tracked_object", self.queues.scene.tracked_object, Effect.OBSERVE)
        for name in ("goto", "gripper"):
            robot.api.bind(name, getattr(self.queues, name))
        robot.graph.bind(robot)

    def progress(self, robot, state, scene):
        """What was done, where things came from and what the hands hold. The model decides what that means."""
        q = self.queues
        held = {arm: q.label(body[0]) for arm, body in q.scene.held.copy().items()}

        def positions(values):
            return "，".join(
                f"{q.label(key)} ({', '.join(f'{v:.3f}' for v in center)})" for key, center in values.items() if center is not None
            )

        homes = q.scene.homes.copy()
        lines = ["做过的动作：" + ("" if q.done else "无"), *q.done]
        if doing := [line() for line in q.doing.copy()]:
            lines += ["还在做或排队：", *doing]
        if homes:
            lines.append("最初拿起前的位置（中心）：" + positions(homes))
            lines.append("最近拿起前的位置（中心）：" + positions(q.scene.last_homes.copy()))
        if state is not None:
            for arm in ARMS:
                if arm in held and state[arm].holding is not True:
                    held[arm] += "（绑定仍在，实测未确认持物）"
                elif arm not in held and state[arm].holding is True:
                    held[arm] = "实测有接触，物体未识别"
                elif arm not in held and state[arm].holding is None:
                    held[arm] = "持物情况未确认"
        if physical := getattr(self.device, "physical", None):
            lines.extend(physical.alerts())
        return "\n".join([*lines, "手里：" + "，".join(f"{arm} {held.get(arm, '空')}" for arm in ARMS)])

    def close(self, summary):
        """Accept the current pose and grasp once both arms are at rest."""
        try:
            confirm_rest(self.device, ARMS, self.robot.cancel)
        except ValueError as exc:
            return f"{exc}，等停稳再结束。"
        return ""

    def evaluate(self):
        scene = self.queues.scene
        return Verdict.UNKNOWN, {
            "actions": self.queues.done.copy(),
            "max_tilt_deg": {self.queues.label(key): tilt for key, tilt in scene.tilts.items()},
        }
