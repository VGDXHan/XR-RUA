"""Deterministic reference policy using RUA actions and measured simulation results."""

from dataclasses import asdict

import numpy as np

from ..config import HZ
from .scene import DROPS
from .shake import STANDARD_SHAKES, shake_peaks

STAGES = {
    "pick": "抓取雪克壶",
    "cup": "抓取透明杯",
    "prepare": "进入起摇位",
    "shake": "摇酒",
    "align": "对准杯口",
    "pour": "倾倒",
    "return": "扶正与移回",
    "release": "放回桌面",
}


class Trace:
    """Record full physics poses for playback, so rendering cannot change control timing."""

    def __init__(self, pour_offset):
        self.frames = []
        self.markers = {}
        self.pour_offset_mm = 1000 * pour_offset
        self.error = None

    def record(self, env):
        d = env.data
        self.markers.setdefault(env.stage, len(self.frames))
        self.frames.append(
            {
                "qpos": d.qpos.copy(),
                "command": env.command.copy(),
                "state": env.state(),
                "shaker": d.body("shaker").xpos.copy(),
                "cup": d.body("cup").xpos.copy(),
                "cup_axis": d.body("cup").xmat.reshape(3, 3)[:, 2].copy(),
                "axis": d.body("shaker").xmat.reshape(3, 3)[:, 2].copy(),
                "holding": [env.held("left"), env.held("right")],
                "open_spout": env.open_spout,
                "released": env.dispensed,
                "caught": env.in_cup(),
                "collisions": env.collisions.total(),
            }
        )

    def arrays(self):
        return {k: np.array([frame[k] for frame in self.frames]) for k in self.frames[0]}

    def report(self, env):
        a = self.arrays()
        shake = slice(self.markers.get("shake", 0), self.markers.get("align", 0))
        tilt = np.degrees(np.arccos(np.clip(a["axis"][shake, 2], -1, 1)))
        peaks = shake_peaks(tilt, HZ)
        joints = a["state"][shake, :6]
        cup = a["cup"][shake]
        cup_tilt = np.degrees(np.arccos(np.clip(a["cup_axis"][shake, 2], -1, 1)))
        delta = np.abs(np.diff(a["command"][shake], axis=0)).reshape(-1, 2, 7)
        overlap = (delta[:, :, :6].max(axis=2) > 1e-6).all(axis=1)
        lo, hi = env.robot.plan.kin.limits("left")
        margins = np.minimum(joints - lo, hi - joints)
        checks = env.completion()
        shake_tool = getattr(env.task, "shake", None)
        receive = shake_tool.receive if shake_tool else None  # only the legacy queue moves the cup during the stroke
        held = bool(len(joints) and np.all(a["holding"][shake]))
        return {
            "success": all(checks.values()),
            **checks,
            "error": self.error,
            "duration_s": len(self.frames) / HZ,
            "stages_s": {k: t / HZ for k, t in self.markers.items()},
            "held_during_shake": held,
            "shake_cycles": len(peaks),
            "shake_target_cycles": STANDARD_SHAKES,
            "shake_both_moving_s": int(overlap.sum()) / HZ,
            "shake_cup_max_tilt_deg": float(cup_tilt.max()) if len(cup) else None,
            "receive_xyz": receive,
            "shake_cup_end_error_mm": (
                float(np.linalg.norm(cup[-1] - receive) * 1000) if len(cup) and receive is not None else None
            ),
            "layout": env.layout,
            "obstacle_style": env.obstacle_style,
            "routing": asdict(env.robot.plan.options),
            "shake_forward_mm": env.shake_forward_mm,
            "shake_x_range_m": (
                [float(a["shaker"][shake, 0].min()), float(a["shaker"][shake, 0].max())]
                if len(joints)
                else []
            ),
            "shake_min_margin_rad": margins.min(axis=0).round(5).tolist() if len(joints) else [],
            "shake_z_range_m": float(np.ptp(a["shaker"][shake, 2])) if len(joints) else None,
            "collisions": {" / ".join(pair): n for pair, n in env.collisions.items()},
            "dose": DROPS,
            "dispensed": env.dispensed,
            "in_cup": env.in_cup(),
            "pour_offset_mm": self.pour_offset_mm,
            "returned": checks["on_table"] and bool(env.dispensed) and all(
                checks.get(key, True) for key in ("hands_open", "hands_retracted", "arms_home")
            ),
        }


class MissedGrasp(RuntimeError):
    pass


def run_demo(env, *, pour_offset=0.0):
    """Reference pose script. No teleporting props, grasp constraints or forced successes."""
    r, shake = env.robot, env.task.shake
    trace = Trace(pour_offset)
    env.callback = trace.record

    def stage(key):
        env.stage = key
        r.records.turn += 1
        env.log(f"{env.tick / HZ:5.2f} s  {STAGES[key]}")

    def move(side, xyz, roll=0, path="line"):
        r.goto(side, xyz, pitch=0, yaw=0, roll=roll, path=path)

    def require(*sides):
        for side in sides:
            if not env.held(side):
                raise MissedGrasp(f"{side} 未确认双指接触并离桌，停止后续动作")

    try:
        stage("pick")
        move("left", (0.694, 0.298, 0.217))
        r.gripper("left", 0.40)
        move("left", (0.694, 0.298, 0.28))
        require("left")

        stage("cup")
        move("right", (0.728, -0.258, 0.180))
        r.gripper("right", 0.42)
        move("right", (0.728, -0.258, 0.245))
        require("left", "right")

        stage("prepare")
        status = shake.prepare()
        if not status.startswith("已到起摇位"):
            raise MissedGrasp(status)
        require("left", "right")

        stage("shake")
        shake()
        require("left", "right")

        stage("align")
        target = (0.61 + pour_offset, 0.082, 0.372)
        move("left", target, path="swing")
        require("left", "right")

        stage("pour")
        move("left", target, roll=94)
        require("left", "right")
        env.open_spout = True
        r.wait(100)
        env.open_spout = False
        require("left", "right")

        stage("return")
        move("left", target)
        move("left", (0.694, 0.298, 0.285))
        move("right", (0.728, -0.258, 0.244))

        stage("release")
        move("left", (0.694, 0.298, 0.219))
        r.gripper("left", 1)
        move("left", (0.49, 0.268, 0.22))
        move("right", (0.728, -0.258, 0.183))
        r.gripper("right", 1)
        move("right", (0.49, -0.266, 0.2))
        r.wait(20)
    except MissedGrasp as exc:
        trace.error = str(exc)
    finally:
        env.callback = None
        env.open_spout = False
    return trace
