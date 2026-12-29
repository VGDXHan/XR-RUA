"""Translate the simulation's shake stroke in lift_link without modifying the recording."""

import numpy as np
from scipy.signal import find_peaks

from ..l1.robot import BASIS, rotation_of
from ..tasks.cocktail.shake import Shake, shifted_recipe

__all__ = ["SimShake", "shifted_recipe", "standard_recipe"]

DEFAULT_FORWARD_MM = 400.0
CUP_RECEIVE_XYZ = (0.610, -0.075, 0.234)
# x1-vla's vla_default is three up/down strokes, unlike the five-stroke recording.
STANDARD_SHAKES = 3


def shake_peaks(tilt_deg, hz):
    return find_peaks(tilt_deg, prominence=12, distance=max(1, int(hz // 4)))[0]


def standard_recipe(recipe, kin):
    """Finish at a slow, nearly upright sample after the third stroke, then use the usual exit bridge."""
    q = np.asarray(recipe["joints"])
    t = np.asarray(recipe["timestamps_s"])
    vertical = [kin.fk_and_jacobian("left", row)[0][2, 2] for row in q]
    tilt = np.degrees(np.arccos(np.clip(vertical, -1, 1)))
    peaks = shake_peaks(tilt, recipe["fps"])
    if len(peaks) < STANDARD_SHAKES:
        raise ValueError("示教轨迹不足三次摇动")
    if len(peaks) == STANDARD_SHAKES:
        return recipe
    start, stop = peaks[STANDARD_SHAKES - 1 : STANDARD_SHAKES + 1]
    candidates = np.flatnonzero(tilt[start:stop] < 12) + start
    if not len(candidates):
        raise ValueError("第三次摇动后找不到近竖直的退出位置")
    speed = np.linalg.norm(np.gradient(q, t, axis=0), axis=1)
    end = int(candidates[speed[candidates].argmin()])
    result = recipe.copy()
    for key in ("timestamps_s", "joints", "relative_poses"):
        result[key] = recipe[key][: end + 1]
    result.update(
        duration_s=float(t[end] - t[0]),
        start_joints=result["joints"][0],
        end_joints=result["joints"][-1],
    )
    return result


class SimShake(Shake):
    """Carry the upright cup towards the pour point during the simulated stroke."""

    receive = CUP_RECEIVE_XYZ

    def _playback_paths(self, plan):
        robot = self.robot
        if not getattr(robot.device, "simulated", False):
            raise ValueError("移杯联动仅用于 MuJoCo 仿真")
        left = plan.rows[:, :6]
        right = robot.plan.cartesian(
            "right",
            robot.device.state()[7:13],
            np.array(CUP_RECEIVE_XYZ),
            BASIS.T @ rotation_of(0, 0, 0),
            "line",
            gentle=True,
        )
        if len(right) > len(left):
            raise ValueError("右手移杯时间超过摇酒时长，请复核起始位置")
        # Pad only the target. The gripper remains clamped and free-body dynamics continue.
        hold = len(left) - len(right)
        robot.log(f"摇酒同步移杯 · 右臂 {len(right)} 帧，接酒位保持 {hold} 帧")
        return {"left": left, "right": np.pad(right, ((0, hold), (0, 0)), mode="edge")}
