"""Cocktail task tool and recorded left-arm trajectory planning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import product

import numpy as np
from rua_harness.kernel.host import CallFailed
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from ...config import HZ
from ...l0.device import checkpoint
from ...l0.geometry import check_path
from ...l0.kinematics import X1BimanualKinematics
from ...l0.planner import interpolate, rotation_error
from ...l1.feedback import FEEDBACK_WAIT_S, SETTLE_RAD, FeedbackClock
from ...skills import recording
from .poses import FLANGE_TCP, Attachment

SCHEMA = "x1_shake_routine_v1"
DEFAULT_FPS = 30.0
MIN_SAMPLES = 10
MIN_DURATION_S = 0.3
MAX_DURATION_S = 30.0
MIN_SPEED_SCALE = 0.5
MAX_SPEED_SCALE = 2.0

# Empirical mean left-arm pose across 17 real X1 bartender rollouts at the shake -> move_to_cup transition.
DEFAULT_SHAKE_EXIT_LEFT = np.array([-0.1725, 0.7635, -0.9338, 0.3461, 0.0109, -0.1271], dtype=float)
EXIT_WORKSPACE_RADIUS_RAD = 0.90

DEFAULT_PLAYBACK_MODE = "canonical_bridge"
JOINT_INSET_RAD = 0.055
# Capture range of the short entry bridge, independent of ordinary move settling.
START_JOINT_RAD = np.radians(10)  # the position below decides (user, 2026-12-24)
START_POSITION_M = 0.016
START_ROTATION_RAD = np.radians(10)
START_STILL_RAD = 0.005
IDLE_PAD_S = 0.10
IK_MAX_POS_ERROR_M = 0.010
IK_MAX_ROT_ERROR_RAD = 0.06
IK_MAX_STEP_RAD = 0.18
BRIDGE_MAX_SPEED_RAD_S = 1.35
BRIDGE_MAX_ACCEL_RAD_S2 = 4.0
BRIDGE_MIN_DURATION_S = 0.25
# The recording was made close to the robot. A body that sits deeper in the hand folds J2 too far there.
FORWARD_MM = (0, 300, 350, 400)


@dataclass(frozen=True)
class LeftShakePlan:
    routine_id: str
    routine_name: str
    mode: str  # 'relative_ee' | 'canonical_bridge'
    mode_label: str
    fallback_reason: str | None
    send_fps: int
    speed_scale: float
    effective_speed_scale: float
    rows: np.ndarray  # [M, 14] absolute targets (left moving, right & both grippers held)
    duration_s: float
    entry_bridge_s: float
    core_s: float
    exit_bridge_s: float
    max_ik_pos_err_m: float
    max_ik_rot_err_rad: float
    entry_left: np.ndarray
    start_left: np.ndarray
    exit_left: np.ndarray

    def summary(self):
        return dict(
            routine_id=self.routine_id,
            routine_name=self.routine_name,
            mode=self.mode,
            mode_label=self.mode_label,
            fallback_reason=self.fallback_reason,
            send_fps=self.send_fps,
            speed_scale=round(float(self.speed_scale), 3),
            effective_speed_scale=round(float(self.effective_speed_scale), 3),
            frames=int(len(self.rows)),
            duration_s=round(float(self.duration_s), 3),
            entry_bridge_s=round(float(self.entry_bridge_s), 3),
            core_s=round(float(self.core_s), 3),
            exit_bridge_s=round(float(self.exit_bridge_s), 3),
            max_ik_pos_err_m=round(float(self.max_ik_pos_err_m), 5),
            max_ik_rot_err_rad=round(float(self.max_ik_rot_err_rad), 5),
            left_gripper_cmd=round(float(self.rows[0, 6]), 4),
            right_gripper_cmd=round(float(self.rows[0, 13]), 4),
        )


def solve_ik_step(
    arm_model,
    q_init,
    p_des,
    r_des,
    lower,
    upper,
    *,
    q_ref=None,
    max_iters=14,
    pos_tol=1e-4,
    rot_tol=1e-3,
    damping=2e-3,
):
    """Continuous damped Gauss-Newton 6-DOF IK initialized at ``q_init`` within ``[lower, upper]``."""
    q = np.clip(np.asarray(q_init, dtype=float).copy(), lower, upper)
    ref = q.copy() if q_ref is None else np.clip(np.asarray(q_ref, dtype=float).copy(), lower, upper)
    weights = np.array([1.0, 1.0, 1.0, 0.35, 0.35, 0.35], dtype=float)
    reg_w = 0.015
    lam = float(damping)
    pos_err = rot_err = float("inf")

    def evaluate(candidate):
        t, j = arm_model.fk_and_jacobian(candidate)
        ep = p_des - t[:3, 3]
        er = Rotation.from_matrix(r_des @ t[:3, :3].T).as_rotvec()
        err = np.concatenate((ep, er))
        pose_cost = float(np.dot(weights * err, weights * err))
        reg_cost = float((reg_w**2) * np.dot(candidate - ref, candidate - ref))
        return t, j, err, float(np.linalg.norm(ep)), float(np.linalg.norm(er)), pose_cost + reg_cost

    _, jac, err, pos_err, rot_err, cost = evaluate(q)

    for _ in range(max_iters):
        if pos_err <= pos_tol and rot_err <= rot_tol:
            break
        jw = jac * weights[:, None]
        ew = err * weights
        lhs = jw.T @ jw + (lam + reg_w**2) * np.eye(6)
        rhs = jw.T @ ew + (reg_w**2) * (ref - q)
        try:
            dq = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            break
        step_norm = float(np.max(np.abs(dq)))
        if step_norm > 0.20:
            dq = dq * (0.20 / step_norm)
        cand = np.clip(q + dq, lower, upper)
        _, c_jac, c_err, c_pos, c_rot, c_cost = evaluate(cand)
        if c_cost < cost:
            q, jac, err, pos_err, rot_err, cost = cand, c_jac, c_err, c_pos, c_rot, c_cost
            lam = max(1e-5, lam * 0.45)
            if float(np.max(np.abs(dq))) < 1e-6:
                break
        else:
            lam = min(1.0, lam * 4.0)
    return q, pos_err, rot_err


def validate_routine(data, *, arm_model=None):
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("不支持的摇酒动作文件格式")
    if data.get("arm") != "left":
        raise ValueError("当前仅支持左臂定制摇酒动作")
    name = str(data.get("name", "")).strip()
    if not name:
        raise ValueError("摇酒动作缺少名称")
    t = np.asarray(data.get("timestamps_s", []), dtype=float)
    q = np.asarray(data.get("joints", []), dtype=float)
    rel = data.get("relative_poses")
    if t.ndim != 1 or q.ndim != 2 or q.shape != (len(t), 6) or len(t) < MIN_SAMPLES:
        raise ValueError("摇酒动作关节轨迹长度或维度无效")
    if not isinstance(rel, list) or len(rel) != len(t):
        raise ValueError("摇酒动作相对末端位姿序列长度与关节轨迹不一致")
    if not (np.isfinite(t).all() and np.isfinite(q).all()) or np.any(np.diff(t) <= 0):
        raise ValueError("摇酒动作时间戳或关节值无效")
    if float(t[-1] - t[0]) > MAX_DURATION_S + 1e-6:
        raise ValueError(f"摇酒动作时长超过上限 {MAX_DURATION_S:.0f} s")
    for item in rel:
        dp = np.asarray(item.get("position_delta_m", []), dtype=float)
        dr = np.asarray(item.get("rotvec_rad", []), dtype=float)
        if dp.shape != (3,) or dr.shape != (3,) or not (np.isfinite(dp).all() and np.isfinite(dr).all()):
            raise ValueError("摇酒动作相对末端位姿包含无效数值")
    model = arm_model if arm_model is not None else X1BimanualKinematics().chains["left"]
    lo, hi = model.limits[:, 0], model.limits[:, 1]
    if np.any(q < lo - 1e-6) or np.any(q > hi + 1e-6):
        raise ValueError("摇酒动作包含超出左臂关节限位的点")
    return data


def _quintic_bridge(
    start_q,
    end_q,
    send_fps,
    *,
    max_speed=BRIDGE_MAX_SPEED_RAD_S,
    max_accel=BRIDGE_MAX_ACCEL_RAD_S2,
    min_duration=BRIDGE_MIN_DURATION_S,
    timing_start=None,
):
    start_q = np.asarray(start_q, dtype=float)
    end_q = np.asarray(end_q, dtype=float)
    delta = end_q - start_q
    largest = float(np.max(np.abs(delta)))
    if largest <= 1e-4:
        return np.empty((0, 6), dtype=float), 0.0
    if timing_start is not None:
        largest = max(largest, float(np.max(np.abs(end_q - timing_start))))
    duration = max(
        float(min_duration),
        1.875 * largest / float(max_speed),
        math.sqrt((10.0 / math.sqrt(3.0)) * largest / float(max_accel)),
    )
    steps = max(2, int(math.ceil(duration * send_fps)))
    u = np.linspace(1.0 / steps, 1.0, steps)[:, None]
    blend = u**3 * (10.0 + u * (-15.0 + 6.0 * u))
    return start_q[None, :] + blend * delta[None, :], steps / float(send_fps)


def _choose_ik_anchor(entry_left, rec_joints, lower, upper):
    """Keep entry position intact while shifting J6 minimally if wrist roll would hit limits."""
    anchor = np.clip(entry_left.copy(), lower, upper)
    j6_rel = rec_joints[:, 5] - rec_joints[0, 5]
    margin = 0.04
    min_allowed = float(lower[5] + margin - np.min(j6_rel))
    max_allowed = float(upper[5] - margin - np.max(j6_rel))
    if min_allowed <= max_allowed:
        anchor[5] = float(np.clip(anchor[5], min_allowed, max_allowed))
    else:
        anchor[5] = float(np.clip(rec_joints[0, 5], lower[5], upper[5]))
    return anchor


def _retarget_relative_ee(routine, entry_left, arm_model, lower, upper):
    rec_joints = np.asarray(routine["joints"], dtype=float)
    rel_poses = routine["relative_poses"]
    q_anchor = _choose_ik_anchor(entry_left, rec_joints, lower, upper)
    t_anchor = arm_model.fk_and_jacobian(q_anchor)[0]
    p_anchor, r_anchor = t_anchor[:3, 3], t_anchor[:3, :3]

    solved = np.empty_like(rec_joints)
    solved[0] = q_anchor
    max_pos_err = 0.0
    max_rot_err = 0.0

    for k in range(1, len(rel_poses)):
        dp = np.asarray(rel_poses[k]["position_delta_m"], dtype=float)
        dr = np.asarray(rel_poses[k]["rotvec_rad"], dtype=float)
        p_des = p_anchor + dp
        r_des = Rotation.from_rotvec(dr).as_matrix() @ r_anchor
        q_guess = np.clip(solved[k - 1] + (rec_joints[k] - rec_joints[k - 1]), lower, upper)
        qk, pos_err, rot_err = solve_ik_step(arm_model, q_guess, p_des, r_des, lower, upper, q_ref=q_guess)
        step = float(np.max(np.abs(qk - solved[k - 1])))
        if pos_err > IK_MAX_POS_ERROR_M or rot_err > IK_MAX_ROT_ERROR_RAD:
            return (
                None,
                (
                    f"相对末端位姿 IK 第 {k} 帧超出工作空间/限位"
                    f"（位置误差 {pos_err * 1000:.1f} mm，姿态误差 {rot_err:.3f} rad）"
                ),
                pos_err,
                rot_err,
            )
        if step > IK_MAX_STEP_RAD:
            return None, f"相对末端位姿 IK 第 {k} 帧关节跳变过大（{step:.3f} rad）", pos_err, rot_err
        solved[k] = qk
        max_pos_err = max(max_pos_err, pos_err)
        max_rot_err = max(max_rot_err, rot_err)
    return solved, None, max_pos_err, max_rot_err


def _local_speed_limit_times(timestamps, keyframes, requested_scale, joint_cap, timing_frames=None):
    """Stretch only intervals exceeding per-joint speed caps instead of slowing the whole routine."""
    dt_nom = np.diff(timestamps) / float(requested_scale)
    dq = np.abs(np.diff(keyframes, axis=0))
    if timing_frames is not None:
        dq = np.maximum(dq, np.abs(np.diff(timing_frames, axis=0)))
    dt_req = np.max(dq / np.maximum(joint_cap[None, :], 1e-6), axis=1)
    dt_safe = np.maximum(dt_nom, dt_req)
    # Smooth local stretching gently across adjacent frames to avoid sudden tempo jumps.
    if len(dt_safe) >= 3:
        smoothed = dt_safe.copy()
        smoothed[1:-1] = 0.25 * dt_safe[:-2] + 0.50 * dt_safe[1:-1] + 0.25 * dt_safe[2:]
        dt_safe = np.maximum(dt_safe, smoothed)
    return np.r_[0.0, np.cumsum(dt_safe)]


def _canonical_keyframes(routine, lower, upper):
    """Move the whole recording off J2's lower bound without flattening the stroke."""
    frames = np.array(routine["joints"], dtype=float, copy=True)
    # X1 J2, J3 and J4 share the pitch axis. Opposite offsets preserve
    # orientation at every sample and leave one entry tolerance beyond the inset.
    shift = max(0.0, lower[1] + START_JOINT_RAD - frames[:, 1].min())
    frames[:, 1] += shift
    frames[:, 3] -= shift
    if not np.all((lower <= frames) & (frames <= upper)):
        raise ValueError("调整后的摇酒轨迹超出左臂内缩限位。")
    return frames


def _solve_frame(chain, q, pose, lower, upper, index):
    target, rotation = pose[:3, 3], pose[:3, :3]
    seed, _, _ = solve_ik_step(chain, q, target, rotation, lower, upper)
    # Recenter the IK regularizer around the first solution for accuracy.
    out, position_error, angle_error = solve_ik_step(
        chain, seed, target, rotation, lower, upper, pos_tol=1e-6, rot_tol=1e-6
    )
    if not np.isfinite(out).all() or position_error > 0.0001 or angle_error > 0.0001:
        raise ValueError(f"摇酒重定向第 {index + 1} 帧超出位姿误差界限")
    return out


def _scaled_stroke(chain, frames, scale, lower, upper, *, tool=None, cancelled=None):
    """Scale the held pivot's displacement and rotation about its initial pose."""
    pivot = FLANGE_TCP if tool is None else FLANGE_TCP @ np.linalg.inv(tool)
    flange = np.linalg.inv(pivot)
    start = chain.fk_and_jacobian(frames[0])[0] @ pivot
    scaled = frames.copy()
    for index, q in enumerate(frames[1:], 1):
        if cancelled is not None and cancelled():
            raise InterruptedError("摇酒规划已取消")
        pose = chain.fk_and_jacobian(q)[0] @ pivot
        pose[:3, 3] = start[:3, 3] + scale * (pose[:3, 3] - start[:3, 3])
        turn = Rotation.from_matrix(pose[:3, :3] @ start[:3, :3].T)
        pose[:3, :3] = (turn ** scale).as_matrix() @ start[:3, :3]
        scaled[index] = _solve_frame(chain, q, pose @ flange, lower, upper, index)
    return scaled


def shifted_recipe(recipe, kin, forward_mm, *, lateral=0.0, tool=None, cancelled=None):
    if not np.isfinite(forward_mm) or forward_mm < 0:
        raise ValueError("摇酒前移距离应为非负有限值，单位 mm")
    # Each recorded TCP is the reference shaker pivot. Express the new
    # attachment at the flange because solve_ik_step works in that frame.
    correction = np.eye(4) if tool is None else FLANGE_TCP @ tool @ np.linalg.inv(FLANGE_TCP)
    if forward_mm == 0 and not lateral and np.allclose(correction, np.eye(4), atol=1e-8):
        return recipe

    chain = kin.chains["left"]
    lower, upper = kin.limits("left", JOINT_INSET_RAD)
    source = _canonical_keyframes(recipe, lower, upper)
    # Translation in lift_link, expressed in the arm base.
    delta = chain.base_in_lift[:3, :3].T @ np.array([forward_mm / 1000, lateral, 0])
    shifted = []
    for index, q in enumerate(source):
        if cancelled is not None and cancelled():
            raise InterruptedError("摇酒规划已取消")
        pose = chain.fk_and_jacobian(q)[0] @ correction
        pose[:3, 3] += delta
        shifted.append(_solve_frame(chain, q, pose, lower, upper, index).tolist())

    result = {
        **recipe,
        "joints": shifted,
        "start_joints": shifted[0],
        "end_joints": shifted[-1],
        "start_pose_matrix": chain.fk_and_jacobian(shifted[0])[0].tolist(),
    }
    if not np.allclose(_canonical_keyframes(result, lower, upper), shifted, atol=1e-8, rtol=0):
        raise ValueError("摇酒前移后 J2 余量不足")
    return result


def stroke_candidates(plan, base, attachment, world, row, cancelled, *, lateral=0.0):
    """Try the closest start to the measured shaker pivot first. All starts share one height."""
    tool = attachment.work_tcp
    bounds = plan.kin.limits("left", JOINT_INSET_RAD)
    start = _canonical_keyframes(base, *bounds)[0]
    nominal = plan.fk("left", start)[:3, 3]
    current = attachment.body_at(plan.fk("left", row[:6]))[:3, 3]
    dx, dy_now = (current - nominal)[:2]
    delta = attachment.origin[1, 3] - nominal[1]
    offsets = dict.fromkeys([lateral, 0.0, float(delta), *np.linspace(-0.2, 0.2, 11)])
    candidates = dict.fromkeys(product(FORWARD_MM, offsets))
    candidates[max(0.0, dx * 1000), dy_now] = None

    def distance(offset):
        forward, lateral = offset
        return math.hypot(forward / 1000 - dx, lateral - dy_now)

    last = touched = ""
    found = False
    for forward, dy in sorted(candidates, key=distance):
        if cancelled():
            raise InterruptedError("摇酒规划已取消")
        try:
            recipe = shifted_recipe(base, plan.kin, forward, lateral=dy, tool=tool, cancelled=cancelled)
            frames = _canonical_keyframes(recipe, *bounds)
            if "amplitude_scale" in recipe:
                frames = _scaled_stroke(
                    plan.kin.chains["left"], frames, recipe["amplitude_scale"], *bounds, tool=tool, cancelled=cancelled
                )
                recipe = {**recipe, "scaled_joints": frames}
            check = check_path(plan.kin, world, row, {"left": frames})
            if check.ok:
                found = True
                yield float(dy), recipe
            touched = touched or check.reason
        except ValueError as exc:
            last = str(exc)
    if not found:
        raise ValueError(f"整段动作没有放得下的位置：{touched or last}")


def build_left_shake_plan(
    routine,
    entry_state,
    *,
    settings,
    arm_model=None,
    speed_scale=1.0,
    mode=DEFAULT_PLAYBACK_MODE,
    exit_mode="shake_exit",
    gripper_targets=None,
):
    """Build a complete, locally rate-limited 14-d left-arm custom shake playback trajectory.

    ``entry_state`` is the current measured 14-d robot state [left_6, left_grip, right_6, right_grip].
    Right arm joints are held steady at ``entry_state[7:13]``.
    ``gripper_targets`` (optional dict ``{'left': r, 'right': r}``) preserves the commanded gripper
    ratios so PD position-controlled grippers maintain full clamping torque (e.g. ``left=0.0`` while
    the shaker physically stops the jaws near ``0.47``) instead of relaxing to measured opening.
    """
    entry = np.asarray(entry_state, dtype=float)
    if entry.shape != (14,) or not np.isfinite(entry).all():
        raise ValueError("定制摇酒入口状态必须为 14 维有限实测状态")
    model = arm_model if arm_model is not None else X1BimanualKinematics().chains["left"]
    validate_routine(routine, arm_model=model)
    send_fps = HZ
    inset = float(settings.get("joint_limit_inset", JOINT_INSET_RAD))
    lower = model.limits[:, 0] + inset
    upper = model.limits[:, 1] - inset
    if np.any(lower >= upper):
        raise ValueError("左臂关节限位内缩量过大")

    entry_left = np.clip(entry[:6], lower, upper)
    g_cmds = gripper_targets or {}
    if "left" in g_cmds and g_cmds["left"] is not None:
        left_grip = float(np.clip(g_cmds["left"], 0.0, 1.0))
    else:
        # Cold-starting directly in shake with shaker in jaws (measured < 0.70): command 0.0 to clamp firmly.
        left_grip = 0.0 if float(entry[6]) < 0.70 else float(np.clip(entry[6], 0.0, 1.0))
    right_hold = entry[7:13].copy()
    if "right" in g_cmds and g_cmds["right"] is not None:
        right_grip = float(np.clip(g_cmds["right"], 0.0, 1.0))
    else:
        right_grip = float(np.clip(entry[13], 0.0, 1.0))

    requested_scale = float(np.clip(speed_scale, MIN_SPEED_SCALE, MAX_SPEED_SCALE))
    timestamps = np.asarray(routine["timestamps_s"], dtype=float)
    timestamps = timestamps - timestamps[0]

    fallback_reason = None
    max_pos_err = 0.0
    max_rot_err = 0.0
    if mode == "relative_ee":
        solved, reason, max_pos_err, max_rot_err = _retarget_relative_ee(
            routine, entry_left, model, lower, upper
        )
        if solved is not None:
            core_keyframes = solved
            used_mode = "relative_ee"
            mode_label = "相对末端位姿 ΔT"
        else:
            core_keyframes = _canonical_keyframes(routine, lower, upper)
            used_mode = "canonical_bridge"
            mode_label = "直接回放（IK 兜底）"
            fallback_reason = reason
    elif mode == "canonical_bridge":
        core_keyframes = _canonical_keyframes(routine, lower, upper)
        used_mode = "canonical_bridge"
        mode_label = "关节回放（起摇位→摇酒→退出）"
    else:
        raise ValueError(f"未知摇酒回放模式：{mode}")

    # Retain the timing of the full stroke at this placement, including its return.
    timing_frames = None
    if used_mode == "canonical_bridge" and "amplitude_scale" in routine:
        timing_frames = core_keyframes
        core_keyframes = routine.get("scaled_joints")
        if core_keyframes is None:
            core_keyframes = _scaled_stroke(model, timing_frames, routine["amplitude_scale"], lower, upper)

    # Locally stretch only frames exceeding inference speed/step caps so the rest stays lively.
    inf_speed = np.asarray(settings.get("inference_max_speed_rad_s", [1.5] * 6), dtype=float)
    inf_accel = np.asarray(settings.get("inference_max_accel_rad_s2", [7.5] * 6), dtype=float)
    speed_cap = inf_speed * 0.92
    step_cap = float(settings.get("max_step_rad", 0.08)) * 0.85 * send_fps
    joint_cap = np.minimum(speed_cap, step_cap)
    scaled_t = _local_speed_limit_times(timestamps, core_keyframes, requested_scale, joint_cap, timing_frames)
    core_duration = float(scaled_t[-1])
    effective_scale = float(timestamps[-1] / core_duration) if core_duration > 1e-6 else requested_scale
    core_steps = max(2, int(round(core_duration * send_fps)))
    core_grid = np.linspace(0.0, core_duration, core_steps + 1)
    core_path = CubicSpline(scaled_t, core_keyframes, axis=0, bc_type="clamped")(core_grid)
    core_path = np.clip(core_path, lower, upper)
    # Guard against rare spline overshoot exceeding max_step_rad between resampled frames.
    max_step_allowed = float(settings.get("max_step_rad", 0.08)) * 0.90
    if float(np.max(np.abs(np.diff(core_path, axis=0)))) > max_step_allowed:
        scaled_t = _local_speed_limit_times(
            core_grid, core_path, 1.0, np.minimum(joint_cap, max_step_allowed * send_fps)
        )
        core_duration = float(scaled_t[-1])
        effective_scale = float(timestamps[-1] / core_duration) if core_duration > 1e-6 else requested_scale
        core_steps = max(2, int(round(core_duration * send_fps)))
        core_grid = np.linspace(0.0, core_duration, core_steps + 1)
        core_path = np.clip(
            CubicSpline(scaled_t, core_path, axis=0, bc_type="clamped")(core_grid), lower, upper
        )

    bridge_speed = min(BRIDGE_MAX_SPEED_RAD_S, float(np.min(joint_cap)))
    bridge_accel = min(BRIDGE_MAX_ACCEL_RAD_S2, float(np.min(inf_accel)) * 0.85)
    # Smooth bridge from live entry pose into routine start (zero frames when already anchored at entry).
    entry_bridge, entry_bridge_s = _quintic_bridge(
        entry_left,
        core_path[0],
        send_fps,
        max_speed=bridge_speed,
        max_accel=bridge_accel,
    )

    # Smooth return bridge so move_to_cup receives the shaker in-distribution.
    if (
        exit_mode == "shake_exit"
        and float(np.max(np.abs(entry_left - DEFAULT_SHAKE_EXIT_LEFT))) <= EXIT_WORKSPACE_RADIUS_RAD
    ):
        exit_target = np.clip(DEFAULT_SHAKE_EXIT_LEFT, lower, upper)
    elif exit_mode == "none":
        exit_target = core_path[-1].copy()
    elif exit_mode in ("entry", "shake_exit"):
        exit_target = entry_left.copy()
    else:
        raise ValueError(f"未知摇酒退出模式：{exit_mode}")
    exit_bridge, exit_bridge_s = _quintic_bridge(
        core_path[-1],
        exit_target,
        send_fps,
        max_speed=bridge_speed,
        max_accel=bridge_accel,
        timing_start=None if timing_frames is None else timing_frames[-1],
    )

    parts = [entry_left[None, :]]
    if len(entry_bridge):
        parts.append(entry_bridge)
    parts.append(core_path[1:])
    if len(exit_bridge):
        parts.append(exit_bridge)
    # Hold a few trailing samples at zero velocity so the arm settles cleanly before policy handoff.
    settle_frames = max(2, int(round(0.10 * send_fps)))
    parts.append(np.repeat(exit_target[None, :], settle_frames, axis=0))
    left_path = np.clip(np.vstack(parts), lower, upper)

    rows = np.empty((len(left_path), 14), dtype=float)
    rows[:, :6] = left_path
    rows[:, 6] = left_grip
    rows[:, 7:13] = right_hold[None, :]
    rows[:, 13] = right_grip

    total_duration = (len(rows) - 1) / float(send_fps)
    return LeftShakePlan(
        routine_id=str(routine.get("id", "")),
        routine_name=str(routine["name"]),
        mode=used_mode,
        mode_label=mode_label,
        fallback_reason=fallback_reason,
        send_fps=send_fps,
        speed_scale=requested_scale,
        effective_speed_scale=effective_scale,
        rows=rows,
        duration_s=total_duration,
        entry_bridge_s=entry_bridge_s,
        core_s=core_duration,
        exit_bridge_s=exit_bridge_s,
        max_ik_pos_err_m=max_pos_err,
        max_ik_rot_err_rad=max_rot_err,
        entry_left=entry_left,
        start_left=core_path[0].copy(),
        exit_left=exit_target,
    )


class Shake:
    """One recording per cocktail session. Only the left arm receives setpoints."""

    def __init__(self, robot, constraints):
        self.robot = robot
        self.constraints = constraints
        self.recipe = recording("摇酒")
        self.recording = self.recipe
        self.completed = False
        self.reset_preparation()

    def reset_preparation(self):
        self.attempted = False
        self.prepared_turn = None

    def check(self):
        return self.constraints.check("task.shake", state=self.robot.state(), completed=self.completed)

    def plan(self, entry=None, *, recipe=None):
        return build_left_shake_plan(
            self.recipe if recipe is None else recipe,
            self.robot.device.state() if entry is None else entry,
            settings={},
            # The original first frame returned to entry. Recentring J4 alone
            # must not switch the exit to a separate 25 cm move toward the cup.
            exit_mode="entry",
            gripper_targets=self.robot.goals,
            arm_model=self.robot.plan.kin.chains["left"],
        )

    def _ready(self):
        robot = self.robot
        checkpoint(robot.cancel)
        if not robot.device.live:
            raise ValueError("Offline: playback disabled.")
        reason = self.check()
        if reason == "duplicate":
            return False
        if reason is not None:
            self.prepared_turn = None
            raise ValueError("摇酒未执行，夹爪开度未通过检查。" if reason == "not_ready" else reason)
        return True

    def _settled_left(self):
        """Require independent, stationary samples, even for a small residual."""
        robot = self.robot
        clock = FeedbackClock()
        samples = []
        for step in range(round(FEEDBACK_WAIT_S * HZ) + 1):
            if step:
                robot.cancel.wait(1 / HZ)
            checkpoint(robot.cancel)
            sample = robot.device.joint_feedback("left")
            if sample.source_timestamp_ns is None:
                raise RuntimeError("左臂关节反馈缺少时间戳")
            if not clock.check("left", sample):
                continue
            samples.append(sample)
            if np.max(np.ptp([s.joints for s in samples], axis=0)) > START_STILL_RAD:
                samples = [sample]
            span = (sample.source_timestamp_ns - samples[0].source_timestamp_ns) * 1e-9
            if len(samples) >= 3 and span >= IDLE_PAD_S:
                return sample.joints, True
        return sample.joints, False

    def _check_start(self, current, target, *, stable, phase):
        planner = self.robot.plan
        lo, hi = planner.kin.limits("left")
        if not np.all((lo <= current) & (current <= hi)):
            raise ValueError("左臂当前关节位置超出限位或无效。")
        delta = current - target
        margin = np.minimum(current - lo, hi - current)
        worst, nearest = np.argmax(abs(delta)), np.argmin(margin)
        measured, goal = planner.fk("left", current), planner.fk("left", target)
        distance = np.linalg.norm(measured[:3, 3] - goal[:3, 3])
        turn = np.linalg.norm(rotation_error(measured[:3, :3], goal[:3, :3]))
        ready = (
            stable and margin[nearest] >= JOINT_INSET_RAD
            and abs(delta[worst]) <= START_JOINT_RAD
            and distance <= START_POSITION_M and turn <= START_ROTATION_RAD
        )
        detail = (
            f"最大关节误差 J{worst + 1} {delta[worst]:+.4f} rad，"
            f"最近限位 J{nearest + 1} 余量 {margin[nearest]:.4f} rad，"
            f"指垫中心误差 {distance * 1000:.1f} mm，姿态误差 {np.degrees(turn):.2f}°，"
            + ("已停稳" if stable else "未确认停稳")
        )
        self.robot.log(
            f"{phase} · 左臂 J1–J6 (rad) 目标 {target.round(5).tolist()} "
            f"实测 {current.round(5).tolist()} 偏差 {delta.round(5).tolist()} · {detail}"
        )
        return ready, detail

    def _entry_path(self, current, target):
        return interpolate(current, target)

    def _scene_entry(self, scene, row):
        """Preview the held tool, stationary peer and full stroke before moving to entry."""
        frame = scene.fresh()
        planner = self.robot.plan
        if set(frame.world.held) != {"left", "right"}:
            raise ValueError("先确认双臂持稳并绑定壶和杯")
        tool = Attachment.measured(frame.world.held["left"], planner.fk("left", row[:6]))
        last = ""
        for dy, recipe in stroke_candidates(planner, self.recording, tool, frame.world, row, scene.closing):
            try:
                target = self.plan(row, recipe=recipe).start_left
                entry = row.copy()
                entry[:6] = target
                stroke = self.plan(entry, recipe=recipe).rows[:, :6]
                check = check_path(planner.kin, frame.world, entry, {"left": stroke})
                if not check.ok:
                    last = check.reason
                    continue
                goal = planner.fk("left", target)
                path, _, via = planner.route(
                    "left", row, goal[:3, 3], goal[:3, :3], frame.world,
                    cancelled=scene.closing, exact=target,
                )
            except ValueError as exc:
                last = str(exc)
                continue
            self.recipe = recipe
            self.robot.log(f"起摇预检 · {via} · 横移 {dy * 1000:.1f} mm · {len(stroke)} 帧")
            return target, path
        raise ValueError(f"起摇预检未通过：{last}")

    def prepare(self):
        """Move to the entry once. A repeat without other motion only rechecks feedback."""
        self.prepared_turn = None
        if not self._ready():
            return "摇酒已完成，无需重复执行。"
        robot = self.robot
        # Use the actual start, not the inset-clipped start of the playback bridge.
        row = robot.device.state()
        current = row[:6]
        lo, hi = robot.plan.kin.limits("left")
        if not np.all((lo <= current) & (current <= hi)):
            raise ValueError("起摇准备未执行，左臂当前关节位置超出限位或无效。")
        recheck = self.attempted
        path = None
        if not recheck and robot.live_scene and not getattr(robot.device, "simulated", False):
            try:
                target, path = self._scene_entry(robot.live_scene, row)
            except InterruptedError:
                checkpoint(robot.cancel)
                raise ValueError("起摇规划已取消") from None
        else:
            if not recheck and not getattr(robot.device, "simulated", False):
                self.recipe = self.recording
            target = self.plan(row).start_left
        if not recheck and np.max(np.abs(target - current)) > SETTLE_RAD:
            if path is None:
                path = self._entry_path(current, target)
            if not np.all((lo <= path) & (path <= hi)):
                raise ValueError("起摇准备未执行，左臂轨迹超出限位或无效。")
            self._run_entry({"left": path})
        self.attempted = True
        measured, stable = self._settled_left()
        ready, detail = self._check_start(measured, target, stable=stable, phase="起摇准备")
        if ready:
            self.prepared_turn = robot.records.turn
            return f"已到起摇位，{detail}。尚未摇酒。"
        action = "复核仍未通过，请结束任务。" if recheck else "再次准备仅复核，不移动。"
        message = f"未确认到达起摇位，{detail}。尚未摇酒。{action}"
        robot.records.failure("task.prepare_shake()", message)
        return message

    def _run_entry(self, paths):
        self.robot.run_path(paths)

    def _playback_paths(self, plan):
        return {"left": plan.rows[:, :6]}

    def __call__(self):
        if not self._ready():
            return "摇酒已完成，无需重复执行。"
        robot = self.robot
        if self.prepared_turn is None:
            raise ValueError("摇酒未执行，尚未确认到达起摇位。")
        if self.prepared_turn == robot.records.turn:
            raise ValueError("摇酒未执行，请在下一轮复核持物和空间后再回放。")
        self.prepared_turn = None
        measured, stable = self._settled_left()
        entry = robot.device.state()
        stable = stable and np.max(np.abs(measured - entry[:6])) <= START_STILL_RAD
        plan = self.plan(entry)
        ready, detail = self._check_start(entry[:6], plan.start_left, stable=stable, phase="摇酒前复核")
        if not ready:
            raise ValueError(f"摇酒未执行，未确认到达起摇位，{detail}。")
        # Grip feedback may have changed while collecting the left-arm samples.
        if not self._ready():
            return "摇酒已完成，无需重复执行。"
        checkpoint(robot.cancel)
        robot.log(f"摇酒回放 · {plan.routine_name} · {len(plan.rows)} 帧 · {plan.duration_s:.1f} 秒")
        try:
            robot.run_path(self._playback_paths(plan))
        except CallFailed as exc:
            raise RuntimeError(f"摇酒中断，未完成回放。{exc.text}") from exc
        self.completed = True
        checkpoint(robot.cancel)
        return "摇酒已完成。"
