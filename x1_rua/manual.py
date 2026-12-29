"""Operator-only procedures. No model calls, no connection to the VLA workspace."""

import time

import numpy as np

from .config import ARMS, LIFT_REFERENCE_M
from .constraints.manager import ConstraintManager
from .constraints.system.gripper_speed import GripperCloseSpeed
from .l0.device import checkpoint
from .l0.kinematics import X1BimanualKinematics
from .l0.planner import smooth

HOME_HZ = 30
HOME_CONSTRAINTS = (GripperCloseSpeed(max_ratio_per_sec=1.5),)
RELEASE_DELAY_S = 6
HOME_DELAY_S = 1
OPEN_RATIO = 0.92
GRIP_NAMES = {"left": "左爪", "right": "右爪", "both": "双爪"}


def _home_paths(start, target):
    # Same synchronized quintic and derivative bounds as X1's power-prep FixedJointPlan.
    largest = max(float(np.max(np.abs(target - q))) for q in start.values())
    duration = max(
        2.0, 1.875 * largest / 0.3, np.sqrt(10 / np.sqrt(3) * largest / 0.6), np.cbrt(60 * largest / 1.8)
    )
    blend = smooth(np.linspace(0, 1, int(np.ceil(duration * HOME_HZ)) + 1))
    return {s: (1 - blend[:, None]) * start[s] + blend[:, None] * target for s in ARMS}


def _settled(device, cancel, check):
    """Require new source timestamps and stable joint velocities for 100 ms."""
    previous = None
    deadline = time.monotonic() + 3
    stable_since = time.monotonic()
    while time.monotonic() < deadline:
        checkpoint(cancel)
        readings = [device.feedback.read(s) for s in ARMS]
        stamps = np.array([r.source_timestamp_ns for r in readings], dtype=np.int64)
        q = np.stack([r.joints for r in readings])
        for side, joints in zip(ARMS, q):
            check(side, joints)
        if previous is not None:
            prev_stamps, prev_q = previous
            dt = (stamps - prev_stamps) * 1e-9
            if np.any(dt < 0):
                raise RuntimeError("关节反馈时间戳回退")
            if np.any(dt == 0):
                cancel.wait(0.02)
                continue
            if np.any(np.abs(q - prev_q) > 0.05 * dt[:, None]):
                stable_since = time.monotonic()
            elif time.monotonic() - stable_since >= 0.1:
                return dict(zip(ARMS, q))
        previous = stamps, q
        cancel.wait(0.02)
    raise TimeoutError("未确认双臂停稳，已停止后续动作")


def _grips(device, sides):
    ratios = {s: device.feedback.read_gripper(s) / 1.53 for s in sides}
    if not all(np.isfinite(v) for v in ratios.values()):
        raise RuntimeError("夹爪反馈无效")
    return ratios


def _close_empty(device, cancel, verify_arms):
    if all(abs(v) <= 0.025 for v in _grips(device, ARMS).values()):
        return
    device.activate()
    # Preserve Home's slower empty-gripper ramp (at most 15% per 100 ms).
    device.command_grippers(dict.fromkeys(ARMS, 0.0), hz=10, verify=verify_arms)
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        checkpoint(cancel)
        verify_arms()
        if all(abs(v) <= 0.025 for v in _grips(device, ARMS).values()):
            return
        cancel.wait(0.05)
    raise TimeoutError("未确认双爪闭合，未开始升降")


def home(device, cancel, update, log):
    """Home the empty arms, close both grippers, then move to the working height."""
    if not device.live:
        raise ValueError("Home 需要连接实机")
    checkpoint(cancel)
    device.begin(cancel, constraints=ConstraintManager(HOME_CONSTRAINTS))
    try:
        return _home(device, cancel, update, log)
    finally:
        device.end()


def _home(device, cancel, update, log):
    checkpoint(cancel)
    kin = X1BimanualKinematics()
    update(device.height())
    _grips(device, ARMS)

    def check(side, q, target=None):
        lo, hi = kin.limits(side)
        if not np.isfinite(q).all() or (q < lo).any() or (q > hi).any():
            raise RuntimeError(f"{side} 臂关节反馈无效或超限")
        if target is not None and np.max(abs(q - target)) > 0.08:
            raise RuntimeError(f"{side} 臂归位轨迹跟踪异常")

    log("Home · 双臂归位")
    target = np.asarray(device.home_joints)
    start = _settled(device, cancel, check)
    if any(np.any(q != target) for q in start.values()):
        device.activate()
        # Switching to joint control can take seconds. Replan from new feedback.
        paths = _home_paths(_settled(device, cancel, check), target)
        device.execute(paths, hz=HOME_HZ, monitor=lambda side, sample, target: check(side, sample.joints, target))
        start = _settled(device, cancel, lambda side, q: check(side, q, paths[side][-1]))

    def verify_arms():
        checkpoint(cancel)
        for side in ARMS:
            q = device.feedback.read(side).joints
            check(side, q)
            if np.any(abs(q - start[side]) > (0.02, 0.02, 0.02, 0.03, 0.02, 0.02)):
                raise RuntimeError(f"{side} 臂偏离归位后的停稳位置")

    def verify_pose():
        verify_arms()
        if not all(abs(v) <= 0.025 for v in _grips(device, ARMS).values()):
            raise RuntimeError("未确认双爪闭合")

    log("Home · 闭合双爪")
    _close_empty(device, cancel, verify_arms)
    verify_pose()
    log(f"Home · 调整至使用高度 {LIFT_REFERENCE_M:.3f} m")
    device.position_lift(cancel, update, verify_pose)
    verify_pose()
    height = device.height()
    update(height)
    checkpoint(cancel)
    if abs(height - LIFT_REFERENCE_M) > 0.003:
        raise RuntimeError(f"Home 高度复核失败，实测 {height:.3f} m")
    if physical := getattr(device, "physical", None):
        physical.home()
    return f"Home 完成，双臂已停稳，双爪已闭合，实测高度 {height:.3f} m。"


def delayed_release(device, cancel, choice, countdown):
    return _release_session(device, cancel, choice, countdown, None)


def release_then_home(device, cancel, choice, countdown, status, update, log):
    def after_release(sides):
        log(f"{GRIP_NAMES[choice]}已张开，{HOME_DELAY_S} 秒后自动 Home，按 Esc 可取消。")
        for seconds in range(HOME_DELAY_S, 0, -1):
            checkpoint(cancel)
            status(f"Home 倒计时 · {seconds} 秒 · Esc 取消")
            cancel.wait(1)
        checkpoint(cancel)
        if not all(v >= OPEN_RATIO for v in _grips(device, sides).values()):
            raise RuntimeError("夹爪未保持张开，已取消 Home")
        status("正在执行 Home")
        return _home(device, cancel, update, log)

    return _release_session(device, cancel, choice, countdown, after_release)


def _release_session(device, cancel, choice, countdown, after_release):
    if not device.live or choice not in GRIP_NAMES:
        raise ValueError("请连接实机并选择要松开的夹爪")
    sides = ARMS if choice == "both" else (choice,)
    checkpoint(cancel)
    constraints = ConstraintManager(HOME_CONSTRAINTS) if after_release else None
    device.begin(cancel, constraints=constraints)
    try:
        device.activate()
        _grips(device, sides)
        checkpoint(cancel)
        deadline = time.monotonic() + RELEASE_DELAY_S
        for seconds in range(RELEASE_DELAY_S, 0, -1):
            countdown(seconds)
            cancel.wait(max(0, deadline - seconds + 1 - time.monotonic()))
            checkpoint(cancel)
        countdown(0)
        checkpoint(cancel)
        physical = getattr(device, "physical", None)
        watch = physical.watch if physical is not None else None
        if watch:
            watch.opening.update(sides)
        try:
            device.command_grippers({s: 1.0 for s in sides})
            until = time.monotonic() + 2.5
            pending = set(sides)
            while time.monotonic() < until:
                openings = _grips(device, sides)
                opened = {s for s in pending if openings[s] >= OPEN_RATIO}
                if physical and opened:
                    physical.released(opened)
                pending -= opened
                checkpoint(cancel)
                if all(v >= OPEN_RATIO for v in openings.values()):
                    break
                cancel.wait(0.05)
            else:
                raise TimeoutError(f"已发送松爪指令，未确认{GRIP_NAMES[choice]}完全张开。")
        finally:
            if watch:
                watch.opening.difference_update(sides)
        if after_release:
            return after_release(sides)
        return f"{GRIP_NAMES[choice]}已张开。"
    finally:
        device.end()
