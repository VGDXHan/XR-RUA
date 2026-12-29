"""X1 observations stay connected across tasks. A task owns one temporary SDK session."""

import fcntl
import json
import os
import time
from pathlib import Path
from threading import Event

import numpy as np

from ..config import (
    ARMS,
    ASSETS,
    CAMS,
    GRIPPER_FULL_OPEN,
    HZ,
    LIFT_REFERENCE_M,
    SDK_ADDR,
    SSH_HOST,
)
from ..constraints.manager import ConstraintManager
from .camera import RosCameras, StillCameras
from .robot_scripts.sdk_task_state import wait_sdk_idle
from .teleop.robot import JointFeedback, X1Robot, require_success
from .teleop.ros_feedback import ROSFeedback


class Paused(Exception):
    pass


def checkpoint(cancel):
    if cancel.is_set():
        raise Paused()


class Recording:
    """Offline recording, not a robot simulator. Commands are never issued."""

    live = False

    def __init__(self):
        self.cameras = StillCameras()
        self.initial = np.array(json.loads((ASSETS / "start.json").read_text()))

    def state(self):
        return self.initial.copy()

    def joint_feedback(self, side):
        return JointFeedback(self.state().reshape(2, 7)[ARMS.index(side), :6], None)

    def begin(self, cancel, *, constraints=None):
        checkpoint(cancel)

    def execute(self, *args, **kwargs):
        raise ValueError("Recorded scene: no commands can be sent.")

    def end(self):
        pass

    def close(self):
        self.cameras.close()


def grip_start(paths):
    """Tick at which the grippers start moving. A followed target is closed on after arrival."""
    return max((getattr(path, "grip_from", 0) for path in paths.values()), default=0)


class X1:
    live = True
    # Shared by both arms and manual Home. Unfold the elbow while keeping the wrist orientation.
    home_joints = tuple(np.deg2rad([0, 2, -4, 2, 0, 0]))
    physical = None
    graph = None
    queues = None
    _station = None

    def start_perception(self, cancel, log):
        from contextlib import ExitStack
        from tempfile import mkdtemp

        from ..config import ROOT
        from ..ros2.runtime import station_graph
        directory = Path(mkdtemp(prefix="station-x1-",dir=ROOT/"logs"))
        log(f"启动本地 ROS 2 感知 · {directory}")
        with ExitStack() as stack:
            stack.enter_context(station_graph(self, directory, cancel.is_set, log))
            self.cameras.frame("head")
            self.physical.observe(stack)
            self._station = stack.pop_all()

    def bind_station(self, robot, task):
        # self.robot is reserved for the SDK session, even while idle.
        self.task = task
        if self.physical is not None:
            self.physical.restore(robot)

    def station_recording(self, recording):
        # The robot plays what was recorded.
        return recording

    def station_phase(self, phase):
        # No simulator bookkeeping or actuator commands on a phase change.
        pass

    constraints = ConstraintManager()
    gripper_targets = None

    def __init__(self, cancel=None, *, with_cameras=True):
        from ..physical import PhysicalState

        self.physical = PhysicalState(self)
        cancel = cancel if cancel is not None else Event()
        checkpoint(cancel)
        try:
            self.feedback = ROSFeedback(SSH_HOST, max_age_s=0.5, cancel=cancel)
        except InterruptedError:
            raise Paused() from None
        self.robot = self.lock = self.cameras = None
        try:
            checkpoint(cancel)
            if with_cameras:
                self.cameras = RosCameras()
            deadline = time.monotonic() + 12
            while True:
                checkpoint(cancel)
                try:
                    self.state()
                    if not with_cameras:
                        break
                    for cam in CAMS:
                        self.cameras.frame(cam, cam == "head")
                    break
                except (RuntimeError, ValueError):
                    if time.monotonic() >= deadline or (self.cameras and self.cameras.proc.poll() is not None):
                        raise
                    cancel.wait(0.12)
        except BaseException:
            self.close()
            raise

    def joint_feedback(self, side):
        return self.feedback.read(side)

    def state(self):
        return self.state_with_grippers()[0]

    def feedback_revision(self):
        return self.feedback.revision()

    def state_with_grippers(self):
        rows, frames = [], {}
        read_frames = getattr(self.feedback, "read_gripper_frames", None)
        for side in ARMS:
            joints = self.feedback.read(side).joints
            if read_frames is None:
                position = self.feedback.read_gripper(side)
            else:
                frames[side] = read_frames(side)
                position = frames[side][-1].position
            rows.append(np.r_[joints, np.clip(position / GRIPPER_FULL_OPEN, 0.0, 1.0)])
        return np.concatenate(rows), frames

    def gripper_frames(self, side):
        return self.feedback.read_gripper_frames(side)

    def begin(self, cancel, *, constraints=None):
        self.cancel = cancel
        checkpoint(cancel)
        path = Path(os.environ.get("XDG_RUNTIME_DIR", "/tmp")) / f"piper-x1-live-{os.getuid()}.lock"
        self.lock = path.open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.end()
            raise RuntimeError("机器人控制权已由其他会话占用") from None
        self.constraints = constraints if constraints is not None else ConstraintManager()
        self.gripper_targets = self.physical.targets if self.physical is not None else {}

    def activate(self):
        from x2robot.sdk import (
            LeftGripperControllerStub,
            LiftControllerStub,
            RightGripperControllerStub,
        )

        checkpoint(self.cancel)
        if self.robot is not None:
            return

        def active():
            checkpoint(self.cancel)
            return True

        wait_sdk_idle(self.feedback.read_sdk_task, should_continue=active)
        checkpoint(self.cancel)
        self.robot = X1Robot(SDK_ADDR, 0.5, command_rpc_timeout_s=0.3)
        self.robot.connect()
        self.robot.ros_feedback = self.feedback
        self.robot.activate(should_continue=active)
        checkpoint(self.cancel)
        sensor = self.robot.channels.get_channel("sensor")
        self.grippers = dict(left=LeftGripperControllerStub(sensor), right=RightGripperControllerStub(sensor))
        self.lift = LiftControllerStub(sensor)

    @staticmethod
    def _read_height(lift):
        value = float(lift.get_lift_position(timeout=0.5).position)
        if not -0.005 <= value <= 0.785:
            raise ValueError("升降高度反馈无效")
        return value

    def height(self):
        from x2robot.channel_manager import RobotChannelManager
        from x2robot.sdk import LiftControllerStub

        channels = RobotChannelManager(SDK_ADDR)
        try:
            return self._read_height(LiftControllerStub(channels.get_channel("sensor")))
        finally:
            channels.close_all()

    def set_height(self, metres):
        if not 0 <= metres <= 0.78:
            raise ValueError("升降目标超出行程")
        self.activate()
        checkpoint(self.cancel)
        self._send_height(metres)

    def _send_height(self, metres):
        from x2robot.sdk import LiftPosition

        require_success(self.lift.set_lift_position(LiftPosition(position=metres), timeout=0.5), "lift")

    def move_lift_to_reference(self, cancel, update):
        """Only the lift is commanded. An accepted position target persists after cancellation."""
        self.begin(cancel)
        try:
            return self.position_lift(cancel, update, self.state)
        finally:
            self.end()

    def position_lift(self, cancel, update, verify):
        """Position the lift within the caller's control session, monitoring the arms."""
        issued = False
        try:
            before = self.height()
            update(before)
            checkpoint(cancel)
            if abs(before - LIFT_REFERENCE_M) <= 0.003:
                return f"当前高度 {before:.3f} m，已在使用高度范围内，未发送升降指令。"

            self.activate()
            verify()
            checkpoint(cancel)
            issued = True
            self._send_height(LIFT_REFERENCE_M)
            deadline = time.monotonic() + 60
            stable = 0
            while time.monotonic() < deadline:
                checkpoint(cancel)
                verify()
                position = self._read_height(self.lift)
                update(position)
                checkpoint(cancel)
                stable = stable + 1 if abs(position - LIFT_REFERENCE_M) <= 0.003 else 0
                if stable >= 3:
                    return f"已回到使用高度，实测 {position:.3f} m。"
                cancel.wait(0.1)
            raise TimeoutError("升降移动超时")
        except Exception as exc:
            if issued:
                # Never resend the original destination on an ambiguous SDK response.
                try:
                    position = self._read_height(self.lift)
                    if not 0 <= position <= 0.78:
                        raise ValueError("升降反馈超出可保持范围")
                    self._send_height(position)
                    update(position)
                except Exception as hold_error:
                    raise RuntimeError(f"升降中断，无法确认当前位置保持指令。{hold_error}") from exc
            if cancel.is_set():
                raise Paused() from exc
            raise

    def _send_gripper(self, arm, ratio):
        from x2robot.sdk import GripperPosition

        checkpoint(self.cancel)
        require_success(
            self.grippers[arm].set_position(GripperPosition(position=GRIPPER_FULL_OPEN * float(ratio)), timeout=0.5),
            f"{arm} gripper",
        )
        self.gripper_targets[arm] = ratio

    def command_grippers(self, grips, *, hz=HZ, verify=None):
        """Manual controls use the same setpoint path as model commands."""
        self._stream({}, grips, hz, 0, verify=verify)

    def start_stream(self, paths):
        self.activate()

    def send_tick(self, targets, grips):
        """One station tick. Only the coordinator writes during a station task."""
        for arm, joints in targets.items():
            checkpoint(self.cancel)
            self.robot.send_joints(arm, joints)
        for arm, ratio in grips.items():
            self._send_gripper(arm, ratio)

    def execute(self, paths, grips=None, *, hz=HZ, monitor=None):
        """Synchronous paths, one row per arm per tick. A truthy monitor result ends the stream before the next command."""
        self.activate()
        grips = grips or {}
        lengths = {len(p) for p in paths.values()}
        if len(lengths) > 1:
            raise ValueError("双臂轨迹长度不一致")
        n = grip_start(paths) + round(0.75 * hz) if grips else 0
        return self._stream(paths, grips, hz, n, monitor=monitor)

    def _stream(self, paths, grips, hz, n, *, monitor=None, verify=None):
        pending = dict(grips)
        if any(arm not in ARMS or not 0 <= goal <= 1 for arm, goal in pending.items()):
            raise ValueError("夹爪目标无效")
        if self.gripper_targets is None:
            self.gripper_targets = {}
        previous = {}
        sent_at = {}
        period = 1 / hz
        tick = time.monotonic()
        i, start = 0, grip_start(paths)
        # A followed path can be replaced while it runs. Read its length and rows every tick.
        while i < max(n, *map(len, paths.values()), 0) or pending:
            checkpoint(self.cancel)
            if verify is not None:
                verify()
            for arm in pending:
                measured = self.feedback.read_gripper(arm) / GRIPPER_FULL_OPEN
                if not np.isfinite(measured):
                    raise RuntimeError(f"{arm} 夹爪反馈无效")
                if arm not in previous:
                    # Repeating a close on a held object must never loosen the last command.
                    previous[arm] = min(self.gripper_targets.get(arm, 1.0), max(0.0, measured))
                    sent_at[arm] = time.monotonic()
            # Monitor both arms before sending either target. A monitor can wait
            # for fresh feedback without advancing the other arm or the grippers.
            for arm, path in paths.items():
                if i >= len(path):
                    continue
                measured = self.joint_feedback(arm)
                if monitor is not None and monitor(arm, measured, path[max(0, i - 1)]):
                    return i
            now = time.monotonic()
            if now - tick >= period:
                tick = now
            self.send_tick({arm: path[i] for arm, path in paths.items() if i < len(path)}, {})
            for arm, goal in list(pending.items()) if i >= start else ():
                now = time.monotonic()
                # Never catch up on missed ticks with a larger step after a slow RPC.
                elapsed = min(period, now - sent_at[arm]) if i > start else 0.0
                step = self.constraints.gripper_target(arm, previous[arm], goal, elapsed)
                if step == previous[arm] and step != goal:
                    if elapsed >= period:
                        raise RuntimeError(f"{arm} 夹爪约束未向目标推进")
                    continue
                self._send_gripper(arm, step)
                previous[arm], sent_at[arm] = step, now
                if step == goal:
                    del pending[arm]
            i += 1
            tick = max(tick + period, time.monotonic())
            self.cancel.wait(tick - time.monotonic())
        checkpoint(self.cancel)
        return i

    def end(self):
        manual = self.queues is None
        try:
            if self.queues is not None:
                self.queues.close()
                self.queues = None
            if self.robot:
                self.robot.ros_feedback = None
                self.robot.close()
                self.robot = None
                if manual and self.physical is not None and self.physical.scene is not None:
                    # As after a station move, the next decision needs a post-motion exposure.
                    self.cameras.invalidate()
        finally:
            self.task = None
            self.constraints = ConstraintManager()
            self.gripper_targets = None
            if self.lock:
                self.lock.close()
                self.lock = None

    def close(self):
        self.end()
        if self.physical is not None:
            self.physical.close()
        if self._station is not None:
            self._station.close()
            self._station = None
        self.feedback.close()
        if self.cameras:
            self.cameras.close()
