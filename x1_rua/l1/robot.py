"""Host implementation of the Fast-RUA bimanual proxy. Model calls are explicitly scoped."""

from time import monotonic

import numpy as np
from rua_harness.kernel.host import CallFailed, Stop
from rua_harness.motion.ik import SPEEDS
from rua_harness.motion.pose import angles_of, rotation_of
from rua_harness.robot import results as R
from scipy.spatial.transform import Rotation

from .. import native
from ..action import current, origin_turn
from ..agent.tools import ToolRegistry
from ..config import ARMS, HZ
from ..l0 import aperture
from ..l0.device import Paused, checkpoint
from ..l0.geometry import check_path
from ..l0.planner import Planner, interpolate, rotation_error
from . import feedback
from .records import ToolRecords
from .scene import Scene
from .vision import Vision, xyz_tuple

# Fast-RUA's bimanual world has +Y forward. X1 lift_link has +X forward.
BASIS = Rotation.from_euler("z", 90, degrees=True).as_matrix()


def angles(t):
    return angles_of(BASIS @ t[:3, :3])


def opening(goal):
    val = float({"open": 1.0, "close": 0.0}.get(goal, goal))
    if not 0 <= val <= 1:
        raise ValueError("Use open, close or [0,1]")
    return val


def joints(row, arm):
    if not isinstance(arm, str) or arm not in ARMS:
        raise ValueError("Provide arm first: robot.goto('left', xyz) or robot.goto('right', xyz)")
    i = 7 * ARMS.index(arm)
    return row[i : i + 6]


def holding(goal, real):
    """A residual can suggest contact. A requested partial opening alone is inconclusive."""
    if real > 0.92:
        return False if goal > 0.92 else None
    if real <= 0.055:
        return False
    return True if real - goal > 0.055 else None


class Robot:
    def __init__(self, device, instruction, cancel, segment, log, show):
        self.device, self.cancel, self.log = device, cancel, log
        self.vision = Vision(device.cameras, segment, show)
        self.plan = Planner()
        self.graph = vars(device).get("graph")
        self.coordinator = None
        self.descents = {}
        self.identify = None  # asks the session model which outlines match a named object
        self.spout_observation = None  # unbound mask, direction and outlet feature from this task
        self.check_fill = None
        self.instruction = instruction
        self.task_name = None
        row = device.state().copy()
        self.initial = row.copy()
        if (home := getattr(device, "home_joints", None)) is not None:
            self.initial.reshape(2, 7)[:, :6] = home
        self.origin = {a: self.pose(a, self.initial) for a in ARMS}
        self.goals = {a: float(row[i * 7 + 6]) for i, a in enumerate(ARMS)}
        self.goal_changed = dict.fromkeys(ARMS, 0.0)
        self.steps = 0
        self.fatal = None
        self.readings = []
        self.notices = []  # for the next feedback to the model, whatever its code prints
        self.records = ToolRecords()
        self.live_scene = None
        self.felt = set()  # arms whose last closing ended on a body
        self.generation = 0
        self.draw_scene = lambda packet: None
        self.perception = None
        self.after_motion = lambda state, grips: None
        self.emit = lambda *args, **kwargs: None
        if not getattr(device, "simulated", False):
            self.vision.on_find = lambda **fields: self.emit(
                "vision_find", turn=self.records.turn, rpc=self.call_id, **fields
            )
        self.api = ToolRegistry(self)
        self.before_tool = lambda name, spec: None
        self.after_tool = lambda name, args, kwargs, value: None

    def close_scene(self):
        self.vision.initial_tracks.clear()
        if self.live_scene:
            self.live_scene.close()
            self.live_scene = None

    def scene(self, generation=None, op=None, key=None, **kwargs):
        if generation is None and op is None:
            if not self.live_scene:
                self.generation += 1
                self.live_scene = Scene(self, self.generation)
            return self.generation
        if not self.live_scene or generation != self.generation:
            raise ValueError("场景已经关闭")
        if op == "close":
            self.close_scene()
            return True
        return self.live_scene.rpc(generation, op, key, **kwargs)

    def dispatch(self, name, args, kwargs):
        try:
            checkpoint(self.cancel)
            spec = self.api.resolve(name, args, kwargs)
            self.before_tool(name, spec)
            ids = getattr(self, "object_ids", None)
            call_args, call_kwargs = ids.arguments(name, args, kwargs, self.live_scene) if ids else (args, kwargs)
            result = spec.handler(*call_args, **call_kwargs)
            if ids:
                result = ids.result(name, result)
            checkpoint(self.cancel)
            if name == "measure":
                self.records.measure(result, self.vision.seq)
            elif name == "find" and isinstance(result, R.MaskList):
                label = args[1] if len(args) > 1 else kwargs.get("text")
                self.records.lookup(label, len(result) == 1)
            self.after_tool(name, args, kwargs, result)
            brief = f"{result.shape}" if isinstance(result, np.ndarray) else str(result)
            # Keep measured outcomes for history even if the cell did not print them.
            if name in ("goto", "gripper", "pour", "shake", "measure", "state", "task.prepare_shake", "task.shake"):
                self.readings.append(brief.strip()[:600])
            label = name if "." in name else f"robot.{name}"
            self.log(f"{label}  ·  {brief[:360]}")
            return result
        except Paused:
            raise Stop("Paused")
        except (CallFailed, TypeError, ValueError, IndexError, KeyError) as exc:
            if name in ("gripper", "pour", "shake", "task.prepare_shake", "task.shake"):
                self.records.failure(f"{name}{args}", exc)
            if isinstance(exc, CallFailed):
                self.log(f"{exc.kind} · {exc.text}")
                raise
            raise CallFailed("NotExecuted" if name == "goto" else "ValueError", str(exc)) from exc
        except Exception as exc:
            self.fatal = exc
            raise Stop(str(exc)) from exc

    def pose(self, arm, row):
        return self.plan.fk(arm, joints(row, arm))

    def task(self):
        return R.TaskInfo(
            self.instruction,
            None,
            None,
            {a: (xyz_tuple(t[:3, 3]), angles(t)) for a, t in self.origin.items()},
            self.task_name,
        )

    @property
    def call_id(self):
        return (current.get() or {}).get("id")

    def state(self):
        snapshot = getattr(self.device, "state_with_grippers", None)
        row, history = snapshot() if snapshot else (self.device.state(), {})
        arms = {}
        for i, a in enumerate(ARMS):
            t, start = self.pose(a, row), self.origin[a]
            ratio, goal = float(row[7 * i + 6]), self.goals[a]
            frames = history.get(a, ())
            kept = a in self.felt or self.live_scene is not None and a in self.live_scene.held
            effort = frames[-1].effort if frames else None
            held = (
                holding(goal, ratio)
                if effort is None
                else feedback.gripper_contact(
                    goal, ratio, frames, self.goal_changed[a],
                    feedback.KEPT_THRESHOLD if kept else feedback.EFFORT_THRESHOLD,
                )
            )
            arms[a] = R.ArmStatus(
                a,
                xyz_tuple(t[:3, 3]),
                angles(t),
                ratio,
                goal,
                held,
                xyz_tuple(joints(row, a)),
                float(np.linalg.norm(t[:3, 3] - start[:3, 3])),
                float(np.degrees(np.linalg.norm(rotation_error(t[:3, :3], start[:3, :3])))),
                effort=effort,
                width_m=(aperture.SIM_STROKE * ratio if getattr(self.device, 'simulated', False)
                         else aperture.measured_width(ratio)),
                initial_pose=(*xyz_tuple(start[:3, 3]), *angles(start)),
                initial_joints=xyz_tuple(joints(self.initial, a)),
            )
        return R.Status(None, None, arms)

    def run_path(self, paths, grips=None):
        """Submit through the task's execute_plan action. Only the station coordinator streams its paths."""
        checkpoint(self.cancel)
        if self.graph:
            return self.graph.execute(self._execute_path, (paths, grips), {})
        return self._execute_path(paths, grips)

    def _execute_path(self, paths, grips=None):
        clocks = {side: feedback.FeedbackClock() for side in paths}
        # Fast-RUA bounds command increments. Check the first step against a
        # fresh reading after SDK activation, which can take several seconds.
        step_limit = SPEEDS["v1"].joint
        if any(not native.core.continuous(p, step_limit) for p in paths.values()):
            raise CallFailed("NotExecuted", "Discontinuous joint path.")
        started = set()

        def monitor(side, sample, previous):
            clocks[side].check(side, sample)
            if side not in started:
                if np.max(abs(sample.joints - previous)) > step_limit:
                    raise CallFailed("NotExecuted", f"{side} moved before execution. Check the new state.")
                started.add(side)
            return False

        if self.live_scene:
            self.live_scene.begin_motion(paths)
        for side, goal in (grips or {}).items():
            if goal != self.goals[side]:
                self.goal_changed[side] = monotonic()
        # Even an interrupted move can disturb a previously measured object.
        self.records.motion_seq = self.vision.seq
        self.vision.initial_tracks.clear()
        try:
            motion = {"rpc": self.call_id, "turn": origin_turn(self),
                          "arms": sorted(set(paths) | set(grips or {}))}
            self.emit("motion", **motion, status="SUBMITTED")
            try:
                executor = self.coordinator or self.device
                steps = executor.execute(paths, grips, monitor=monitor)
            except Exception:
                self.emit("motion", **motion, status="UNKNOWN")
                raise
            self.emit("motion", **motion, status="RETURNED", steps=steps)
        finally:
            if self.live_scene:
                self.live_scene.end_motion()
            invalidate = getattr(self.device.cameras, "invalidate", None)
            if invalidate:
                invalidate()
        self.steps += steps
        grips = {arm: float(goal) for arm, goal in (grips or {}).items()}  # a closing ends where it felt the body
        self.goals.update(grips)
        if paths:
            feedback.settle(self.device, paths, self.cancel, clocks)
        self.after_motion(self.device.state(), grips)
        return steps

    def gripper(self, arm, opening_ratio):
        if arm not in ARMS:
            raise ValueError("Use left or right")
        goal = opening(opening_ratio)
        steps = self.run_path({}, {arm: goal})
        return self.grip_result(arm, goal, steps, self.state()[arm])

    @staticmethod
    def grip_result(arm, goal, steps, status):
        """Build the same feedback record for single and paired gripper commands."""
        return R.Grip(
            arm,
            status.gripper,
            status.width_m,
            status.holding,
            steps,
            goal,
            effort=status.effort,
        )

    def wait(self, n):
        if not 0 <= n <= 200 or int(n) != n:
            raise ValueError("wait needs 0 to 200 steps")
        if self.cancel.wait(n / HZ):
            raise Paused()
        self.steps += n
        return R.Waited(int(n), step_s=1 / HZ)

    def goto(
        self,
        arm,
        xyz=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        grip=None,
        path="auto",
        dry_run=False,
        contact=False,
        gentle=False,
        initial=False,
    ):
        if type(initial) is not bool or (initial and (
            any(x is not None for x in (xyz, by, pitch, yaw, roll, grip)) or contact or path != "auto"
        )):
            raise ValueError("initial=True 单独指定初始关节目标，保持夹爪开度")
        row = self.device.state()
        t = self.pose(arm, row)
        if initial:
            target = self.origin[arm]
            return self._move(arm, row, target[:3, 3], target[:3, :3], None, path, dry_run,
                              gentle, allow_detour=True, exact=joints(self.initial, arm))
        dst = t[:3, 3].copy() if xyz is None else np.array(getattr(xyz, "xyz", xyz), float)
        if by is not None:
            dst = dst + np.asarray(by, float)
        ang = tuple(float(a if a is not None else b) for a, b in zip((pitch, yaw, roll), angles(t)))
        rot = BASIS.T @ rotation_of(*ang)
        return self._move(
            arm, row, dst, rot, grip, path, dry_run, gentle or contact,
            allow_detour=by is None and not contact,
        )

    def arc(self, arm, center, angle, *, axis="z", grip=None, speed=None, dry_run=False):
        """Single-arm profile's arc expressed on a chosen X1 arm, outside the bimanual proxy."""
        row = self.device.state()
        t = self.pose(arm, row)
        if isinstance(axis, str):
            axis = np.eye(3)["xyz".index(axis.lstrip("-"))] * (-1 if axis.startswith("-") else 1)
        axis = np.asarray(axis, float)
        if np.linalg.norm(axis) == 0 or not -180 <= angle <= 180:
            raise ValueError("Supply an axis and an angle in [-180,180]")
        r = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.radians(angle)).as_matrix()
        c = np.asarray(center, float)
        return self._move(
            arm,
            row,
            c + r @ (t[:3, 3] - c),
            r @ t[:3, :3],
            grip,
            "line",
            dry_run,
            speed is not None and speed < 0.18,
            c,
        )

    def _move(self, arm, row, dst, rot, grip, path, dry_run, gentle, arc=None, *, allow_detour=False, exact=None):
        if dst.shape != (3,) or not np.isfinite(dst).all() or not np.isfinite(rot).all():
            raise ValueError("Expected finite 3D position and angles")
        t = self.pose(arm, row)
        goal_angles = angles_of(BASIS @ rot)
        result = R.Move(
            arm,
            False,
            False,
            xyz_tuple(dst),
            goal_angles,
            xyz_tuple(t[:3, 3]),
            angles(t),
            path="arc" if arc is not None else "line" if path == "auto" else path,
            dry_run=dry_run,
        )
        try:
            grips = {} if grip is None else {arm: opening(grip)}
            frame = None
            if self.live_scene and (dry_run or path == "auto"):
                frame = self.live_scene.fresh()
                if any(not (v["visible"] or v.get("attached")) for v in frame.items.values()):
                    raise ValueError("场景中存在丢失的目标")
            if self.graph and frame is None:
                if self.live_scene is None:
                    self.scene()
                frame = self.live_scene.current()
            if frame is not None and path == "auto" and allow_detour:
                rows, _, via = self.plan.route(
                    arm, row, dst, rot, frame.world, grips=grips, gentle=gentle,
                    cancelled=self.live_scene.closing, exact=exact,
                )
                if via != "direct":
                    result.path = via
            else:
                rows = (interpolate(joints(row, arm), exact, gentle) if exact is not None else
                        self.plan.cartesian(arm, joints(row, arm), dst, rot, path, gentle, arc))
                if frame is not None:
                    check = check_path(self.plan.kin, frame.world, row, {arm: rows}, grips)
                    if not check.ok:
                        raise ValueError(check.reason)
        except ValueError as e:
            self.records.move_failed(result, e if dry_run else f"NotExecuted: {e}")
            if not dry_run:
                raise
            result.notes.append(str(e))
            return result
        result.steps = len(rows)
        result.reached = True if dry_run else None
        if dry_run:
            return result
        try:
            result.steps = self.run_path({arm: rows}, grips)
        except CallFailed as exc:
            self.records.move_failed(result, f"{exc.kind}: {exc.text}")
            raise
        measured = self.device.state()
        if exact is not None and not np.all(np.abs(joints(measured, arm) - exact) <= feedback.SETTLE_RAD):
            raise CallFailed("Blocked", f"{arm} 未回到初始关节位")
        actual = self.pose(arm, measured)
        result.moved = True
        result.at, result.angles = xyz_tuple(actual[:3, 3]), angles(actual)
        result.err_mm = float(np.linalg.norm(actual[:3, 3] - dst) * 1000)
        result.err_deg = float(np.degrees(np.linalg.norm(rotation_error(actual[:3, :3], rot))))
        result.lag_mm = float(np.linalg.norm(self.plan.fk(arm, rows[-1])[:3, 3] - actual[:3, 3]) * 1000)
        return result
