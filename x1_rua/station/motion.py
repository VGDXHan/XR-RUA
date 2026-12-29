"""Per-arm motion tickets and automatic object attachment."""

import re
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import wait as finished
from contextlib import contextmanager
from contextvars import copy_context
from dataclasses import dataclass, replace
from functools import partial
from threading import Event, Lock
from time import monotonic

import numpy as np
from rua_harness.kernel.host import CallFailed
from rua_harness.motion.pose import angles_of, rotation_of
from rua_harness.robot.results import Waited
from scipy.spatial.transform import Rotation

from .. import skills
from ..action import current, monitor_scope, origin_turn
from ..config import ARMS, HZ
from ..l0 import aperture, motion
from ..l0.device import Paused
from ..l0.grasp import projected_width
from ..l0.joint_planner import _iter_ik_goals
from ..l0.kinematics import DEFAULT_TCP_OFFSET
from ..l0.planner import rotation_error
from ..l1 import follow
from ..l1.motion_log import blocked_evidence, planning_failure
from ..l1.object_fusion import SURFACE
from ..l1.plan_view import StationDisplay, planning_view
from ..l1.robot import BASIS, angles, joints, opening
from ..l1.scene import JOINT_TOLERANCE, SHIFT
from . import place
from .coordinator import TrajectoryCoordinator
from .planning import Approach, StationPlanner, TargetMoved
from .scene import StationScene, body_state
from .slip import LOST_S, SlipWatch
from .squeeze import FELT, HOLD_MM, Closing, Release

POSITION_TOLERANCE_MM = 15  # the left hand stops about 12 mm low, J4 sags by 2 degrees (user, 2026-12-24)
HELD_CENTER_Z_MM = 25  # vertical sag up to 23.3 mm positioning a held object (X1, 2026-12-27)
ANGLE_TOLERANCE_DEG = 10  # of the hand or of any joint on arrival. The position decides (user, 2026-12-24)
TRACK_REPLANS = 5  # new plans for a target that moved while the last one was made
GRASP_ATTEMPTS = 3
OPEN_RATIO = 0.9
CLOSE_S = 0.75  # the grippers' own time to close
BETWEEN_PADS_M = 0.01  # tolerance when deciding which object the pads enclose
POINTS = ("grip", "center", "top")
UNREACHED = "无逆解"
UPRIGHT = 0.996  # cosine of the largest tilt that still counts as upright, 5 degrees
HOLD_RAD = np.radians(3.5)  # an arm farther from its last command than this was moved by something else
BACK_OUT_M = 0.10  # retrace the final approach after a missed grasp only
WAIT_TICKS = 5  # a wait looks this often whether it has to end
# What a result will hold. A ticket has the same fields, still empty, while it runs or when it failed.
MOVED = (
    "target_pose", "actual_pose", "err_mm", "err_deg", "top", "tilt", "clearance", "closest", "contact", "duration",
)
HAND = ("opening", "width_m", "holding", "attached")
FIELDS = {
    "goto": ("reached", *MOVED, *HAND, "stop_reason", "lowered_mm", "j2_drop", "followed_mm"),
    "gripper": (*HAND, "candidates", "goal"),
    "grasp": (*HAND, "attempts", "err_mm", "err_deg"),
    "pour": ("message", "seconds", "spout_off_deg", "level", "flow_seen", "target_reached"),
    "shake": ("message",),
}


def coords(value):
    if value is None:
        return None
    v = np.asarray(value, dtype=float)
    if v.shape != (3,) or not np.isfinite(v).all():
        raise ValueError("位置使用 [x, y, z]，单位米。角度用 pitch、yaw、roll")
    return v


def pose_errors(actual, position, rotation):
    distance = np.linalg.norm(position - actual[:3, 3])
    angle = np.linalg.norm(rotation_error(actual[:3, :3], rotation))
    return float(distance * 1000), float(np.degrees(angle))


def explain(reason, items, held):
    """Name the objects in a collision message and say what can be changed."""
    clash = False
    for pair in re.findall(r"([^\s：；，]+) / ([^\s：；，]+)", reason):
        sides = set()
        for name in pair:
            if match := re.match(r"(left|right)[._]", name):
                sides.add(match[1])
            sides.update(arm for arm, obj in held.items() if obj[0] == name)
        clash |= len(sides) == 2
    text = re.sub(r"\bO\d+\b", lambda m: items[m[0]]["label"] if m[0] in items else m[0], reason)
    if clash and "间距不足" not in reason:
        text += "。两手或手中物体相撞，可换位置、角度或抓法"
    return text


@dataclass(frozen=True)
class MotionRequest:
    """One hand target. Without a position the hand turns in place about `point`."""

    key: str | None = None
    at: np.ndarray | None = None
    by: np.ndarray | None = None
    angles: tuple = (None, None, None)  # absolute pitch, yaw, roll in degrees
    point: str = "grip"
    initial: bool = False
    path: str = "auto"
    gentle: bool = False

    @property
    def turning(self):
        return self.key is None and not self.initial and self.at is None and self.by is None

    @property
    def flexible(self):
        """May take a detour. Relative moves and turns in place go exactly where they were told."""
        return self.path == "auto" and self.key is None and self.by is None and not self.turning

    def __str__(self):
        """What was asked for, for the memory."""
        if self.initial:
            return "回到起始位"
        parts = []
        for name, value in (("移到", self.at), ("移动", self.by)):
            if value is not None:
                parts.append(f"{name} ({', '.join(f'{v:.3f}' for v in value)})")
        turns = zip(("pitch", "yaw", "roll"), self.angles, strict=True)
        parts += [f"{name} {v:g}°" for name, v in turns if v is not None]
        return ("原地转到 " if self.turning else "") + " ".join(parts)


@dataclass(frozen=True)
class Aim:
    """Where the hand has to be for a request, and where that puts what it holds."""

    xyz: np.ndarray
    rot: np.ndarray
    start: np.ndarray  # the reference point now and at the goal
    end: np.ndarray
    turn: float
    load: dict

    @property
    def pose(self):
        return np.r_[self.xyz, angles_of(BASIS @ self.rot)]

    def waypoints(self, tcp):
        """Turn about the reference point while it moves on a straight line."""
        delta = Rotation.from_matrix(self.rot @ tcp[:3, :3].T).as_rotvec()
        arm = tcp[:3, 3] - self.start
        travel = np.linalg.norm(self.end - self.start) + self.turn * np.linalg.norm(arm)
        times = np.linspace(0.0, 1.0, max(1, int(np.ceil(max(travel / 0.006, self.turn / 0.04)))) + 1)[1:]
        turns = Rotation.from_rotvec(times[:, None] * delta).as_matrix()
        points = self.start + times[:, None] * (self.end - self.start) + turns @ arm
        return list(zip(points, turns @ tcp[:3, :3], strict=True))


class Motion:
    def __init__(self, robot):
        self.robot = robot
        self.env = robot.device
        robot.generation += 1
        self.physical = getattr(self.env, "physical", None)
        if self.physical is not None:
            self.scene = self.physical.attach(robot)
        else:
            self.scene = robot.live_scene = StationScene(robot, robot.generation)
        self.planner = StationPlanner(robot, self.scene)
        self.workers = {
            arm: ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"station-{arm}") for arm in ARMS
        }
        self.aside = ThreadPoolExecutor(max_workers=2, thread_name_prefix="station-aside")  # hands that open meanwhile
        self.jobs = {}
        self.tickets = {}
        self.outcomes = {}
        self.serial = 0
        self.abort = Event()
        self.halt = ""  # why both arms stand still until resume()
        self.halting = Lock()
        self.guarded = False
        self.done, self.doing = [], []  # what was done so far, one line each, and what is under way or queued
        self.attachment_lock = Lock()
        self.stats = []
        self.travelled = {}
        self.handled = {}  # when the fingers of each arm last came to rest
        self.moveit = robot.graph.planner
        robot.coordinator = self.coordinator = TrajectoryCoordinator(robot, self.scene, self.abort)
        self.on_slip = self.interrupt  # the session passes it on to its turn
        if self.physical is not None:
            self.coordinator.sent.update(self.physical.sent)
            self.watch = self.physical.watch
        else:
            self.watch = SlipWatch(self.env, self.scene, self._slipped)

    def close(self):
        self.abort.set()
        if not self.scene.persistent:
            self.watch.close()
        for worker in (*self.workers.values(), self.aside):
            worker.shutdown(wait=True, cancel_futures=True)
        self.coordinator.close()

    def label(self, key):
        item = self.scene.frame.items.get(key) if self.scene.frame else None
        return item["label"] if item else key

    def vessel(self, key):
        """Use the matched outlet for this grasp, without changing the tracked identity."""
        vessel = skills.vessel(self.label(key))
        for arm, body in self.scene.held.items():
            if body[0] == key and (feature := self.scene.pickup_items[arm].get("spout_feature")):
                vessel.pop("spout_deg", None)
                vessel["spout_feature"] = feature
        return vessel

    def interrupt(self, reason):
        """Stop both arms and take no action until resume(). A pour that has begun ends and rights itself first."""
        with self.halting:
            self.halt = self.halt or reason
            if not self.guarded:
                self.abort.set()

    def resume(self):
        with self.halting:
            self.halt = ""
            self.abort.clear()

    @contextmanager
    def uninterrupted(self):
        """What may not stop half way. A request to stop shows in `halt` and takes effect after this."""
        with self.halting:
            self.check()
            self.guarded = True
        try:
            yield
        finally:
            with self.halting:
                self.guarded = False
                if self.halt:
                    self.abort.set()

    def check(self):
        if self.abort.is_set() or self.halt or self.scene.closing():
            raise CallFailed("Blocked", self.halt or "动作已取消")

    def _slipped(self, arm, resistance):
        label = self.label(self.scene.held[arm][0]) if arm in self.scene.held else "物体"
        self.on_slip(f"{arm} 没夹牢{label}，夹爪阻力 {resistance:.2f} 已低了 {LOST_S:g} 秒。可放下后换个位置或角度重抓")

    def status(self):
        return {a: "done" if j.done() else "running" for a, j in self.jobs.items()}

    def motion_status(self, ticket):
        if type(ticket) is not int:
            raise ValueError("无效运动编号")
        if ticket in self.outcomes:
            return self.outcomes[ticket]
        if ticket not in self.tickets:
            raise ValueError("未知运动编号")
        arm, kind, future = self.tickets[ticket]
        fields = dict.fromkeys(FIELDS[kind])
        if not future.done():
            return {"status": "running", **fields}
        if future.cancelled() or future.exception() is not None:
            reason = "动作已取消" if future.cancelled() else self._reason(future.exception())
            if kind == "goto":
                fields["reached"] = False
            return {"status": "failed", "reason": reason, **fields}
        return {**fields, **future.result()[arm]}

    def gripper(self, arm, opening_ratio, *, wait=True):
        if arm not in ARMS or type(wait) is not bool:
            raise ValueError("选择 left/right，wait 传布尔值")
        goal = opening(opening_ratio)

        def run():
            grip = self._grips({arm: (goal, None)})[arm]
            return {arm: grip if wait else {**vars(grip), "status": "completed", "reason": ""}}

        result = self.submit(arm, "gripper", run, wait, lambda: "按阻力合爪" if goal == 0 else f"爪子开到 {goal:.2f}")
        return result if wait or goal == 0 else {**result, "goal": goal}

    def _between_pads(self, arm):
        """Tracked objects that the open fingers of this arm enclose now."""
        frame = self.scene.current()
        at = self.robot.pose(arm, self.env.state())[:3, 3]
        return self._enclosed(frame, at)

    @staticmethod
    def _enclosed(frame, at):
        found = []
        for key, item in frame.items.items():
            if not item.get("visible") or item.get("attached"):
                continue
            away = np.abs(at - np.asarray(item["center"]))
            half = np.asarray(item["size"]) / 2 + BETWEEN_PADS_M
            across = np.linalg.norm(away[:2]) if item.get("shape") in ("cylinder", "sphere") else max(away[:2])
            if across <= max(half[:2]) and away[2] <= half[2]:
                found.append(key)
        return found

    def _grips(self, commands):
        """Both grasp and close use resistance. Only a positive opening specifies a position."""
        scene = self.scene
        goals, targets, unclear = {}, {}, {}
        before = self.robot.state()
        closing, require_contact = {}, set()
        letting_go = {arm for arm, (goal, _) in commands.items() if goal is not None and goal > before[arm].gripper}
        for arm, (goal, target) in commands.items():
            held = scene.held.get(arm)
            key = held[0] if held else target or scene.contact.get(arm)
            by_effort = goal is None or goal == 0
            narrowing = by_effort or goal < before[arm].gripper
            if key is None and narrowing:
                found = self._between_pads(arm)
                if len(found) == 1:
                    key = found[0]
                elif found:
                    unclear[arm] = [scene.frame.items[k]["label"] for k in found]
            if key and not held:
                # Adjusting the free space around a released object need not pick it up again.
                if by_effort or (narrowing and key not in scene.released):
                    require_contact.add(arm)
                if target is None and narrowing:
                    self._ask_spout(key, arm)
                targets[arm] = key
            if by_effort:
                vessel = self.vessel(key) if key else {}
                closing[arm] = Closing(
                    threshold=vessel.get("grip_threshold", FELT),
                    hold_mm=vessel.get("grip_hold_mm", HOLD_MM),
                )
                goals[arm] = closing[arm]
            else:
                goals[arm] = Release(goal) if held and arm in letting_go else goal
        self.robot.felt -= set(commands)
        self.watch.opening |= letting_go
        try:
            steps = self.robot.run_path({}, goals)
            goals = {arm: float(goal) for arm, goal in goals.items()}
            self.robot.felt |= {arm for arm in closing if closing[arm].felt}
            results = self._confirm(goals, targets, require_contact, steps)
        finally:
            self.watch.opening -= letting_go
            self.handled |= dict.fromkeys(commands, monotonic())
        for arm, labels in unclear.items():
            results[arm].candidates = labels  # several objects between the pads, none was bound
        return results

    def _confirm(self, goals, targets, require_contact, steps):
        """Bind or release by measured contact, then report what the hands really hold."""
        # Only the attachment transition needs a fresh scene reflecting the previous one.
        with self.attachment_lock:
            return self._confirm_in_scene(goals, targets, require_contact, steps)

    def _confirm_in_scene(self, goals, targets, require_contact, steps):
        scene = self.scene
        state = self.robot.state()
        results = {arm: self.robot.grip_result(arm, goal, steps, state[arm]) for arm, goal in goals.items()}
        if any(grip.holding is True for arm, grip in results.items() if arm in targets):
            scene.current(monotonic())  # what the hand has taken is bound where it is now
        errors = []
        for arm, grip in results.items():
            held = scene.held.get(arm)
            if held and grip.holding is False:
                scene.rpc(scene.generation, "detach", held[0], arm=arm)
                scene.contact[arm] = held[0]  # still between the fingers and against the claw
            elif arm in targets and grip.holding is True:
                scene.rpc(scene.generation, "attach", targets[arm], arm=arm)
            # An attachment changes the set of tracked bodies. Wait for the
            # new snapshot before verifying a second attachment or moving.
            scene.current()
            grip.attached = scene.held.get(arm, (None,))[0]
            if arm in targets and arm in require_contact and grip.holding is not True:
                errors.append(f"{arm} 合爪后未确认目标接触")
            if grip.goal == 1 and (grip.opening <= 0.95 or grip.attached is not None):
                if grip.attached is None and grip.opening <= 0.95:
                    errors.append(
                        f"{arm} 未确认松爪（当前开度 {grip.opening:.2f}，可能被外物卡住，可先移开或退回后再松爪）"
                    )
                else:
                    errors.append(f"{arm} 未确认松爪")
        if errors:
            raise CallFailed("Blocked", "，".join(errors))
        return results

    def grasp(self, key, arm=None, *, pitch=None, yaw=None, wait=True):
        """Take hold of one object: open, follow it with goto, close, confirm, retry."""
        if arm not in (None, *ARMS) or type(wait) is not bool:
            raise ValueError("arm 选 left、right 或省略，wait 传布尔值")
        for name, value, low, high in (("pitch", pitch, 0, 90), ("yaw", yaw, -180, 180)):
            if value is not None and not low <= float(value) <= high:
                raise ValueError(f"{name} 应在 {low} 到 {high} 度之间")
        frame = self.scene.current()
        item = frame.items.get(key)
        if not item or not item.get("visible"):
            raise ValueError("当前没有该目标的可见几何观测")
        if arm is None:
            free = [a for a in ARMS if a not in frame.world.held and (a not in self.jobs or self.jobs[a].done())]
            if not free:
                raise ValueError("双手都已占用")
            near = "left" if item["center"][1] >= 0 else "right"
            arm = near if near in free else free[0]
        return self._submit("grasp", arm, MotionRequest(key=key, angles=(pitch, yaw, None)), wait)

    def _grasp(self, commands):
        """The active arm owns its approach, closure and feedback until the grasp finishes."""
        scene, results = self.scene, {}
        targets = {arm: cmd.key for arm, cmd in commands.items()}
        for arm, key in targets.items():
            self._ask_spout(key, arm)
        for attempt in range(1, GRASP_ATTEMPTS + 1):
            row = self.env.state()
            closed = {a: (1.0, None) for a in targets if row[7 * ARMS.index(a) + 6] < OPEN_RATIO}
            standing = [arm for arm in closed if arm in scene.contact or arm in self.travelled]
            around = {arm: scene.contact.pop(arm, None) for arm in standing}
            if around:
                self._grips({arm: closed.pop(arm) for arm in around})
                self._back_out(around)
            if attempt > 1:
                for arm, key in targets.items():
                    self._ask_spout(key, arm)
            requests = {arm: commands[arm] for arm in targets}
            # Nothing stands between the fingers of the other hands. They open while the way is planned.
            opening = {arm: self.aside.submit(copy_context().run, self._grips, {arm: grip}) for arm, grip in closed.items()}
            items = scene.current().items
            catching = len(targets) == 1 and all(
                follow.speed(items.get(key, {})) > follow.MOVING for key in targets.values()
            )
            reason = ""
            try:
                # With a moving target the hand goes along with it while it closes.
                moved = self._execute(requests, False, catch=catching, opening=opening)
            finally:
                finished(opening.values())
            if catching:
                reason = next(iter(moved.values())).get("grip_error", "")
            else:
                now = scene.current().items
                for arm, key in targets.items():
                    scene.reached[arm] = {key: now[key] if now.get(key, {}).get("visible") else items[key]}
                try:
                    self._grips({arm: (None, key) for arm, key in targets.items()})
                except CallFailed as exc:
                    reason = exc.text
            state = self.robot.state()
            for arm in list(targets):
                if scene.held.get(arm, (None,))[0] == targets[arm]:
                    s = state[arm]
                    results[arm] = {
                        "status": "completed", "reason": "", "attached": targets.pop(arm), "holding": s.holding,
                        "opening": s.gripper, "width_m": s.width_m, "attempts": attempt,
                        "err_mm": moved[arm]["err_mm"], "err_deg": moved[arm]["err_deg"],
                    }
            if not targets:
                return results
            self.robot.log(f"{'、'.join(targets)} 第 {attempt} 次未夹住 · {reason}")
        raise CallFailed("Blocked", f"{'、'.join(targets)} 试过 {GRASP_ATTEMPTS} 次仍未夹住。{reason}")

    def _ask_spout(self, key, arm=None):
        """Only a matching explicit reading can travel with a directional vessel."""
        vessel = self.vessel(key)
        previous = self.scene.grasp_spouts.get(arm)
        required = vessel.get("spout_feature") or (previous and previous[0] == key)
        if required or self.robot.spout_observation is not None:
            reading = self.scene.spout_for(key)
            self.check()
            if reading is not None:
                degrees, feature = reading
                self.robot.log(f"抓前壶嘴 · {self.label(key)} · 视觉估计 {degrees:.0f}°")
                if arm is not None:
                    self.scene.grasp_spouts[arm] = key, degrees, feature
                return
            if required:
                self.robot.log(f"抓前壶嘴 · {self.label(key)} · 出液方向未确认")
                raise ValueError(f"未确认{self.label(key)}的出液方向，本次接近或合爪指令未下发，请按该物体的手册测向")

    def spout(self, key):
        """Use a calibrated or explicitly measured outlet. Otherwise allow any pour direction."""
        vessel = self.vessel(key)
        if (known := vessel.get("spout_deg")) is not None:
            return np.radians(known) + self.scene.turned.get(key, 0.0)
        if not vessel.get("spout_feature"):
            return None
        arm = next(a for a, body in self.scene.held.items() if body[0] == key)
        degrees, _ = self.scene.pickup_items[arm].get("spout", (None, ""))
        if degrees is None:
            raise ValueError(f"抓取前未确认{self.label(key)}的出液方向，请按该物体的手册测向后重抓")
        return np.radians(degrees)

    def way_back(self, arm, rows):
        """The way a hand came in, backwards, until it is BACK_OUT_M away."""
        at = self.robot.plan.fk(arm, rows[-1])[:3, 3]
        back = rows[::-1]
        far = [np.linalg.norm(self.robot.plan.fk(arm, q)[:3, 3] - at) >= BACK_OUT_M for q in back]
        return back[: int(np.argmax(far)) + 1 if any(far) else len(back)]

    def _start(self, row, within=HOLD_RAD):
        """Where new paths begin: at the angles last sent, which hold a sagging arm where it is measured.

        Starting at the measured angles would let go of that support, and the arm would sag by as much again.
        """
        start = row.copy()
        for arm, sent in self.coordinator.sent.items():
            if np.max(np.abs(sent - joints(row, arm))) <= within:
                joints(start, arm)[:] = sent
        return start

    def supported(self, row, paths, within=HOLD_RAD):
        """What to send so that the arms follow these paths as measured.

        A sagging arm is held by angles a little above it. It keeps that lead, so it starts without sinking further and
        what it carries follows the path itself. Farther off than `within` it is taken to have been moved.
        """
        support, limits = self._start(row, within) - row, self.robot.plan.kin.limits
        return {arm: np.clip(rows + joints(support, arm), *limits(arm)) for arm, rows in paths.items()}

    def send(self, row, paths):
        self.robot.run_path(self.supported(row, paths))

    def _back_out(self, around):
        """Leave a body along the path the hand came in on. `around` gives the body between the fingers of each arm."""
        row, paths = self._start(self.env.state()), {}
        for arm in around:
            rows = self.travelled.pop(arm, None)
            if rows is None or np.max(np.abs(rows[-1] - joints(row, arm))) > JOINT_TOLERANCE:
                continue
            back = self.way_back(arm, rows)
            paths[arm] = np.vstack((joints(row, arm), back[5:-1:5], back[-1:]))
        if paths:
            frame = self.scene.current()
            with planning_view(self.robot, frame, next(iter(paths))):
                way = motion.trace(row, frame.world, paths, gentle=True, targets=around)
            self.robot.run_path(way.rows)
            self.scene.current(monotonic())

    def bind(self, arm, key):
        """Associate an object already in the hand, in order with this arm's actions."""
        if arm not in ARMS:
            raise ValueError("arm 选择 left 或 right")

        def run():
            scene = self.scene
            with self.attachment_lock:
                scene.current(monotonic())
                with scene.cv:
                    frame = scene.fresh()
                    item = scene.measured_target(frame, key)
                    state = self.robot.state()[arm]
                    if state.holding is not True or state.effort is None or state.width_m is None:
                        raise ValueError("夹爪接触或夹距未确认，请复核实测状态")
                    closing = self.robot.plan.kin.fk_and_jacobian(arm, state.joints, tcp_offset=None)[0][:3, 1]
                    if abs(state.width_m - projected_width(item, closing)) > SURFACE:
                        raise ValueError("实测夹距与目标宽度不符，请复核目标和尺寸")
                    offset = np.subtract(item["center"], state.at)
                    if (abs(offset @ closing) > BETWEEN_PADS_M
                            or self._enclosed(frame, state.at) != [key]):
                        raise ValueError("指间未唯一确认该目标，请复核跟踪和抓握位置")
                    scene.attachment("bind", key, arm)
                    scene.revision += 1
                    scene.cv.notify_all()
                scene.current()
                return {arm: {"attached": key, "holding": True, "width_m": state.width_m}}

        return self.submit(arm, "bind", run, True, lambda: f"绑定持物 {self.label(key)}")

    def _contact(self, arm, target, wait, dry_run):
        """Approach a held centre and descend without opening the hand."""
        def run():
            scene = self.scene
            frame = scene.current()
            if arm not in frame.world.held:
                raise ValueError(f"{arm} 没有拿着物体")
            if frame.world.table is None:
                raise ValueError("接触下放：没有看到桌面")
            planned = None
            if target is not None:
                # Reject an unknown support distance before any positioning motion.
                place.lowest_z(frame.world, arm, self.robot.pose(arm, self.env.state()))
                # Leave the positioning tolerance for the contact-controlled descent.
                above = target + [0, 0, POSITION_TOLERANCE_MM / 1000]
                approach = {arm: MotionRequest(at=above, point="center", gentle=True)}
                if dry_run:
                    planned = self._plan(approach, True)[0][arm][-1]
                else:
                    self._execute(approach, False)
                    self.check()
                    frame = scene.current()
            row = self.env.state()
            if planned is not None:
                row = row.copy()
                joints(row, arm)[:] = planned
            begin = row if planned is not None else self._start(row)
            tcp = self.robot.pose(arm, row)
            evidence = {}

            def solve():
                foot = place.lowest_z(frame.world, arm, tcp)
                support = place.support_z(frame, arm, tcp, foot)
                evidence["support_z_m"] = support
                down = max(foot - support, 0) + place.BEYOND_M
                evidence.update(foot_z_m=foot, descent_m=float(down))
                move = MotionRequest(by=np.array([0, 0, -down]))
                aim = self._aim(arm, move, begin, frame.world)
                knots = self._planned({arm: aim}, begin, partial(self._fixed, arm, move, begin, aim))
                return place.trace(None if dry_run else self.robot, arm, begin, frame, knots)

            trial = self._search("trace", frame, solve, stage="接触下放", details=evidence)
            if dry_run:
                return {"dry_run": True, "feasible": True, "reached": None, "reason": "",
                        "clearance": trial.clearance, "closest": explain(trial.nearest, frame.items, scene.held),
                        "contact": "", "nearest": None}
            path = place.descend(self.robot, arm, trial.rows[arm])
            lowered = round(float(tcp[2, 3] - self.robot.pose(arm, self.env.state())[2, 3]) * 1000, 1)
            state = self.robot.state()[arm]
            return {arm: {
                "status": "completed", "reason": "", "stop_reason": path.contact.stop_reason,
                "lowered_mm": lowered, "j2_drop": round(float(path.contact.unloaded), 2),
                "followed_mm": path.contact.followed_mm,
                "opening": state.gripper, "width_m": state.width_m, "holding": state.holding,
                "attached": scene.held.get(arm, (None,))[0],
            }}

        def text():
            held = self.scene.held.get(arm)
            action = f"下放 {self.label(held[0])}" if held else "下放"
            return action if target is None else f"{action}，目标中心 ({', '.join(f'{v:.3f}' for v in target)})"

        return run() if dry_run else self.submit(arm, "goto", run, wait, text)

    def away(self):
        """The arms that are measured away from their start."""
        delta = (self.env.state() - self.robot.initial).reshape(2, 7)[:, :6]
        return [arm for arm, d in zip(ARMS, delta, strict=True) if np.any(np.abs(d) > np.radians(ANGLE_TOLERANCE_DEG))]

    def return_checks(self):
        """Hands open and arms at their start, from the measured state alone."""
        return {"hands_open": bool(np.all(self.env.state()[[6, 13]] > 0.95)), "arms_home": not self.away()}

    def pause(self, ticks, over=lambda: False):
        """Hold still for so many ticks or until `over`. Returns the ticks that passed."""
        passed = 0
        while passed < ticks and not over():
            step = min(WAIT_TICKS, ticks - passed)
            self.robot.wait(step)
            passed += step
        return passed

    def wait(self, n=None):
        results = self.join()
        if n is None:
            return results
        if not 0 <= n <= 200:
            return self.robot.wait(n)  # says what is allowed
        self.pause(n, self.abort.is_set)
        self.check()
        return Waited(int(n), step_s=1 / HZ)

    def goto(
        self,
        arm,
        target=None,
        *,
        by=None,
        pitch=None,
        yaw=None,
        roll=None,
        point="grip",
        path="auto",
        gentle=False,
        contact=False,
        initial=False,
        key=None,
        dry_run=False,
        wait=True,
    ):
        if arm not in ARMS or not all(type(v) is bool for v in (wait, dry_run, initial, gentle, contact)):
            raise ValueError("选择 left/right，动作标志须为布尔值")
        if path not in ("auto", "line", "swing"):
            raise ValueError("path 须为 auto、line 或 swing")
        if point not in POINTS:
            raise ValueError("point 须为 grip、center 或 top")
        orientation = tuple(None if v is None else float(v) for v in (pitch, yaw, roll))
        if not all(v is None or np.isfinite(v) for v in orientation):
            raise ValueError("角度须为有限值，单位度")
        placed = target is not None or by is not None
        turned = any(v is not None for v in orientation)
        if (initial or key is not None) and (placed or turned or point != "grip" or path != "auto"):
            raise ValueError("回起始位和接近物体由工具决定位姿，不加位置、角度、point 或 path")
        if initial and key is not None:
            raise ValueError("initial=True 不能同时指定物体")
        if target is not None and by is not None:
            raise ValueError("目标位置和 by 只能选一项")
        if contact and (initial or key is not None or by is not None or turned or point == "top" or path != "auto"):
            raise ValueError("接触下放仅支持原地或指定持物中心坐标，保持当前姿态")
        if not (placed or turned or initial or key is not None or contact):
            raise ValueError("请给出物体、位置、by、角度或 initial=True。只读当前口部位置用物体的 .top")
        if path == "swing" and (not placed or point != "grip"):
            raise ValueError("path='swing' 只用于移动指尖中心")

        cmd = MotionRequest(key, coords(target), coords(by), orientation, point, initial, path, gentle)
        if contact and not dry_run:
            return self._contact(arm, cmd.at, wait, False)
        if dry_run:
            self.join(arm)
            load = {"top": None, "tilt": None, "nearest": None}
            try:
                if contact:
                    return self._contact(arm, cmd.at, wait, True)
                if key is None:
                    aim = self._aim(arm, cmd, self.env.state())
                    load |= aim.load | {"target_pose": aim.pose.tolist()}
                return self._execute({arm: cmd}, True)[arm]
            except Paused:
                self.check()  # an interruption ends the turn, not the session
                raise
            except ValueError as exc:
                load["nearest"] = getattr(exc, "nearest", None)
                return {"feasible": False, "reached": None, "dry_run": True, "reason": self._explain(str(exc)), **load}
        return self._submit("goto", arm, cmd, wait)

    def _explain(self, reason):
        frame = self.scene.frame
        return explain(reason, frame.items, self.scene.held) if frame else reason

    def _reason(self, exc):
        return self.halt or "动作已取消" if isinstance(exc, Paused) else self._explain(str(exc))

    def _aim(self, arm, cmd, row, world=None):
        """Turn a request into a hand pose. Reads the measured state and plans nothing."""
        tcp = self.robot.pose(arm, row)
        held = (world or self.scene).held.get(arm)
        geometry = getattr(held, "geometry", None)
        missing = geometry.missing if geometry else ()
        flange_tcp = np.eye(4)
        flange_tcp[:3, 3] = DEFAULT_TCP_OFFSET
        start = tcp[:3, 3]
        if cmd.point != "grip":
            if held is None:
                raise ValueError(f"{arm} 没有拿着物体，point 只能用 grip")
            required = {"top", "width"} if cmd.point == "top" else {"top", "bottom", "width"}
            if required.intersection(missing):
                if cmd.by is None or any(angle is not None for angle in cmd.angles):
                    raise ValueError(f"持物 {cmd.point} 未确认，请让相机看清所需边界")
            else:
                start = np.array(body_state(held[1], held[2], tcp @ np.linalg.inv(flange_tcp))[cmd.point])
        if cmd.initial:
            goal = self.robot.origin[arm].copy()
            end = goal[:3, 3]
        else:
            now = angles(tcp)
            rot = BASIS.T @ rotation_of(*(a if a is not None else b for a, b in zip(cmd.angles, now, strict=True)))
            if all(a is None for a in cmd.angles):
                rot = tcp[:3, :3]
            end = cmd.at if cmd.at is not None else start if cmd.by is None else start + cmd.by
            goal = np.eye(4)
            goal[:3, :3] = rot
            goal[:3, 3] = end + rot @ tcp[:3, :3].T @ (tcp[:3, 3] - start)
        turn = float(np.linalg.norm(rotation_error(tcp[:3, :3], goal[:3, :3])))
        load = {"top": None, "tilt": None}
        if held is not None:
            body = body_state(held[1], held[2], goal @ np.linalg.inv(flange_tcp))
            load = {"top": None if "top" in missing else body["top"], "tilt": body["tilt"]}
        return Aim(goal[:3, 3], goal[:3, :3], start, end, turn, load)

    def _reach(self, arm, aim, row):
        """Why a path to a pose failed, and the last reachable place on the way there."""
        plan, seed = self.robot.plan, joints(row, arm)

        def solves(xyz):
            try:
                return next(_iter_ik_goals(plan, arm, seed, xyz, aim.rot), None) is not None
            except ValueError:
                return False

        if solves(aim.xyz):
            return "终点够得到，但这条路走不通，可分段移动或换个次序", None
        begin = self.robot.pose(arm, row)[:3, 3]
        if not solves(begin):
            return "手臂在当前位置和终点都做不到这个角度，换角度", None
        near, far = 0.0, 1.0
        for _ in range(5):
            middle = (near + far) / 2
            near, far = (middle, far) if solves(begin + middle * (aim.xyz - begin)) else (near, middle)
        # The orientation is fixed, so the requested point shifts as much as the hand.
        nearest = aim.end + (near - 1) * (aim.xyz - begin)
        place = "、".join(f"{v:.3f}" for v in nearest)
        return f"手臂够不到终点，朝这个方向最远到 ({place})，未查碰撞", nearest.tolist()

    @staticmethod
    def _along(arm, aim, reason):
        """How far a path that has to be followed exactly can be followed."""
        stopped = re.search(rf"{arm} 第 (\d+)/(\d+) 个路径点", reason)
        if not stopped:
            return None
        done = (int(stopped[1]) - 1) / int(stopped[2])
        moves = [text for value, text in (
            (np.linalg.norm(aim.end - aim.start), f"移动 {np.linalg.norm(aim.end - aim.start) * done * 1000:.0f} mm"),
            (aim.turn, f"转 {np.degrees(aim.turn) * done:.0f}°"),
        ) if value > 1e-3]
        return f"关节到头，沿这条路最多{'、'.join(moves)}，未查碰撞", (aim.start + done * (aim.end - aim.start)).tolist()

    def _planned(self, aims, row, plan):
        try:
            return plan()
        except ValueError as exc:
            if UNREACHED not in str(exc):
                raise
            hints = {arm: hint for arm, aim in aims.items() if (hint := self._along(arm, aim, str(exc)))}
            hints = hints or {arm: self._reach(arm, aim, row) for arm, aim in aims.items()}
            error = ValueError("；".join(f"{arm} {text}" for arm, (text, _) in hints.items()))
            error.nearest = next(iter(hints.values()))[1] if len(hints) == 1 else None
            raise error from exc

    def _submit(self, kind, arm, cmd, wait):
        def run():
            if kind == "grasp":
                if arm in self.scene.current().world.held:
                    raise ValueError(f"{arm} 已持物")
                return self._grasp({arm: cmd})
            if cmd.key is not None:
                self._ask_spout(cmd.key)
            return self._execute({arm: cmd}, False)

        def text():
            if kind == "grasp":
                return f"抓起 {self.label(cmd.key)}"
            return f"移到 {self.label(cmd.key)} 旁" if cmd.key else str(cmd)

        return self.submit(arm, kind, run, wait, text)

    def _finish_view(self, arm):
        display = getattr(self.robot, "perception", None)
        if isinstance(display, StationDisplay):
            display.finish(arm)

    def submit(self, arm, kind, run, wait, text):
        """Queue one action of an arm. `text` names it for the memory once its turn has come."""
        previous, turn = self.jobs.get(arm), self.robot.records.turn
        monitor = monitor_scope.get()
        origin = current.get()
        if not wait:
            self.serial += 1
            ticket = self.serial
        if origin is not None:
            origin.update(arm=arm, queued_only=True)

        def line():
            return f"T{turn} · {arm} {text()}"

        def ordered():
            try:
                # The previous job on this worker has finished. Propagate its failure
                # before planning the next move from fresh feedback.
                if previous is not None:
                    previous.result()
                self.check()
                if origin is not None:
                    origin.pop("queued_only", None)
                action = line()
                if monitor:
                    monitor.start(origin["id"])
                if origin is not None:
                    origin["operation"] = action
                if not wait and origin:
                    self.robot.emit("motion_ticket", turn=turn, rpc=origin["id"], status="RUNNING")
                try:
                    result = run()
                except Exception as exc:
                    if origin is not None:
                        origin["reason"] = self._reason(exc)
                        if not wait:
                            self.robot.emit("motion_ticket", turn=turn, rpc=origin["id"],
                                            status="FAILED", reason=origin["reason"])
                        if not wait and (isinstance(exc, Paused) or self.halt):
                            origin["interrupted"] = True
                    self.done.append(f"{action}，未完成：{self._reason(exc)}")
                    raise
                self.done.append(action)
                if not wait and origin:
                    self.robot.emit("motion_ticket", turn=turn, rpc=origin["id"],
                                    status="COMPLETED", result=str(result[arm])[:1000])
                return result
            finally:
                if monitor:
                    monitor.release(origin["id"])
                if kind in ("grasp", "gripper"):
                    self.scene.grasp_spouts.pop(arm, None)
                self._finish_view(arm)
                self.doing.remove(pending)

        def pending():
            description = line()
            if monitor and not monitor.cancel.is_set():
                description += f" · {monitor.name} {monitor.instruction}，下放调速请求 {monitor.speed}% {monitor.reason}"
            if not wait:
                state = "排队中" if origin and origin.get("queued_only") else "执行中"
                description += f" · 运动票据 #{ticket} {state}"
            return description

        if monitor:
            monitor.reserve()
        self.doing.append(pending)
        self.jobs[arm] = self.workers[arm].submit(copy_context().run, ordered)
        if wait:
            return self.join(arm)[arm]
        self.tickets[ticket] = arm, kind, self.jobs[arm]
        return {"submitted": True, "arm": arm, "ticket": ticket, "dry_run": False}

    def collect(self, side=None):
        """Publish completed tickets without waiting for the tail of either arm."""
        for ticket, (arm, _, future) in list(self.tickets.items()):
            if (side is not None and arm != side) or not future.done():
                continue
            self.outcomes[ticket] = self.motion_status(ticket)
            del self.tickets[ticket]
            # Keep successful results for an explicit wait. A reported failure
            # must not prevent the next decision from replanning this arm.
            if self.jobs.get(arm) is future and self.outcomes[ticket]["status"] == "failed":
                del self.jobs[arm]

    def join(self, arm=None):
        result, errors = {}, []
        for side in list(self.jobs) if arm is None else [arm]:
            if side not in self.jobs:
                continue
            try:
                result.update(self.jobs[side].result())
            except Exception as exc:  # drain all requested tickets before reporting errors
                errors.append(self._reason(exc))
            del self.jobs[side]
        self.collect(arm)
        if arm is None and not self.halt:
            self.abort.clear()
        if errors:
            raise CallFailed("Blocked", "；".join(errors))
        return result

    @staticmethod
    def _joints(arm, row, aim):
        found = motion.inverse(arm, joints(row, arm), aim.xyz, aim.rot)
        if not found:
            raise ValueError(f"{arm} 终点{UNREACHED}")
        return found

    def _fixed(self, arm, cmd, row, aim):
        """Joints along the exact path of a relative move, a turn in place, a line or a swing."""
        seed = joints(row, arm)
        if cmd.path == "swing":
            return np.array([seed, self._joints(arm, row, aim)[0]])
        try:
            return motion.track(arm, seed, aim.waypoints(self.robot.pose(arm, row)))
        except ValueError as exc:
            raise ValueError(f"{arm} {exc}") from exc

    def _level(self, frame, arm, row, aim):
        """Whether the arm carries something that stands upright now and at the goal."""
        held = frame.world.held.get(arm)
        if held is None:
            return False
        up = np.asarray(held[1])[:3, 2]
        return bool(min((self.robot.pose(arm, row)[:3, :3] @ up)[2], (aim.rot @ up)[2]) >= UPRIGHT)

    def _search(self, kind, frame, solve, asked=(), *, stage="移动", details=None):
        """Time one search and log why it failed."""
        began, reason, found = monotonic(), "", None
        witness = cause = None
        try:
            found = solve()
        except ValueError as exc:
            witness = getattr(exc, "check", None) or getattr(exc.__cause__, "check", None)
            cause, message = planning_failure(str(exc), witness)
            reason = f"{stage}：{message}"
            named = {
                f"{name} {value:g}": None
                for arm in asked if asked[arm].key
                for name, value in (("yaw", asked[arm].angles[1]), ("pitch", asked[arm].angles[0])) if value is not None
            }
            if named:
                reason += f"。已固定 {'、'.join(named)}，去掉角度后会自动选方向"
            exc.args = (reason,)  # preserve the IK endpoint or collision witness and error type
            raise
        finally:
            relations = getattr(frame, "relations", None)
            entry = {
                "kind": kind, "stage": stage, "scene": frame.seq, "planning_s": round(monotonic() - began, 3),
                "epoch": getattr(frame, "epoch", ""), "relation_version": relations.version if relations else None,
                "reason": reason, "geometry_revisions": {
                    key: model.geometry.revision for key, model in getattr(frame.world, "models", {}).items()
                },
            }
            if details:
                entry.update(details)
            if found is not None:
                entry |= {
                    "duration_s": (len(next(iter(found.rows.values()))) - 1) / HZ,
                    "clearance_mm": round(found.clearance * 1000, 1), "nearest": found.nearest, "direct": found.direct,
                }
            if reason:
                entry["cause"] = cause
                entry.update(blocked_evidence(frame, witness))
            self.stats.append(entry)
            self.robot.emit("planning", turn=origin_turn(self.robot), rpc=self.robot.call_id, **entry)
        return found

    def _plan(self, commands, trial, opening=()):
        """Plan for full width on hands still opening, otherwise use measured joint feedback."""
        robot, scene = self.robot, self.scene
        frame = scene.current()
        row = self.env.state().copy()
        for arm in opening:
            row[7 * ARMS.index(arm) + 6] = 1.0

        def cancelled():
            return self.abort.is_set() or scene.closing() or robot.cancel.is_set()

        targets = {arm: cmd.key for arm, cmd in commands.items() if cmd.key is not None}
        leading = None
        if len(commands) == 1 and targets:
            key = next(iter(targets.values()))
            if frame.items.get(key, {}).get("visible") and follow.speed(frame.items[key]) > follow.MOVING:
                leading, frame = key, follow.ahead(frame, key)  # meet a moving target further on
        gentle = any(cmd.gentle for cmd in commands.values())
        begin = self._start(row)
        goals, exact, aims = {}, {}, {}

        def solve():
            fixed, free = {}, {}
            for arm, cmd in commands.items():
                if arm in targets:
                    free[arm] = self.planner.goal(
                        frame, cmd.key, arm, yaw=cmd.angles[1], pitch=cmd.angles[0], moving=leading is not None, row=row,
                    )
                    continue
                aims[arm] = self._aim(arm, cmd, row, frame.world)
                goals[arm] = aims[arm].pose  # where the hand should be measured in the end
                aim = self._aim(arm, cmd, begin, frame.world)
                if cmd.at is not None:  # compensate for sag at the measured start
                    aim = self._aim(arm, replace(cmd, at=cmd.at + aim.start - aims[arm].start), begin, frame.world)
                if cmd.initial:
                    exact[arm] = joints(robot.initial, arm)
                if cmd.flexible:
                    level = self._level(frame, arm, row, aim)
                    ends = (exact[arm],) if arm in exact else self._planned(
                        {arm: aim}, begin, partial(self._joints, arm, begin, aim)
                    )
                    free[arm] = motion.Goal(joints=tuple(ends), level=level)
                else:
                    fixed[arm] = self._planned({arm: aim}, begin, partial(self._fixed, arm, cmd, begin, aim))
            if fixed:
                return motion.trace(begin, frame.world, fixed, gentle=gentle,
                                    targets={arm: scene.contact.get(arm) for arm in fixed})
            return self.moveit.plan(begin, frame.world, free, cancelled=cancelled, gentle=gentle,
                                    label=str(frame.seq), others=self.coordinator.routes())

        arm, cmd = next(iter(commands.items()))
        kind = "moveit" if targets or cmd.flexible else "trace"
        stage = "归位" if cmd.initial else "接近" if targets or cmd.at is not None else "移动"
        if arm in scene.contact and arm not in scene.held and cmd.key != scene.contact[arm]:
            stage = "脱离并" + stage
        with planning_view(None if trial else robot, frame, arm):
            found = self._search(kind, frame, solve, asked=commands, stage=stage)
        paths, clearance, nearest = found.rows, found.clearance, found.nearest
        approaches = {}
        for arm, key in targets.items():
            end = robot.plan.fk(arm, paths[arm][-1])
            goals[arm] = np.r_[end[:3, 3], angles(end)]
            item = frame.items[key]
            approaches[key] = Approach(item["center"], found.grasps[arm][0]["width"], item.get("geometry"))
        n = max(map(len, paths.values()))
        if approaches:
            items = scene.current().items
            for token, approach in approaches.items():
                item = items.get(token, {})
                approach.check(item)
                if not leading and item.get("visible") and np.linalg.norm(np.subtract(item["center"], approach.center)) > SHIFT:
                    raise TargetMoved("规划期间目标移动")
        result = {
            arm: {
                "target_pose": pose.tolist(),
                "feasible": True,
                "reached": None,
                "dry_run": trial,
                "clearance": clearance,
                "contact": "",
                "closest": explain(nearest, frame.items, scene.held),
                "duration": n / HZ,
                "reason": "",
                **(aims[arm].load if arm in aims else {"top": None, "tilt": None}),
            }
            for arm, pose in goals.items()
        }
        return paths, targets, goals, exact, approaches, result

    def _follower(self, arm, key, rows, approach, *, catch):
        """Keep a single approach on its target. It starts from the latest prediction."""
        robot, scene = self.robot, self.scene
        follower = follow.Follower(robot, scene, arm, key, rows, approach.center, motion.blocked, hold_s=CLOSE_S if catch else 0.0)
        frame = scene.current(self.handled.get(arm, 0.0))  # its joints include the fingers, which may just have opened
        approach.check(frame.items.get(key, {}))
        follower.update(frame, start=0)
        if not follower.path.holds(frame.items.get(key, {}), frame.received):
            raise TargetMoved("目标偏离预测，重新规划")
        return follower

    def _opened(self, arm, width):
        """Whether the hand has really opened as far as the path to the body needs it."""
        frame = self.scene.current()
        ratio, stroke = self.env.state()[7 * ARMS.index(arm) + 6], frame.world.stroke
        gap = ratio * stroke if stroke else aperture.available(ratio)
        needed = width + aperture.GRASP_MARGIN
        if gap < needed:
            raise ValueError(f"{arm} 张开后净宽 {gap * 1000:.1f} mm，进爪需要 {needed * 1000:.1f} mm")

    def _execute(self, commands, trial, *, catch=False, opening=None):
        """`opening` holds what the opening of each hand that still opens will return. No arm moves before that."""
        # A target that moved while planning gets a new plan before admission.
        robot, scene = self.robot, self.scene
        grasping = opening is not None  # grasp supplies an empty dict even when the fingers are already open
        approaching = any(c.key is not None for c in commands.values())
        error, opening = "", opening or {}
        # The released object remains solid. MoveIt's Leaving policy checks the
        # complete departure and the rest of the motion in both modes.
        to_open = []
        for arm, cmd in commands.items():
            other = cmd.key is not None and cmd.key != scene.contact.get(arm)
            leaving = (cmd.flexible or other) and arm in scene.contact and arm not in scene.held
            if leaving and self.env.state()[7 * ARMS.index(arm) + 6] < OPEN_RATIO:
                to_open.append(arm)
        if to_open and not trial:
            self._grips({arm: (1.0, None) for arm in to_open})
        for attempt in range(TRACK_REPLANS + 1):
            try:
                stage = "抓取规划失败，本次接近轨迹未下发"
                still = [arm for arm, grip in opening.items() if not grip.done()]
                try:
                    plan = self._plan(commands, trial, to_open if trial else still)
                except motion.GraspCollision:
                    if not grasping or catch or trial:
                        raise
                    (arm, cmd), = commands.items()
                    if arm in opening:
                        opening.pop(arm).result()
                    ratio = self.env.state()[7 * ARMS.index(arm) + 6]
                    command = StationPlanner.narrow_opening(scene.current(), cmd.key, ratio)
                    if command is None:
                        raise
                    self.check()
                    stage = "调整进爪开度失败，本次接近轨迹未下发"
                    robot.log(f"{arm} 抓取候选受阻，进爪净宽调至 {aperture.width(command, command=True)*1000:.1f} mm 后按实测开度规划")
                    robot.run_path({}, {arm: command})
                    self.handled[arm] = monotonic()
                    stage = "调整开度后抓取规划失败，本次接近轨迹未下发"
                    plan = self._plan(commands, False)
                paths, targets, goals, exact, approaches, result = plan
                if trial:
                    return result
                stage = "张爪确认失败，本次接近轨迹未下发"
                for grip in opening.values():
                    grip.result()
                for arm in still:
                    self._opened(arm, approaches[targets[arm]].width)
                self.check()
                if approaching and len(commands) == 1:
                    (arm, key), = targets.items()
                    stage = "夹爪已张开，本次接近轨迹未下发，路径复核失败"
                    follower = self._follower(arm, key, paths[arm], approaches[key], catch=catch)
                    grips = {}
                    if catch:
                        grips = {arm: aperture.grip_command(approaches[key].width)}
                    stage = "接近并合爪执行失败" if catch else "接近执行失败"
                    with follower as live:
                        steps = robot.run_path({arm: live}, grips)
                    paths = {arm: np.asarray(live)}
                    end = follower.goal()
                    goals[arm] = np.r_[end[:3, 3], angles(end)]
                    if catch:
                        try:
                            self._confirm(grips, targets, targets, steps)
                        except CallFailed as exc:
                            error = exc.text
                else:
                    stage = "接近执行失败"
                    robot.run_path(paths)
                break
            except TargetMoved:
                if trial or attempt == TRACK_REPLANS:
                    raise
                self._finish_view(next(iter(commands)))
                for arm, cmd in commands.items():
                    if cmd.key is not None:
                        self._ask_spout(cmd.key, arm if grasping else None)
            except ValueError as exc:
                if not grasping:
                    raise
                raise ValueError(f"{stage}：{exc}") from exc
        row = self.env.state()
        bodies = scene.held_bodies(row)
        for arm, goal in goals.items():
            actual = robot.pose(arm, row)
            rot = BASIS.T @ rotation_of(*goal[3:])
            err, deg = pose_errors(actual, goal[:3], rot)
            if arm in exact and not np.all(np.abs(joints(row, arm) - exact[arm]) <= np.radians(ANGLE_TOLERANCE_DEG)):
                raise CallFailed("Blocked", f"{arm} 未回到初始关节位")
            cmd = commands[arm]
            extra_height = (
                err > POSITION_TOLERANCE_MM
                and arm in scene.held and cmd.at is not None and cmd.point == "center"
                and np.linalg.norm(actual[:2, 3] - goal[:2]) * 1000 <= POSITION_TOLERANCE_MM
                and abs(actual[2, 3] - goal[2]) * 1000 <= HELD_CENTER_Z_MM
            )
            if not error and (deg > ANGLE_TOLERANCE_DEG or (err > POSITION_TOLERANCE_MM and not extra_height)):
                raise CallFailed(
                    "Blocked",
                    f"{arm} 未确认到位 {err:.1f} mm / {deg:.1f}°，检查异常接触",
                )
            binding = scene.held.get(arm)
            body = bodies.get(binding[0], {}) if binding else {}
            geometry = getattr(binding, "geometry", None)
            result[arm].update(
                status="completed",
                reached=True,
                actual_pose=np.r_[actual[:3, 3], angles(actual)].tolist(),
                err_mm=None if extra_height else err,
                err_deg=None if extra_height else deg,
                top=None if geometry and "top" in geometry.missing else body.get("top"),
                tilt=body.get("tilt"),
            )
            if error:
                result[arm]["grip_error"] = error
        if not catch:
            scene.contact.update(targets)
        for arm in commands:
            if arm in targets:
                self.travelled[arm] = paths[arm]
            else:
                self.travelled.pop(arm, None)
                scene.contact.pop(arm, None)
        return result
