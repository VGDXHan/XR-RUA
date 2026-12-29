"""Connection-scoped observations, physical relations and versioned execution."""

from contextlib import suppress
from dataclasses import asdict, dataclass, replace
from functools import partial
from itertools import islice
from threading import Condition, Event, Thread
from time import monotonic

import numpy as np
from rua_harness.kernel.host import CallFailed

from ..config import ARMS
from ..l0 import aperture
from ..l0.device import checkpoint
from ..l0.geometry import Check, check_path
from ..l0.grasp import required_width
from ..l0.grasp_optimizer import clamped, grasp_routes, paired, payload
from ..words import english, sam_prompt, same_name
from .depth import predicted
from .motion_log import record_witnesses
from .object_geometry import ObjectGeometry, geometry_from_item
from .occupancy import DynamicOccupancy
from .target_worker import TargetWorker
from .tracking import SceneFrame, Tracker, observe

MAX_AGE = 0.8
SHIFT = 0.006
JOINT_TOLERANCE = 0.01


@dataclass(frozen=True, eq=False)
class Attachment:
    """One confirmed grasp. local maps the envelope centre into the flange frame."""

    key: str
    local: np.ndarray
    geometry: ObjectGeometry
    binding_id: int
    bound_stamp: float  # monotonic, like SceneFrame.received
    center_offset: tuple = (0., 0., 0.)
    pickup_origin: np.ndarray | None = None  # lift_from_object at pickup, only while the centre is unknown
    first_pickup: bool = False

    @property
    def size(self):
        return self.geometry.size

    @property
    def geometry_revision(self):
        return self.geometry.revision

    # Existing route and action code reads (key, flange_from_object, envelope_size).
    def __iter__(self):
        return iter((self.key, self.local, self.size))

    def __getitem__(self, index):
        return (self.key, self.local, self.size)[index]


@dataclass(frozen=True)
class Release:
    key: str
    arm: str
    binding_id: int
    version: int
    stamp: float
    pose: np.ndarray | None  # lift_from_object, unknown after manual release
    geometry: ObjectGeometry


@dataclass(frozen=True)
class Relations:
    """One publication's physical relations. Never mutate maps from a published frame."""

    version: int
    held: dict[str, Attachment]
    releases: dict[str, Release]
    homes: dict
    last_homes: dict
    home_bases: dict

    def refined(self, models, kin, row):
        """Apply measured geometry updates without starting a new grasp."""
        held = self.held.copy()
        homes, last_homes = self.homes.copy(), self.last_homes.copy()
        updated = False
        for arm, body in self.held.items():
            model = models[body.key]
            if model.geometry.revision <= body.geometry_revision:
                continue
            start = ARMS.index(arm) * 7
            flange = kin.fk_and_jacobian(arm, row[start:start + 6], tcp_offset=None)[0]
            local = body.local.copy()
            local[:3, 3] = flange[:3, :3].T @ (model.center - flange[:3, 3])
            origin = body.pickup_origin
            if origin is not None and model.geometry.center_known:
                # Only this uninterrupted grasp relates the new centre to the original pickup pose.
                center = tuple((origin[:3, 3] + origin[:3, :3] @ model.center_offset).tolist())
                last_homes[body.key] = center
                if body.first_pickup:
                    homes[body.key] = center
                origin = None
            held[arm] = replace(body, local=local, geometry=model.geometry, center_offset=model.center_offset,
                                pickup_origin=origin)
            updated = True
        if not updated:
            return self
        return replace(self, version=self.version + 1, held=held, homes=homes, last_homes=last_homes)


def _pending(item):
    return item.get("target_pending") or item.get("segment_pending") or item.get("depth_source") == "pending"


@dataclass
class Job:
    key: str
    arm: str
    options: dict
    version: int = 0
    frame: SceneFrame | None = None
    routes: tuple = ()
    reason: str = "计算中"
    consumed: bool = False

    def result(self):
        return {
            "version": self.version,
            "scene": self.frame.seq if self.frame else None,
            "arm": self.arm,
            "target": self.key,
            "feasible": bool(
                self.routes and self.routes[0].rows is not None and not self.reason and not self.consumed
            ),
            "reason": "已提交，需新建计划" if self.consumed else self.reason,
            "candidates": [
                dict(
                    **asdict(r.grasp),
                    pregrasp=r.grasp.pregrasp.tolist(),
                    required_width=required_width(r.grasp),
                    opening=r.opening,
                    open_at=None if r.open_at is None else ("start" if r.open_at == 0 else "pregrasp"),
                    reachable=r.reachable,
                    collision_free=r.rows is not None,
                    lift_clear=r.lift_clear,
                    reason=r.reason,
                    clearance=r.clearance,
                    **({"collision_point_m": r.collision.point, "collision_location": r.collision.location}
                       if r.collision and r.collision.point else {}),
                    via=r.via,
                    steps=len(r.rows) if r.rows is not None else 0,
                )
                for r in self.routes
            ],
        }


def changed(before, after, *, check_pose=True):
    if before is None or before.world.held.keys() != after.world.held.keys():
        return True
    if isinstance(before, SceneFrame) and isinstance(after, SceneFrame):
        if before.epoch != after.epoch or before.source_revisions != after.source_revisions:
            return True
        if before.relations and after.relations and before.relations.version != after.relations.version:
            return True
    if (
        check_pose and np.max(abs(before.row - after.row)) > JOINT_TOLERANCE
    ) or before.items.keys() != after.items.keys():
        return True
    for key, item in before.items.items():
        other = after.items[key]
        if item.get("attached") != other.get("attached") or item["visible"] != other["visible"]:
            return True
        if item["visible"] and any(
            np.linalg.norm(np.subtract(item[k], other[k])) > SHIFT for k in ("center", "size")
        ):
            return True
    return False


def _sync(paths):
    length = max(map(len, paths.values()), default=0)
    return {
        arm: np.pad(rows, ((0, length - len(rows)), (0, 0)), mode="edge") if len(rows) < length else rows
        for arm, rows in paths.items()
    }


def _stages(routes):
    """Travel closed only where needed, open at rest, then synchronize insertion."""
    pre = {arm: r.rows[:r.open_at + 1] for arm, r in routes.items() if r.open_at}
    goals = {arm: r.opening for arm, r in routes.items() if r.opening is not None}
    final = {arm: r.rows[r.open_at or 0:] for arm, r in routes.items()}
    return _sync(pre), goals, _sync(final)


def _check_stages(kin, frame, stages, targets, routes):
    pre, goals, final = stages
    row = frame.row.copy()
    if frame.world.stroke is None:
        for arm, route in routes.items():
            item = frame.items.get(targets[arm], {})
            if not item.get("visible"):
                return Check(0., "目标移动或丢失")
            required = required_width(route.grasp, item)
            ratio = row[ARMS.index(arm) * 7 + 6]
            gap = aperture.width(goals[arm], command=True) if arm in goals else aperture.available(ratio)
            if gap < required:
                return Check(0., f"{arm} 计划开度不足，需 {required*1000:.1f} mm")
    clearance = np.inf
    for paths, grips, contact in ((pre, {}, None), ({}, goals, None), (final, {}, targets)):
        if not paths and not grips:
            continue
        check = check_path(kin, frame.world, row, paths, grips, target=contact)
        if not check.ok:
            return check
        clearance = min(clearance, check.clearance)
        for arm, rows in paths.items():
            i = ARMS.index(arm) * 7
            row[i:i + 6] = rows[-1]
        for arm, goal in grips.items():
            row[ARMS.index(arm) * 7 + 6] = aperture.planned_ratio(goal) if frame.world.stroke is None else goal
    return Check(clearance)


class Scene:
    capture_period = None
    persistent = False
    tracker_type = Tracker

    def observe(self, *args, relations=None):
        kin, source, row, tracks, held, segment, completion, seq = args
        if self.inputs:
            return self.inputs.observe(self, source, row, tracks, held, seq, relations)
        timing = {"segment": 0.0, "completion": 0.0, "tracking": 0.0}
        started = monotonic()
        worker = self.target_worker
        if completion:
            source = predicted(source, completion)
            timing["completion"] = (monotonic()-started)*1000
        batch = None

        def latest():
            nonlocal batch
            items, self.display_tracks, batch = worker.latest(seq, source, tracks, held)
            return items, self.display_tracks

        if worker:
            worker.offer(seq, source, tracks, held)
        frame = observe(
            kin, source, row, tracks, held, segment,
            None, seq,
            occupancy=self.occupancy, target_provider=latest if worker else None,
            stroke=getattr(self.robot.device, 'stroke', None),
            releases=relations.releases if relations else None,
        )
        detail = {}
        if batch and batch.seq != self.last_target_seq:
            self.last_target_seq = batch.seq
            detail = batch.timing
            timing.update({key: detail.get(key, 0.) for key in timing})
        now = monotonic()
        timing.update(observe=(now - started) * 1000, age=(now - frame.received) * 1000)
        late = now - frame.received > MAX_AGE
        with suppress(Exception):
            self.robot.emit(
                "scene_observation", generation=self.generation, turn=self.robot.records.turn,
                scene=seq, stamp=float(frame.stamp), timing_ms=timing, late=late,
                target_scene=batch.seq if batch else None, target_error=batch.error if batch else None,
                segment_source=detail.get("segment_source"),
                segment_pending=[k for k, v in frame.items.items() if v.get("segment_pending")],
                target_pending=[k for k, v in frame.items.items() if v.get("target_pending")],
                depth_sources={k: v["depth_source"] for k, v in frame.items.items() if "depth_source" in v},
                depth_error=detail.get("depth_error"),
                occupancy=self.occupancy.counts if self.occupancy else {},
                edge_counts=(self.occupancy.counts.get("absorbed", {}) if self.occupancy else
                             {k: len(pts) for k, pts in frame.world.edge_returns.items()}),
                background_count=len(frame.world.fixtures),
            )
        return frame

    def __init__(self, robot, generation):
        self.robot = robot
        self.generation = generation
        self.cv = Condition()
        self.stop = Event()
        self.inputs = None
        if getattr(robot, "graph", None) and hasattr(robot.graph,"world_model"):
            from ..ros2.pipeline import SceneInputs
            self.inputs = SceneInputs(robot.graph, self.stop, robot.device.cameras.frame("head", False).rgb)
        self.target_worker = None
        self.display_tracks = {}
        self.last_target_seq = None
        self.occupancy = DynamicOccupancy()
        self.trackers = {}
        self.jobs = {}
        self.pair_choices = {}
        self.held = {}
        self.release_events = {}
        self.relation_version = 0
        self.binding_changed = 0.0
        self.homes, self.last_homes, self.home_bases = {}, {}, {}
        self.pickups = {}
        self.pickup_items = {}
        self.counter = 0
        self.revision = 0
        self.frame = None
        self.camera_frames = {}
        self.frame_masks = {}
        self.measured_masks = {}
        self.error = ""
        self.moving = False
        self.motions = 0
        self.last_block = None
        self.contact = {}
        self.reached = {}  # per arm what its hand closes on, by key, as last seen before the hand covered it
        self.first_capture = None
        self.preview = None
        if not getattr(robot.device, "simulated", False):
            self.first_capture = (robot.records.turn, robot.call_id, monotonic())
        self.threads = [
            Thread(target=fn, name="scene-" + fn.__name__, daemon=True) for fn in self.workers()
        ]
        for worker in self.threads:
            worker.start()

    def workers(self):
        return self.capture, self.plan

    def relation_snapshot(self):
        """Called under cv. The observation worker owns these copies for one frame."""
        return Relations(self.relation_version, self.held.copy(), self.release_events.copy(),
                         self.homes.copy(), self.last_homes.copy(), self.home_bases.copy())

    @property
    def released(self):
        """A normal release awaiting observation. Opening by hand supplies no placement."""
        return {key: (event.arm, event.pose[:3, 3], event.geometry.size, event.geometry.shape)
                for key, event in self.release_events.copy().items() if event.pose is not None}

    @staticmethod
    def pickup_metadata(item, prior):
        """Current dimensions for the tools, retaining the original pickup and spout measurements."""
        return ({k: prior[k] for k in ("center", "spout", "spout_feature") if k in prior}
                | {k: item[k] for k in ("size", "rim_radius", "wall_height") if k in item})

    def _accept_refinements(self, frame):
        """Commit only geometry from a frame whose track and binding versions still match."""
        relations = frame.relations
        if relations.version == self.relation_version:
            return
        for arm, body in relations.held.items():
            if body.geometry_revision != self.held[arm].geometry_revision and arm in self.pickup_items:
                pickup = self.pickup_metadata(frame.items[body.key], self.pickup_items[arm])
                self.pickup_items[arm] = dict(pickup, center=relations.last_homes[body.key])
        self.held = relations.held.copy()
        self.homes, self.last_homes = relations.homes.copy(), relations.last_homes.copy()
        self.relation_version = relations.version
        if physical := getattr(self.robot.device, "physical", None):
            physical.save()

    def reconcile_tracks(self, frame, masks):
        """Return True when the scene must be rebuilt with fewer trackers."""
        return False

    def on_frame(self, frame):
        self.publish()

    def closing(self):
        return self.stop.is_set() or self.robot.cancel.is_set()

    def close(self):
        self.stop.set()
        with self.cv:
            self.cv.notify_all()
        for worker in self.threads:
            worker.join()
        if self.target_worker:
            self.target_worker.close()
        if self.inputs:
            self.inputs.close()
        if self.robot.perception is not None:
            self.robot.perception.clear()
        self.robot.draw_scene(None)

    def capture_frames(self, device):
        if capture := getattr(device.cameras, "decision_frame", None):
            frames, row = capture(device.state)
            return frames, row, frames["head"]
        source = device.cameras.frame("head")
        return {}, device.state(), source

    def capture(self):
        if not self.inputs:
            self.target_worker = TargetWorker(self.stop, self.robot.vision.segment, None)
        # A connection-owned observer outlives cancellation of individual tasks.
        stopped = self.stop.is_set if self.persistent else self.closing
        seq = 0
        last_stamp = None
        while not stopped():
            started = monotonic()
            try:
                with self.cv:
                    tracks = self.trackers.copy()
                    relations = self.relation_snapshot()
                    held = relations.held
                    renderer = self.robot.perception
                frames, row, source = self.capture_frames(self.robot.device)
                if source.stamp == last_stamp:
                    self.stop.wait(0.035)
                    continue
                last_stamp = source.stamp
                if self.binding_changed and source.received is not None and source.received < self.binding_changed:
                    continue
                seq += 1
                frame = self.observe(
                    self.robot.plan.kin,
                    source,
                    row,
                    tracks,
                    held,
                    self.robot.vision.segment,
                    self.robot.vision.completion,
                    seq,
                    relations=relations,
                )
                frame = replace(frame, epoch=frame.epoch or str(self.generation), relations=frame.relations or relations)
                if renderer is not None:
                    preview = renderer.snapshot(
                        frame, source, self.display_tracks if self.target_worker or self.inputs else tracks,
                        "scene", self.robot.records.turn,
                    )
                with self.cv:
                    # Adding a plan does not invalidate an in-flight camera frame.
                    if (tracks != self.trackers or self.relation_version != relations.version
                            or held.keys() != self.held.keys()
                            or any(h is not self.held[arm] for arm, h in held.items()) or stopped()):
                        last_stamp = None
                        continue
                    published = self.display_tracks if self.target_worker or self.inputs else tracks
                    outlines = {k: t.mask for k, t in published.items() if getattr(t, "mask", None) is not None}
                    # Retained outlines from earlier exposures are for display only.
                    measured = {k: mask for k, mask in outlines.items()
                                if published[k].gray is not None and not published[k].pending
                                and frame.items[k].get("target_scene", seq) == seq}
                    if self.reconcile_tracks(frame, measured):
                        continue
                    self._accept_refinements(frame)
                    for key in tuple(self.release_events):
                        item = frame.items.get(key, {})
                        if item.get("visible") and item.get("source") not in ("released", "occluded"):
                            del self.release_events[key]
                            self.trackers[key].release_box = None
                    self.frame, self.camera_frames, self.error = frame, frames, ""
                    self.frame_masks, self.measured_masks = outlines, measured
                    if renderer is not None and renderer is self.robot.perception:
                        self.preview = preview
                    self.cv.notify_all()
                if self.first_capture is not None:
                    turn, rpc, requested = self.first_capture
                    self.first_capture = None
                    with suppress(Exception):
                        self.robot.emit(
                            "scene_capture", turn=turn, rpc=rpc, generation=self.generation,
                            stamp=float(frame.stamp), scene=frame.seq, targets=list(tracks),
                            elapsed_ms=(monotonic() - requested) * 1000,
                        )
                self.on_frame(frame)
            except Exception as exc:  # noqa: BLE001 - reject motion until the next healthy frame
                if renderer is not None:
                    renderer.clear()
                with self.cv:
                    self.error = str(exc) or type(exc).__name__
                    self.cv.notify_all()
                self.stop.wait(0.25)
            delay = 0.06 if self.capture_period is None else started + self.capture_period - monotonic()
            if delay > 0:
                self.stop.wait(delay)

    def publish(self):
        with self.cv:
            last = next(reversed(self.jobs.values()), None)
            valid = last and not last.consumed and self.frame and not changed(last.frame, self.frame)
            packet = (self.frame, last.routes if valid else (), last.arm if valid else None, self.error)
            if self.robot.perception is not None and self.preview is not None and not self.error:
                # A reused route must first pass the planner's check on this precise frame.
                checked = valid and last.frame is self.frame and last.routes and not last.reason
                route = last.routes[0].rows if checked else None
                preview = self.preview
                block = self.last_block
                if block is not None:
                    seq, collision = block
                    preview = replace(preview, collision=collision, collision_seq=seq)
                elif valid and last.routes and last.routes[0].collision:
                    preview = replace(preview, collision=last.routes[0].collision, collision_seq=last.frame.seq)
                self.robot.perception.offer(preview, last.arm if route is not None else None, route)
        self.robot.draw_scene(packet)

    def current(self, after=0., *, max_age=MAX_AGE):
        deadline=monotonic()+max_age
        with self.cv:
            while not self.closing():
                if self.frame and self.frame.received>=after and monotonic()-self.frame.received<=max_age:
                    return self.fresh()
                remaining=deadline-monotonic()
                if remaining<=0:
                    raise CallFailed("Blocked","复核未取得有效的新观测")
                self.cv.wait(min(.05,remaining))
        checkpoint(self.robot.cancel)
        raise CallFailed("Blocked","场景已关闭")

    def await_observation(self):
        after = monotonic()
        with self.cv:
            self.cv.wait_for(lambda: self.closing() or self.error or
                             (self.frame and self.frame.received >= after), timeout=MAX_AGE)
            checkpoint(self.robot.cancel)
            if self.closing() or self.fresh().received < after:
                raise CallFailed("Blocked", "重规划未取得新场景")

    def fresh(self):
        if self.error:
            raise ValueError(self.error)
        if not self.frame:
            raise ValueError("场景未就绪，等待首帧")
        age = monotonic() - self.frame.received
        if not 0 <= age <= MAX_AGE:
            raise ValueError(f"场景 v{self.frame.seq} 已过期，帧龄 {age:.3f}s，有效期 {MAX_AGE:.3f}s")
        if (set(self.frame.items) != set(self.trackers) or self.held.keys() != self.frame.world.held.keys()
                or isinstance(self.frame, SceneFrame) and self.frame.relations is not None
                and self.frame.relations.version != self.relation_version):
            raise ValueError("场景正在刷新")
        return self.frame

    def summary(self):
        with self.cv:
            try:
                f = self.fresh()
            except ValueError as exc:
                return f"[Scene State] {exc}"
            texts = [
                f"[Scene State] v{f.seq} · {monotonic() - f.received:.2f}s 前 · 桌面{'已识别' if f.world.table else '未知'}"
            ]
            for k, obj in f.items.items():
                state = obj.get("attached") or ("跟踪" if obj["visible"] else obj.get("reason", "丢失"))
                texts.append(f"{k} {obj['label']} {state} {np.round(obj.get('center', ()), 3)} m")
            for k, job in self.jobs.items():
                if not job.consumed and changed(job.frame, f):
                    texts.append(f"{k} 更新中")
                    continue
                res = job.result()
                texts.append(
                    f"{k} v{job.version} {job.arm} → {job.key} {res['reason'] or '已有路径，提交前复查'}"
                )
            return "\n".join(texts)

    def plan(self):
        seen = None
        while not self.closing():
            with self.cv:
                self.cv.wait_for(
                    lambda seen=seen: (
                        self.closing()
                        or (self.frame is not None and (self.frame.seq, self.revision) != seen)
                    ),
                    timeout=0.25,
                )
                if self.closing():
                    return
                if not self.frame or (self.frame.seq, self.revision) == seen:
                    continue
                frame = self.frame
                seen = (frame.seq, self.revision)
                if any(_pending(item) for item in frame.items.values()):
                    continue
                jobs = list(self.jobs.items())
            for name, job in jobs:
                if self.closing() or job.consumed:
                    continue
                try:
                    item = frame.items.get(job.key, {})
                    if not item.get("visible"):
                        raise ValueError(item.get("reason", "目标丢失或已附着"))
                    if any(not (v["visible"] or v.get("attached")) for v in frame.items.values()):
                        raise ValueError("场景中存在丢失的目标")
                    if job.arm in frame.world.held:
                        raise ValueError("该臂已持物")
                    if not changed(job.frame, frame) and job.routes:
                        best = job.routes[0]
                        selected = {job.arm: best}
                        if (
                            best.rows is not None
                            and _check_stages(
                                self.robot.plan.kin, frame, _stages(selected), {job.arm: job.key}, selected
                            ).ok
                        ):
                            if self.robot.perception is not None:
                                with self.cv:
                                    if (
                                        self.frame is frame and self.preview is not None and not self.error
                                        and not job.consumed and next(reversed(self.jobs.values()), None) is job
                                    ):
                                        self.robot.perception.offer(self.preview, job.arm, best.rows)
                            continue
                        if best.rows is None and frame.received - job.frame.received < 1.0:
                            continue
                    routes = grasp_routes(
                        self.robot.plan, frame, job.arm, job.key,
                        lambda name=name, job=job: self.closing() or name not in self.jobs or job.consumed,
                        **job.options,
                    )
                    reason = routes[0].reason if routes else "无可用抓取候选"
                except InterruptedError:
                    if self.closing():
                        return
                    continue
                except Exception as exc:  # noqa: BLE001 - retire this job without losing the other arm
                    routes, reason = [], str(exc)
                with self.cv:
                    if job.consumed or name not in self.jobs:
                        continue
                    job.frame, job.routes, job.reason = frame, tuple(routes), reason
                    job.version += 1
                    self.cv.notify_all()
                self.publish()
                with suppress(Exception):
                    record_witnesses(self, frame, name, job.version, routes)

    def rpc(self, generation, op, key=None, **options):
        if generation != self.generation or self.closing():
            raise ValueError("场景已失效")
        if op == "execute":
            return self.execute(key, **options)
        if op == "pair":
            return self.execute_pair(**options)
        if op == "track":
            label = options.get("label")
            if not isinstance(label, str) or not label.strip():
                raise ValueError("提供物体名称")
            query = sam_prompt(label, options["query"] if "query" in options else english(label))
        with self.cv:
            if op == "track":
                new = self.tracker_type(label, at=options.get("at"), query=query)
                for token, tracker in self.trackers.items():
                    if tracker.label == label:
                        if new.at is not None and new.at != tracker.at:
                            raise ValueError("同名对象已在跟踪，更换选点前先调用原对象的 stop()")
                        return token
                self.counter += 1
                token = f"O{self.counter}"
                if seen := options.get("seen"):
                    new.start(*seen)
                if not getattr(self.robot.device, "simulated", False):
                    # The capture worker may first observe this object in a later turn.
                    seed = self.robot.vision.initial_tracks.pop(same_name(label), None)
                    if seed is not None and new.at is None and not seen:
                        new.mask, new.gray, new.score, new.anchor = seed
                        new.seeded = True
                    new.preview_enabled = self.robot.perception is not None
                    new.on_selection = partial(
                        self.robot.emit, "track_selection", turn=self.robot.records.turn,
                        rpc=options.get("origin", self.robot.call_id), generation=self.generation, target=token, origin="scene",
                    )
                self.trackers[token] = new
            elif op == "plan" and key in self.trackers:
                arm = options.pop("arm")
                if arm not in ARMS:
                    raise ValueError("选择 left 或 right")
                for name, job in self.jobs.items():
                    if (not job.consumed and job.key == key and job.arm == arm
                            and job.options.keys() == options.keys()
                            and all(np.array_equal(value, options[k]) for k, value in job.options.items())):
                        return name
                self.counter += 1
                token = f"P{self.counter}"
                self.last_block = None
                self.jobs[token] = Job(key, arm, options)
            elif op == "stop":
                self._stop_tracking(key)
                token = True
            elif op == "snapshot":
                return self.snapshot(key, **options)
            elif op in ("attach", "detach") and key in self.trackers:
                self.attachment(op, key, **options)
                token = True
            else:
                raise ValueError("未知场景操作或对象已停止")
            self.revision += 1
            self.cv.notify_all()
            return token

    def _stop_tracking(self, key):
        if any(h[0] == key for h in self.held.values()):
            raise ValueError("先放稳物体并解除附着")
        self.trackers.pop(key, None)
        self.release_events.pop(key, None)
        self.jobs = {p: j for p, j in self.jobs.items() if p != key and j.key != key}
        self.pair_choices = {k: v for k, v in self.pair_choices.items() if all(p in self.jobs for p in k)}

    def snapshot(self, key, *, cloud=False, wait=0.0):
        if not np.isfinite(float(wait)):
            raise ValueError("等待秒数无效")
        deadline = monotonic() + min(max(float(wait), 0), 20.0)
        while True:
            checkpoint(self.robot.cancel)
            try:
                frame = self.fresh()
                if key is None:
                    result = {
                        "scene": frame.seq,
                        "stamp": frame.stamp,
                        "table": frame.world.table is not None,
                        "objects": list(frame.items),
                        "plans": list(self.jobs),
                    }
                    if cloud:
                        result["cloud"] = frame.xyz.copy()
                    return result
                if key in self.jobs:
                    job = self.jobs[key]
                    if not job.frame or changed(job.frame, frame) and not job.consumed:
                        raise ValueError("计算中")
                    return job.result()
                if key in frame.items:
                    result = dict(frame.items[key], scene=frame.seq, stamp=frame.stamp)
                    if _pending(result) and monotonic() < deadline:
                        self.cv.wait(.05)
                        continue
                    if result.get("attached") in self.pickups:
                        result["pickup"] = self.pickups[result["attached"]]
                    result.pop("geometry", None)
                    result.pop("model", None)
                    model = getattr(frame, "models", {}).get(key)
                    if model:
                        result.update(model.public())
                        result.pop("payload_size", None)
                        if cloud:
                            result["cloud"] = model.measured_surface @ model.rotation.T + model.pose.transform[:3, 3]
                    if not cloud:
                        result.pop("cloud", None)
                    return result
                raise ValueError("对象已停止")
            except ValueError:
                if monotonic() >= deadline:
                    raise
                self.cv.wait(0.05)

    def taken(self, key, arm):
        """The body a hand has closed on. The hand often hides it, then it is where it was last seen."""
        item = self.frame.items[key]
        if item.get("visible"):
            return item
        return self.reached.get(arm, {}).get(key, item)

    def release(self, arm, pose):
        """Under cv. Only a measured placement provides an initial pose for visual tracking."""
        body = self.held.pop(arm)
        key = body.key
        self.relation_version += 1
        self.binding_changed = monotonic()
        self.release_events[key] = Release(
            key, arm, body.binding_id, self.relation_version, self.binding_changed, pose, body.geometry,
        )
        if isinstance(self.trackers.get(key), Tracker):
            self.trackers[key] = self.trackers[key].after_release(self.release_events[key])
        self.pickups.pop(arm, None)
        self.contact.pop(arm, None)

    def attachment(self, op, key, arm):
        if arm not in ARMS:
            raise ValueError("选择 left 或 right")
        status = self.robot.state()[arm]
        if op == "detach":
            if (
                self.held.get(arm, (None,))[0] != key
                or status.holding is not False
                or status.gripper <= 0.05
            ):
                raise ValueError("请确认已放稳并松爪")
            # The fingers still surround the body and hide it. It stays where the hand set it down.
            flange = self.robot.plan.kin.fk_and_jacobian(arm, status.joints, tcp_offset=None)[0]
            self.release(arm, flange @ self.held[arm].local)
            return
        if arm in self.held or any(v[0] == key for v in self.held.values()) or status.holding is not True:
            raise ValueError("没有确认夹爪接触，或该臂已持物")
        self.fresh()
        item = self.taken(key, arm)
        if not item.get("visible") or np.linalg.norm(np.subtract(item["center"], status.at)) > max(item["size"]):
            raise ValueError("请重新确认持物位置")
        geometry = item.get("geometry") or geometry_from_item(item)
        _, local, _ = clamped(payload(self.robot.plan.kin, arm, status.joints, key, item), arm, item)
        self.relation_version += 1
        self.binding_changed = monotonic()
        self.held[arm] = Attachment(key, local, geometry, self.relation_version, self.binding_changed,
                                    item.get("center_offset", (0., 0., 0.)))
        self.release_events.pop(key, None)
        self.pickups[arm] = (*status.at, *status.angles)

    def _resolve(self, key, version, frame):
        job = self.jobs.get(key)
        if (
            not job
            or type(version) is not int
            or job.version != version
            or not job.result()["feasible"]
            or changed(job.frame, frame)
        ):
            raise ValueError("计划已失效，请重新查询")
        if np.max(abs(job.frame.row - self.robot.device.state())) > JOINT_TOLERANCE:
            raise ValueError("实测起点已变化，等待重新规划")
        return job

    def execute(self, key, version):
        with self.cv:
            frame = self.fresh()
            job = replace(self._resolve(key, version, frame))
        stages = self._prepare([job], frame, dry_run=False)
        with self.cv:
            self._resolve(key, version, self.fresh()).consumed = True
        return self._approach([job], stages)[job.arm]

    def execute_pair(self, left, right, *, dry_run=True):
        with self.cv:
            frame = self.fresh()
            jobs = [self._resolve(*ref, frame) for ref in (left, right)]
            if tuple(j.arm for j in jobs) != ARMS or jobs[0].key == jobs[1].key:
                raise ValueError("左右臂需分别指定不同目标")
            keys = (left[0], right[0])
            versions = (left[1], right[1])
            # Pin the exact pair shown by the trial. Never switch wrists after submission.
            if dry_run is False:
                saved, indices = self.pair_choices.get(keys, (versions, (0, 0)))
                if saved != versions or indices is None:
                    raise ValueError("双臂组合已失效，请重新试算")
                selected = [replace(j, routes=(j.routes[i],)) for j, i in zip(jobs, indices)]
            else:
                jobs = [replace(j) for j in jobs]
        if dry_run is False:
            stages = self._prepare(selected, frame, dry_run=False)
            with self.cv:
                current = self.fresh()
                originals = [self._resolve(*ref, current) for ref in (left, right)]
                for job in originals:
                    job.consumed = True
            return self._approach(selected, stages)

        # Keep capture and cancellation responsive during the dry run.
        choices = [[i for i, r in enumerate(j.routes) if r.rows is not None] for j in jobs]
        for indices in islice(paired(*choices, score=int), 12):
            checkpoint(self.robot.cancel)
            selected = [replace(j, routes=(j.routes[i],)) for j, i in zip(jobs, indices)]
            trial = self._prepare(selected, frame, dry_run=True)
            if trial["feasible"]:
                break
        with self.cv:
            current = self.fresh()
            for ref in (left, right):
                self._resolve(*ref, current)
            indices = indices if trial["feasible"] else None
            self.pair_choices[keys] = versions, indices
            return dict(trial, indices=indices)

    def _prepare(self, jobs, frame, *, dry_run):
        routes = {j.arm: j.routes[0] for j in jobs}
        stages = _stages(routes)
        targets = {j.arm: j.key for j in jobs}
        check = _check_stages(self.robot.plan.kin, frame, stages, targets, routes)
        pre, goals, final = stages
        if check.ok and goals:
            state = self.robot.state()
            for arm, goal in goals.items():
                if state[arm].holding is not False or arm in self.contact:
                    check = Check(0., f"{arm} 未确认空爪，不能自动张爪")
                    break
                if state[arm].gripper >= goal:
                    check = Check(0., f"{arm} 开度已变化，需重新规划")
                    break
        if dry_run:
            return {
                "feasible": check.ok, "reason": check.reason, "clearance": check.clearance,
                "steps": max(map(len, pre.values()), default=0) + len(next(iter(final.values()))),
                "openings": goals,
            }
        if not check.ok:
            if check.point:
                self.last_block = (frame.seq, check)
            raise ValueError(check.reason)
        for job in jobs:
            job.consumed = True
        return stages

    def _approach(self, jobs, stages):
        from ..l0.planner import rotation_error

        targets = {job.arm: job.key for job in jobs}
        pre, goals, paths = stages
        started = False
        try:
            if pre:
                self.robot.run_path(pre)
                started = True
                self.await_observation()
            if goals:
                self.robot.run_path({}, goals)
                started = True
                self.await_observation()
            self.robot.run_path(paths)
        except (ValueError, CallFailed) as exc:
            # A failed second phase must never be reported as "nothing sent".
            if started and getattr(exc, "kind", None) != "Blocked":
                raise CallFailed("Blocked", f"接近已中断，复核实测后重新规划。{exc}") from exc
            raise
        row = self.robot.device.state()
        result = {}
        for job in jobs:
            grasp = job.routes[0].grasp
            if job.frame.world.stroke is None:
                ratio = row[ARMS.index(job.arm) * 7 + 6]
                if aperture.available(ratio) < required_width(grasp):
                    raise CallFailed("Blocked", f"{job.arm} 接近结束时开度不足")
            actual = self.robot.pose(job.arm, row)
            gap = float(np.linalg.norm(actual[:3, 3] - grasp.position))
            angle = float(np.linalg.norm(rotation_error(actual[:3, :3], grasp.rotation)))
            if gap > 0.008 or angle > 0.06:
                raise CallFailed(
                    "Blocked", f"未确认到位，偏差 {gap * 1000:.1f} mm / {np.degrees(angle):.1f}°"
                )
            result[job.arm] = {
                "at": actual[:3, 3].tolist(),
                "err_mm": gap * 1000,
                "err_deg": float(np.degrees(angle)),
                "opening": float(row[ARMS.index(job.arm) * 7 + 6]),
                "closed": False,
            }
        self.contact.update(targets)
        return result

    def begin_motion(self, paths):
        """Note that the arms are about to move. A hand that travels leaves the body it stood at."""
        for arm in paths:
            self.contact.pop(arm, None)
        with self.cv:
            self.motions += 1
            self.moving = True
            self.cv.notify_all()

    def end_motion(self):
        with self.cv:
            self.motions -= 1
            self.moving = self.motions > 0
