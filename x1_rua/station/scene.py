"""Observed state of the shared station: targets, obstacles, held bodies and their age."""

from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
from time import monotonic

import cv2
import numpy as np

from ..action import current, finding
from ..config import ARMS
from ..identify import SAME_OUTLINE
from ..l0.device import checkpoint
from ..l1.object_fusion import SURFACE, ObjectFusion
from ..l1.object_model import LocalFeature
from ..l1.scene import MAX_AGE, Scene
from ..l1.tracking import Tracker, mask_iou
from ..words import sam_prompt, same_name

FIND_S = 8.0  # a first segmentation of a new name
FIRST_S = 24.0  # the first exposures wait for the models
SAME_BODY_M = 0.02


def same_body(a, b):
    """Nearby centres and over half the union of the two fitted bounds in common."""
    delta = np.abs(np.subtract(a["center"], b["center"]))
    if np.linalg.norm(delta) >= SAME_BODY_M:
        return False
    x, y = np.asarray(a["size"]), np.asarray(b["size"])
    shared = np.clip((x + y) / 2 - delta, 0, np.minimum(x, y)).prod()
    return shared > .5 * (x.prod() + y.prod() - shared)


def body_state(local, size, flange):
    """Centre, top and tilt of a held body from the measured hand."""
    body = flange @ local
    axis = body[:3, 2]
    return {
        "center": tuple(body[:3, 3].tolist()),
        "top": tuple((body[:3, 3] + axis * size[2] / 2).tolist()),
        "tilt": round(float(np.degrees(np.arccos(np.clip(axis[2], -1, 1)))), 1),
    }


@dataclass
class Search:
    label: str | None
    query: str | None
    at: tuple | None
    box: tuple | None
    lost: str | None = None
    masks: list | None = None
    origin: str | None = None
    refresh: bool = False
    segmentation: tuple[float, Tracker, Future] | None = None


class FindQueue:
    """One camera frame per group. The SAM3 process accepts one request at a time."""

    def __init__(self, scene):
        self.scene = scene
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="station-find")
        self.pending = {}
        self.results = {}
        self.serial = 0
        self.refreshing = None

    def refresh_frame(self, search):
        # The single find worker waits for publication. Meanwhile capture can
        # segment this exposure in parallel with projection and world building.
        with self.scene.cv:
            after = monotonic()
            self.refreshing = after, search
            try:
                return self.scene.current(after)
            finally:
                self.refreshing = None

    def on_exposure(self, head):
        with self.scene.cv:
            if self.refreshing is None:
                return
            after, search = self.refreshing
            if head.received < after or search.segmentation is not None:
                return
            # A tracked ID already specifies the query. Pixel/name lookups
            # that still need disambiguation use the published scene.
            tracker = self.scene.trackers.get(self.scene.canonical(search.label))
            if tracker is not None:
                job = self.scene.inputs.sam.pool.submit(
                    self.scene.robot.vision.segment, head.rgb, search.query or tracker.query, None, None, None
                )
                search.segmentation = head.stamp, tracker, job

    def submit(self, search, wait):
        if not search.refresh and search.label and search.at is None and search.box is None:
            for ticket, (other, _) in self.pending.items():
                if (not other.refresh and other.label and other.at is None and other.box is None
                        and same_name(search.label) == same_name(other.label)):
                    return self.result(ticket) if wait else {"find_ticket": ticket}
        if not self.pending:
            self.frame = None
        if search.refresh:
            frame = self.worker.submit(self.refresh_frame, search)
        else:
            if self.frame is None:
                self.frame = self.worker.submit(self.scene.current)
            frame = self.frame
        self.serial += 1
        ticket = self.serial
        self.pending[ticket] = (search, self.worker.submit(self.prepare, frame, search))
        if not wait:
            return {"find_ticket": ticket}
        self.join()
        return self.results.pop(ticket)

    def prepare(self, frame, search):
        try:
            if search.refresh:
                return self.scene.refresh_object(frame.result(), search)
            return self.scene.prepare_find(frame.result(), search)
        except (ValueError, RuntimeError) as exc:
            failed = self.scene._missing(search.label, str(exc))
            return dict(failed, refreshed=False, refresh_reason=str(exc)) if search.refresh else failed

    def result(self, ticket):
        if ticket in self.pending:
            self.join()
        if ticket not in self.results:
            raise ValueError("未知查找编号")
        return self.results[ticket]

    def join(self, *, cancel=False):
        """Collect all outlines before a single identification request. Only the consumer installs tracks."""
        if not self.pending:
            return
        pending, frame = self.pending, self.frame
        self.pending, self.frame = {}, None
        if cancel:
            if frame is not None:
                frame.cancel()
            for ticket, (search, job) in pending.items():
                job.cancel()
                self.results[ticket] = self.scene._missing(search.label, "查找已取消")
            return

        new = {}
        for ticket, (search, job) in pending.items():
            ready = job.result()
            if ready is None:
                new[ticket] = search
            else:
                self.results[ticket] = ready
        if new:
            self.results.update(self.scene.finish_finds(frame.result(), new))
        for ticket, (search, _) in pending.items():
            if search.origin and search.origin != (current.get() or {}).get("id"):
                self.scene.robot.emit("find_ticket", turn=self.scene.robot.records.turn,
                                      rpc=search.origin, finding=finding(self.results[ticket]))


class StationScene(Scene):
    """Publishes observations. Choosing a grasp belongs to StationPlanner."""

    capture_period = 0.001

    def __init__(self, robot, generation, *, persistent=False, idle=False):
        self.persistent = persistent
        self.aliases = {}  # alternative names -> original track
        self.redirects = {}  # IDs already handed out before two tracks converged
        self.sources = Counter()
        self.last_sources = {}
        self.grasp_spouts = {}  # arm -> (target, degrees, feature) for the approach in progress
        self.tilts = {}  # largest tilt of each object during its latest hold
        self.turned = {}  # radians each object has turned about the vertical since it was first seen standing
        self.finds = None if idle else FindQueue(self)
        self.ticks = 0
        self.published = []
        self.capture_times = []
        super().__init__(robot, generation)

    def workers(self):
        # The station plans on demand in Motion.
        return (self.capture,)

    def update_body(self, row, stamp):
        # Called once per physics tick. Never acquire the scene lock while holding
        # the physics lock. Attachment changes are published as a new snapshot.
        self.held_bodies(row)
        self.ticks += 1

    def held_bodies(self, row):
        """State of every held object at these joints. Also keeps the largest tilt of each hold."""
        bodies = {}
        for arm, (key, local, size) in self.held.copy().items():
            i = 7 * ARMS.index(arm)
            flange = self.robot.plan.kin.fk_and_jacobian(arm, row[i : i + 6], tcp_offset=None)[0]
            bodies[key] = body_state(local, size, flange)
            self.tilts[key] = max(self.tilts.get(key, 0.0), bodies[key]["tilt"])
        return bodies

    def canonical(self, key):
        while key in self.redirects:
            key = self.redirects[key]
        return key

    def reconcile_tracks(self, frame, masks):
        """Only merge independently observed bodies, in original registration order."""
        kept = []
        merged = False
        for key in tuple(self.trackers):
            item = frame.items[key]
            if key not in masks or not self._independent(item):
                continue
            for other in kept:
                if not same_body(item, frame.items[other]) or mask_iou(masks[key], masks[other]) <= SAME_OUTLINE:
                    continue
                self._stop_tracking(key)
                self.aliases[same_name(item["label"])] = other
                self.redirects[key] = other
                merged = True
                break
            else:
                kept.append(key)
        if merged:
            self.revision += 1
        return merged

    def on_frame(self, frame):
        now = monotonic()
        self.held_bodies(frame.row)
        if self.finds is not None:
            self.published.append(now)
            self.capture_times.append(now - frame.received)
        env = self.robot.device
        if preview := getattr(getattr(env.cameras, "sensor", env.cameras), "station_preview", None):
            preview(frame, self.camera_frames)
        for key, item in frame.items.items():
            source = (
                "attached"
                if item.get("attached")
                else item.get("source", "head" if item.get("visible") else "lost")
            )
            self.sources[source] += 1
            if source != self.last_sources.get(key):
                self.last_sources[key] = source
                self.robot.log(f"跟踪 · {item['label']} · {source}")
                self.robot.emit(
                    "tracking",
                    frame=frame.seq,
                    target=key,
                    source=source,
                    sources=item.get("sources", ()),
                    fit_mm=item.get("fit_mm", {}),
                )
        self.publish()

    def timing(self):
        def stats(samples):
            if not len(samples):
                return {"count": 0}
            values = np.percentile(samples, [50, 95, 100]) * 1000
            return {
                "count": len(samples),
                "median_ms": round(float(values[0]), 2),
                "p95_ms": round(float(values[1]), 2),
                "max_ms": round(float(values[2]), 2),
            }

        return {
            "body_ticks": self.ticks,
            "tracking_sources": dict(self.sources),
            "publish_interval": stats(np.diff(self.published)),
            "capture_to_publish": stats(self.capture_times),
        }

    def capture_frames(self, device):
        if self.inputs:
            after = self.frame.stamp if self.frame else None
            frames, row = device.cameras.decision_frame(device.state, after=after)
            if self.finds is not None:
                self.finds.on_exposure(frames["head"])
        else:
            frames, row = device.cameras.decision_frame(device.state)
        return frames, row, frames["head"]

    def close(self):
        self.stop.set()
        if self.finds is not None:
            self.finds.worker.shutdown(wait=True, cancel_futures=True)
        super().close()

    def current(self, after=0.0, *, max_age=MAX_AGE):
        """Wait for an observation captured after the last motion or attachment change."""
        deadline = monotonic() + (4 if self.frame else FIRST_S)
        with self.cv:
            while not self.closing():
                try:
                    frame = self.fresh()
                    if frame.received >= after and monotonic() - frame.received <= max_age:
                        return frame
                except ValueError:
                    if monotonic() >= deadline:
                        raise
                if monotonic() >= deadline:
                    raise ValueError(self.error or "未取得符合提交时间要求的新场景")
                self.cv.wait(0.05)
        raise ValueError("场景已关闭")

    def tracked_object(self, key):
        frame = self.current()
        key = self.canonical(key)
        if key not in frame.items:
            raise ValueError("未知物体")
        relations = getattr(frame, "relations", None)
        held = self.held_bodies(frame.row) if relations is None else {}
        obj = frame.items[key]
        model = obj.get("model")
        body = held.get(key)
        if model is not None:
            body = model.public()
            body["tilt"] = (round(float(np.degrees(np.arccos(np.clip(model.rotation[2, 2], -1, 1)))), 1)
                            if obj.get("attached") or model.geometry.shape == "cylinder" else None)
        if body is None and obj.get("center") is not None and obj.get("size") is not None:
            x, y, z = obj["center"]
            body = {
                "center": obj["center"],
                "top": (x, y, z + obj["size"][2] / 2),
                # Upright is part of the wall fit. Other shapes give no orientation.
                "tilt": 0.0 if obj.get("shape") == "cylinder" else None,
            }
        body = body or {"center": None, "top": None, "tilt": None}
        return {
            "pose": None,
            "id": key,
            "label": obj["label"],
            "stamp": model.pose.stamp if model else obj.get("stamp", frame.stamp),
            "source": "attached"
            if obj.get("attached")
            else obj.get("source", "head" if obj.get("visible") else "lost"),
            "sources": obj.get("sources", ()),
            "remembered": obj.get("remembered", False),
            "age_s": round(monotonic() - obj["observed_at"], 3) if "observed_at" in obj else None,
            "fit_mm": obj.get("fit_mm", {}),
            "found": bool(obj["visible"] or obj.get("attached")),
            "visible": obj["visible"],
            "attached": obj.get("attached"),
            "first_pickup_center": (relations.homes if relations else self.homes).get(key),
            "last_pickup_center": (relations.last_homes if relations else self.last_homes).get(key),
            "max_tilt": self.tilts.get(key),
            "reason": obj.get("reason"),
            "size": obj.get("size"),
            "shape": obj.get("shape"),
            "velocity": obj.get("velocity"),
            "confidence": obj.get("score"),
            "bottom": obj.get("bottom"),
            "geometry_missing": (), "geometry_version": None,
            "observation_source": obj.get("source", "head"),
            **body,
        }

    def find(self, target=None, *, prompt=None, at=None, box=None, refresh=False, wait=True):
        """Return one object by name or place in the head image. A new name starts being tracked."""
        if target is not None:
            if not isinstance(target, str) or not target.strip():
                raise ValueError("请传入物体名称")
            target = target.strip()
        if at is not None and box is not None:
            raise ValueError("at 和 box 只能选一项")
        if target is None and at is None and box is None:
            raise ValueError("请传入物体名称、at 或 box")
        if type(wait) is not bool or type(refresh) is not bool:
            raise ValueError("wait 和 refresh 传布尔值")
        if prompt is not None:
            if target is None:
                raise ValueError("使用 prompt 时请同时传入物体名称")
            prompt = sam_prompt(target, prompt)
        origin = (current.get() or {}).get("id")
        return self.finds.submit(Search(target, prompt, at, box, origin=origin, refresh=refresh), wait)

    def refresh_object(self, frame, search):
        """Re-measure exactly one known identity on one post-request exposure."""
        name = same_name(search.label) if search.label else None
        key = self.canonical(search.label)
        if key not in frame.items:
            alias = self.canonical(self.aliases.get(name))
            keys = [k for k, v in frame.items.items() if not name or k == alias or same_name(v["label"]) == name]
            if search.at is not None or search.box is not None:
                keys = [k for k in keys if self._covers(k, search.at, search.box)]
            if len(keys) != 1:
                raise ValueError("重测须指定唯一的已有物体")
            key, = keys
        item = frame.items[key]
        original = self.trackers[key]
        query = search.query or original.query
        if search.segmentation is None:
            candidates = self.robot.vision.segment(frame.raw.rgb, query, None, None, None)
        else:
            stamp, tracker, job = search.segmentation
            if stamp != frame.stamp or tracker is not original:
                raise ValueError("重测曝光或目标已变化，未采用分割结果")
            candidates = job.result()
        checkpoint(self.robot.cancel)
        if monotonic() - frame.received > MAX_AGE:
            return dict(self.tracked_object(key), refreshed=False, refresh_reason="重测帧深度已过期，保留已有几何")
        measured = self.match_observation(frame, key, candidates)
        if measured is None:
            reason = "新帧未唯一确认原物体的表面，保留已有几何"
            return dict(self.tracked_object(key), refreshed=False, refresh_reason=reason)
        mask, score, sample = measured
        new = Tracker(item["label"], query=query)
        new.start(mask, score, cv2.cvtColor(frame.raw.rgb, cv2.COLOR_RGB2GRAY), sample)
        new.preview_enabled = original.preview_enabled
        new.features = original.features
        with self.cv:
            if self.trackers.get(key) is not original or self.relation_version != frame.relations.version:
                raise ValueError("重测期间物体关联已变化")
            self.trackers[key] = new
            self.revision += 1
            self.cv.notify_all()
            done = self.cv.wait_for(lambda: self.closing() or self.trackers.get(key) is not new or
                                    self.frame.items.get(key, {}).get("measurement_seq", 0) >= frame.seq, FIND_S)
            if not done or self.closing() or self.trackers.get(key) is not new:
                raise ValueError("重测未取得已确认的新场景")
            accepted = self.frame.items[key].get("measurement_accepted", True)
        return dict(self.tracked_object(key), refreshed=accepted,
                    refresh_reason="" if accepted else "新观测不完整，保留已有几何")

    @staticmethod
    def match_observation(frame, key, candidates):
        """Compare in 3-D on the portion already seen. Larger outlines need not have high IoU."""
        from scipy.spatial import cKDTree

        model = frame.models.get(key)
        if model is None or not len(model.measured_surface):
            return None
        hits = []
        local = model.measured_surface - model.center_offset
        previous = model.center + local @ model.rotation.T
        for mask, score in candidates:
            if model.pose.source == "attached":
                # Express this exposure in the held body's axes before fitting its new extent.
                from ..l1.self_filter import robot_pixels
                from ..l1.tracking import robot_boxes
                raw = frame.exposure or frame.raw
                other = {arm: body for arm, body in frame.world.held.items() if body[0] != key}
                excluded = robot_pixels(raw, robot_boxes(None, frame.row, other, stroke=frame.world.stroke))
                inverse = np.eye(4)
                inverse[:3, :3] = model.rotation.T
                inverse[:3, 3] = -model.rotation.T @ model.center
                reference = replace(frame, exposure=replace(raw, pose=inverse @ raw.pose),
                                    world=replace(frame.world, table=None), robot_mask=excluded)
            else:
                reference = frame
            sample = ObjectFusion.sample(reference, model.identity.label, mask, score)
            if sample is None or not len(sample["cloud"]):
                continue
            cloud = sample["cloud"]
            if model.pose.source == "attached":
                sample["local_center"] = sample["center"]
                cloud = model.center + cloud @ model.rotation.T
            # A unique majority of the smaller patch must explain measured surface points.
            small, large = sorted((previous, cloud), key=len)
            shared = np.isfinite(cKDTree(large).query(small, distance_upper_bound=SURFACE)[0])
            if shared.mean() > .5:
                hits.append((mask, score, sample))
        return hits[0] if len(hits) == 1 else None

    def prepare_find(self, frame, search):
        """Return existing observations directly. New and lost objects share the batch image."""
        target, at, box = search.label, search.at, search.box
        name = same_name(target) if target is not None else None
        alias = self.canonical(self.aliases.get(name))
        named = [k for k, item in frame.items.items() if k == alias or name == same_name(item["label"])]
        matches = named if target is not None else list(frame.items)
        if at is not None or box is not None:
            matches = [k for k in matches if frame.items[k]["visible"] and self._covers(k, at, box)]
        if len(matches) == 1:
            key = matches[0]
            item = frame.items[key]
            if (not named or self.robot.identify is None or item.get("visible")
                    or item.get("attached") or key in self.released):
                return self.tracked_object(key)
            search.lost = key
            search.label = item["label"]
            if search.query is None:
                search.query = self.trackers[key].query
        if len(matches) > 1:
            return self._missing(target or "unknown", f"有 {len(matches)} 个匹配，请用 at 指定")
        if target is None:
            return self._missing("unknown", "该处没有已跟踪的物体，请同时给出名称")
        if named and not search.lost:
            return self._missing(target, "同名物体已在别处跟踪，请换一个能区分的名称")
        if box is not None:
            search.at = ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
        search.query = sam_prompt(search.label, search.query)
        if (search.at is None or search.lost) and self.robot.identify is not None:
            search.masks = self.robot.vision.segment(frame.raw.rgb, search.query, None, None, None)
            if not search.masks:
                return self._miss(search, f"未分割出目标（{search.query}），可调整 prompt 后再查")
        return None

    def _covers(self, key, at, box):
        mask = self.display_tracks[key].mask
        if mask is None:
            return False
        h, w = mask.shape
        if at is not None:
            u, v = map(int, at)
            return bool(0 <= u < w and 0 <= v < h and mask[v, u])
        x0, y0, x1, y1 = map(int, box)
        if not (0 <= x0 <= x1 < w and 0 <= y0 <= y1 < h):
            raise ValueError("图像框超出范围")
        return bool(mask[y0 : y1 + 1, x0 : x1 + 1].any())

    def _miss(self, search, reason):
        if search.lost:
            return self.tracked_object(search.lost) | {"reason": reason}
        return self._missing(search.label, reason)

    def finish_finds(self, frame, searches):
        """Identify once, start all trackers, then collect their measurements."""
        matches = {s.label: s.masks for s in searches.values() if s.masks}
        results, tracking = {}, {}
        chosen, error = {}, "画面里没有认出该物体"
        if matches:
            rgb = frame.raw.rgb
            try:
                chosen = self.robot.identify(rgb, matches)
            except (RuntimeError, ValueError) as exc:
                error = f"辨认失败，{exc}"
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        checkpoint(self.robot.cancel)
        for ticket, search in searches.items():
            seen = None
            if search.masks:
                if not chosen.get(search.label):
                    results[ticket] = self._miss(search, error)
                    continue
                mask, score = chosen[search.label]
                measurement = (ObjectFusion.sample(frame, search.label, mask, score)
                               if getattr(frame, "exposure", None) is not None else None)
                seen = (mask, score, gray, measurement)
            if search.lost:
                key = search.lost
                new = Tracker(search.label, query=search.query)
                new.start(*seen)
                with self.cv:
                    new.preview_enabled = self.trackers[key].preview_enabled
                    self.trackers[key] = new
                    self.revision += 1
                    self.cv.notify_all()
            else:
                key = self.rpc(self.generation, "track", label=search.label, at=search.at, query=search.query,
                               seen=seen, origin=search.origin)
            tracking[ticket] = key

        for ticket, key in tracking.items():
            search = searches[ticket]
            if search.lost:
                self._await_sight(key)
                results[ticket] = self.tracked_object(key)
            else:
                results[ticket] = self._measured(key, search.label)
        return results

    @staticmethod
    def _missing(label, reason):
        return {"id": None, "label": label, "found": False, "visible": False, "attached": None, "reason": reason}

    def _measured(self, key, label):
        item = self._await_sight(key)
        if item.get("visible"):
            return self.tracked_object(key)
        self.rpc(self.generation, "stop", key)
        self.current()
        return self._missing(label, item.get("reason") or f"{FIND_S:.0f} 秒内未识别到")

    def _pending_identity(self, key):
        """Flow can follow a partial outline before fusion confirms its new position."""
        mask = self.measured_masks.get(key)
        if mask is None:
            return False
        for other in self.trackers:
            if other == key:
                break
            old = self.frame.items[other]
            if old.get("visible") or old.get("attached"):
                continue
            if other in self.measured_masks and mask_iou(mask, self.measured_masks[other]) > .5:
                return True
        return False

    def _await_sight(self, key):
        """The first confirmed measurement, or why there is none."""
        deadline = monotonic() + FIND_S
        item = {}
        with self.cv:
            while monotonic() < deadline and not self.closing():
                self.cv.wait(0.05)
                if not self.frame or self.frame.items.keys() != self.trackers.keys():
                    continue
                key = self.canonical(key)
                item = self.frame.items[key]
                if item.get("visible"):
                    if not self._pending_identity(key):
                        break
                    item = {"reason": "同一轮廓的原跟踪尚未确认位置"}
                elif item.get("reason") and not item.get("segment_pending"):
                    break
        return item

    def observe_feature(self, key, name, local_xyz, stamp, camera):
        """Store a measured feature in the stable object frame, independently of envelope updates."""
        with self.cv:
            tracker = self.trackers[key]
            offset = self.frame.items[key].get("center_offset", (0., 0., 0.))
            feature = LocalFeature(name, tuple(np.add(local_xyz, offset).tolist()), stamp, camera)
            tracker.features = tuple(f for f in tracker.features if f.name != name) + (feature,)

    def spout_for(self, key):
        """Associate an explicit reading with the same visible body, without running vision again."""
        reading = self.robot.spout_observation
        if reading is None:
            return None
        outline, angle, feature = reading
        with self.cv:
            frame = self.current()
            mask = self.measured_masks.get(key)
        if self._independent(frame.items.get(key, {})) and mask is not None and mask_iou(outline, mask) > .5:
            return angle, feature
        return None

    @staticmethod
    def _independent(item):
        return (item.get("visible") and not item.get("remembered") and not item.get("attached")
                and item.get("source") not in ("released", "occluded", "attached")
                and item.get("depth_source") == "lingbot")

    @staticmethod
    def measured_target(frame, key):
        """Require current visual evidence, independent of any existing attachment."""
        item = frame.items.get(key, {})
        if not StationScene._independent(item):
            raise ValueError("缺少当前独立视觉测量，请重新观测目标")
        return item

    def resume_grasp(self, key, arm, local, saved, home, last_home, basis):
        """Under cv, reuse measured contact checks without treating a suspended body as a new pickup."""
        super().attachment("attach", key, arm)
        # Use current measured geometry. Only the independently verified grasp transform survives reconnection.
        self.held[arm] = replace(self.held[arm], local=local)
        self.homes[key], self.last_homes[key] = home, last_home
        self.home_bases[key] = basis, basis
        self.turned[key] = saved["turned"]
        item = self.taken(key, arm)
        self.pickup_items[arm] = self.pickup_metadata(item, saved["pickup"]) | {"center": last_home}
        self.revision += 1
        self.cv.notify_all()

    def attachment(self, op, key, arm):
        # Called under the scene lock. Save the last visible geometry before
        # the tracker switches to reporting a body relative to the flange.
        physical = getattr(self.robot.device, "physical", None)
        held = self.held.get(arm)
        super().attachment("attach" if op == "bind" else op, key, arm)
        flange = self.robot.plan.kin.fk_and_jacobian(arm, self.robot.state()[arm].joints, tcp_offset=None)[0]
        if op in ("attach", "bind"):
            item = self.taken(key, arm)
            self.pickup_items[arm] = self.pickup_metadata(item, {})
            if op == "attach" and (reading := self.grasp_spouts.pop(arm, None)) and reading[0] == key:
                self.pickup_items[arm]["spout"] = (reading[1], "")
                self.pickup_items[arm]["spout_feature"] = reading[2]
                if "geometry" in item:
                    angle = np.radians(reading[1])
                    radius = item.get("rim_radius", item["geometry"].size[0] / 2)
                    point = (radius * np.cos(angle), radius * np.sin(angle), item["geometry"].size[2] / 2)
                    self.observe_feature(key, "spout", point, self.frame.stamp, "head")
                self.robot.spout_observation = None
            # A suspended body supplies no evidence of its previous support position.
            first_pickup = key not in self.homes
            origin_center = None
            if op == "attach":
                binding = self.held[arm]
                pose = flange @ binding[1]
                if item.get("geometry") and not item["geometry"].center_known:
                    pose[:3, 3] -= pose[:3, :3] @ binding.center_offset
                    self.held[arm] = replace(binding, pickup_origin=pose, first_pickup=first_pickup)
                else:
                    origin_center = tuple(pose[:3, 3].tolist())
            self.pickup_items[arm]["center"] = origin_center
            if first_pickup:
                self.homes[key] = origin_center
            self.last_homes[key] = origin_center
            self.tilts[key] = 0.0
            if physical and physical.record:
                from ..recovery import basis
                origin = basis(self.frame, self.robot.plan.kin, physical.record.workspace) if op == "attach" else None
                first = origin if first_pickup else self.home_bases.get(key, (None, None))[0]
                self.home_bases[key] = first, origin
        else:
            # A held body has the axes of lift_link at the moment it was gripped. See `payload`.
            turn = flange[:3, :3] @ held[1][:3, :3]
            angle = float(np.arctan2(turn[1, 0] - turn[0, 1], turn[0, 0] + turn[1, 1]))
            self.turned[key] = self.turned.get(key, 0.0) + angle
            self.pickup_items.pop(arm, None)
        if physical:
            physical.save(arm)
