"""Resident perception nodes and a latest-only, timestamped camera adapter."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import replace
from threading import Condition, Event, Thread
from time import monotonic
from uuid import uuid4

import numpy as np

from ..config import CAMS
from ..l1.depth import predicted
from ..l1.object_fusion import ObjectFusion
from ..l1.scene import MAX_AGE
from ..l1.segment_worker import SegmentWorker
from ..l1.tracking import GLASS_MARGIN, joined, robot_boxes, shown
from .depth_client import DepthClient
from .local import Worker

GLASS_S = 0.5  # the six words take 0.2 s of the graphics card that the depth completion also needs


class Stream:
    """Acquire RGB, registered input and joints together, before network latency."""

    def __init__(self, device, graph):
        self.device = device
        self.sensor = device.cameras
        self.graph = graph
        self.stop = Event()
        self.cv = Condition()
        self.last = None
        self.error = ""
        self.after_motion = 0.0
        self.threads = [Thread(target=fn, name="depth-" + fn.__name__, daemon=True)
                        for fn in (self.capture, self.receive)]
        for thread in self.threads:
            thread.start()

    def fail(self, exc):
        with self.cv:
            self.error = str(exc) or type(exc).__name__
            self.last = None
            self.cv.notify_all()
        self.stop.wait(0.05)

    def capture(self):
        """Capture when the depth node is free, so no exposure ages in its queue."""
        stamp = None
        start = monotonic()
        while not self.stop.is_set():
            try:
                self.graph.lingbot_depth.idle(0.15)
                start = monotonic()
                frames, row = self.sensor.decision_frame(self.device.state)
                raw = frames["head"]
                if raw.stamp == stamp:
                    self.stop.wait(0.005)
                    continue
                stamp = raw.stamp
                if raw.received is None:
                    raw.received = start
                self.graph.lingbot_depth.publish(frames, row)
            except Exception as exc:  # noqa: BLE001 - invalidate the scene until the next healthy exposure
                self.fail(exc)
            self.stop.wait(max(0.0, start + 0.075 - monotonic()))

    def receive(self):
        """Use the newest finished depth, paired with the images and joints it was computed from."""
        while not self.stop.is_set():
            try:
                latest = self.graph.lingbot_depth.latest(0.1)
                if latest is None:
                    continue
                frames, row, dense, inference_ms = latest
                raw = frames["head"]
                head = predicted(raw, lambda _, dense=dense: dense)
                head.inference_ms = inference_ms
                if hasattr(raw, "preview_paths"):
                    head.tick, head.preview_paths = raw.tick, raw.preview_paths
                age = monotonic() - head.received
                if not 0 <= age <= MAX_AGE:
                    raise ValueError(f"LingBot-Depth 帧龄 {age:.3f}s 已过期")
                frames = dict(frames, head=head)
                with self.cv:
                    self.last = (frames, row)
                    self.error = ""
                    self.cv.notify_all()
                self.graph.publish_camera(frames)
            except Exception as exc:  # noqa: BLE001 - never reuse depth across a failed inference
                self.fail(exc)

    def decision_frame(self, state, names=CAMS, *, after=None):
        deadline = monotonic() + MAX_AGE
        with self.cv:
            while not self.stop.is_set():
                if self.last:
                    frames, row = self.last
                    head = frames["head"]
                    if (
                        head.stamp != after
                        and head.received > self.after_motion
                        and monotonic() - head.received <= MAX_AGE
                    ):
                        return frames, row
                remaining = deadline - monotonic()
                if remaining <= 0:
                    break
                self.cv.wait(min(0.05, remaining))
        raise ValueError(self.error or "未收到有效的 LingBot-Depth 新帧")

    def frame(self, cam, geometry=True):
        if not geometry:
            return self.sensor.frame(cam, False)
        frames, _ = self.decision_frame(None)
        if cam not in frames:
            raise ValueError(f"{cam} 缺少同步画面")
        return frames[cam]

    def preview(self, cam):
        return self.sensor.preview(cam)

    def rates(self):
        return self.sensor.rates()

    def seen(self):
        """Latest LingBot head frame and exposure joints for display and liquid feedback, before scene fusion."""
        with self.cv:
            last = self.last
        if last is None or monotonic() - last[0]["head"].received > MAX_AGE:
            return None
        return last[0]["head"], last[1]

    def invalidate(self):
        if hasattr(self.sensor, "invalidate"):
            self.sensor.invalidate()
        self.after_motion = monotonic()

    def close(self):
        self.stop.set()
        with self.cv:
            self.cv.notify_all()
        for thread in self.threads:
            thread.join()


class SceneInputs:
    """One scene generation. Keep tracking identity across worker snapshots."""

    def __init__(self, graph, stop, rgb):
        self.graph = graph
        self.epoch = uuid4().hex
        self.sam = SegmentWorker(stop)
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="projection")
        self.glass_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="glass")
        # Pixels of things the sensor sees badly. Known before the first exposure, which would age waiting for them.
        self.glass = graph.sam3(rgb)
        self.glass_next, self.glass_due = None, 0.0

    def close(self):
        self.sam.close()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.glass_pool.shutdown(wait=True, cancel_futures=True)

    def outline(self, rgb, holds):
        """Outlines of glass and metal things. A hand splits what it holds, so its own prompt adds the pieces."""
        found = self.graph.sam3(rgb)
        for prompt, place in holds:
            for mask, _ in joined(self.graph.sam3(rgb, prompt, None, None, None), place):
                found = found | mask
        return found

    def see_glass(self, scene, source, row, tracks, held):
        """Latest finished outlines. Asks for new ones without waiting."""
        if self.glass_next is None and monotonic() >= self.glass_due:
            self.glass_due = monotonic() + GLASS_S
            queries = {key: tracks[key].query for key, _, _ in held.values() if key in tracks}
            holds = [(queries[body.name], shown(source, body, GLASS_MARGIN))
                     for body in robot_boxes(scene.robot.plan.kin, row, held) if body.link == 8 and body.name in queries] if queries else []
            self.glass_next = self.glass_pool.submit(self.outline, source.rgb, holds)
        if self.glass_next is not None and self.glass_next.done():
            self.glass, self.glass_next = self.glass_next.result(), None
        return self.glass

    def observe(self, scene, source, row, tracks, held, seq, relations=None):
        if (
            source.depth_source != "lingbot"
            or source.received is None
            or not 0 <= monotonic() - source.received <= MAX_AGE
        ):
            raise ValueError("只接受有效的 LingBot-Depth 观测")
        start = monotonic()
        graph = self.graph
        stroke = getattr(scene.robot.device, "stroke", None)
        glass = self.see_glass(scene, source, row, tracks, held)
        projection = self.pool.submit(graph.pointcloud, source, row, held, stroke)
        sam = self.sam
        sam.begin(tracks, held)
        ready = {k: sam.ready[t] for k, t in tracks.items() if t in sam.ready}
        detached = {}
        for key, t in tracks.items():
            detached[key] = copy(t)
            detached[key].on_selection = None
            detached[key].preview = None
        callbacks = [k for k, t in tracks.items() if t.on_selection]
        updated, items, requests, events = graph.tracker(
            source, detached, held, seq, ready, sam.source if ready else None, callbacks
        )
        for k, obj in updated.items():
            original = tracks[k]
            if obj.independent_mask is not None:
                # A delayed SAM reply can extend the model only with evidence from its own exposure.
                if sam.source[0] == obj.mask_source_seq:
                    table, robot_mask = self.sam_context
                    obj.measurement = ObjectFusion.sample_exposure(
                        sam.source[1], obj.mask_source_seq, obj.label, obj.independent_mask,
                        obj.score, table, robot_mask)
                obj.independent_mask = None
            callback = original.on_selection
            obj.features = original.features  # the station can receive feature readings during tracking
            vars(original).update(vars(obj))
            if k in events and callback:
                callback(**events[k])
            elif k in callbacks:
                original.on_selection = callback
        for k, query in requests.items():
            sam.request(tracks[k], query)
        if requests:
            import cv2

            gray = cv2.cvtColor(source.rgb, cv2.COLOR_RGB2GRAY)
        else:
            gray = None
        sam.finish(source, gray, seq, graph.sam3)
        tracked = monotonic()
        points = projection.result()
        if sam.source is not None and sam.source[0] == seq:
            self.sam_context = points[5], points[-1]
        if monotonic() - source.received > MAX_AGE:
            raise ValueError("投影或跟踪超时，已丢弃过期观测")
        projected = monotonic()
        scene.display_tracks = updated
        fused = graph.object_fusion(self.epoch, source, updated, held, items, seq, points,
                                    relations.releases if relations else {})
        for key, tracker in updated.items():
            tracker.measurement = tracks[key].measurement = None
        if relations and held:
            models = {k: obj["model"] for k, obj in fused[0].items() if "model" in obj}
            refined = relations.refined(models, scene.robot.plan.kin, row)
            if refined is not relations:
                relations, held = refined, refined.held
                points = graph.pointcloud(source, row, held, stroke)
        located = monotonic()
        frame, counts = graph.world_model(self.epoch, source, row, updated, held, fused, seq, stroke, points, glass)
        now = monotonic()
        age = now - frame.received
        scene.robot.emit(
            "scene_observation",
            generation=scene.generation,
            turn=scene.robot.records.turn,
            scene=seq,
            stamp=float(frame.stamp),
            late=age > MAX_AGE,
            timing_ms={
                "age": age * 1000,
                "observe": (now - start) * 1000,
                "tracking": (tracked - start) * 1000,
                "projection_wait": (projected - tracked) * 1000,
                "fusion": (located - projected) * 1000,
                "world": (now - located) * 1000,
                "completion": source.inference_ms,
                "segment": sam.elapsed,
            },
            depth_sources={k: "lingbot" for k in items},
            target_scene=seq,
            geometry_versions=frame.source_revisions,
            relation_version=relations.version if relations else None,
            segment_source=sam.source_seq,
            segment_pending=list(requests),
            occupancy=counts,
            fixtures=[[*b.center[0].tolist(), *b.half.tolist()] for b in frame.world.fixtures[:12]],
        )
        if age > MAX_AGE:
            raise ValueError(f"场景 {seq} 已过期，采集至融合 {age:.3f}s")
        return replace(frame, relations=relations, epoch=self.epoch, robot_mask=points[-1], exposure=source,
                       raw=replace(source, depth=np.where(points[-1], 0.0, source.depth)))


class Nodes:
    names = ("sam3", "tracker", "pointcloud", "object_fusion", "world_model", "shake_planner")

    def __init__(self, graph, directory, cancelled):
        self.workers = []
        try:
            with (directory / "nodes.log").open("a") as log:
                self.workers.append(DepthClient(graph.sensors, log))
                graph.lingbot_depth = self.workers[0]
                for name in self.names:
                    worker = Worker(graph.sensors, name, log)
                    self.workers.append(worker)
                    setattr(graph, name, worker)
            for worker in self.workers:
                worker.ready(cancelled)
        except BaseException:
            self.close()
            raise

    def close(self):
        for w in self.workers:
            w.stop()
        for w in self.workers:
            w.close()
