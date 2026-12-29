"""Latest-only image tracking. No device reads or trajectory submission in this worker."""

from copy import copy
from dataclasses import dataclass
from threading import Condition, Thread
from time import monotonic

import numpy as np

from .depth import valid
from .segment_worker import SegmentWorker
from .tracking import Tracker, measure_targets


@dataclass(frozen=True)
class TargetBatch:
    seq: int
    source: object
    tracks: dict
    snapshots: dict
    items: dict
    timing: dict
    error: str | None = None


def _still_matches(source, current, mask):
    """A delayed mask may only classify current returns when a fresh comparison supports it."""
    if (mask is None or mask.shape != current.depth.shape or
            not np.allclose(source.k, current.k, rtol=0, atol=1e-5)
            or np.linalg.norm(source.pose[:3, 3] - current.pose[:3, 3]) > .002
            or np.linalg.norm(source.pose[:3, :3] - current.pose[:3, :3]) > .004):
        return False
    a, b = source.depth[mask], current.depth[mask]
    shared = valid(a) & valid(b)
    if shared.sum() >= 30 and np.median(abs(a[shared] - b[shared])) > .006:
        return False
    if valid(a).sum() >= 30 and valid(b).sum() < 30:
        return False
    diff = abs(source.rgb[mask].astype(np.int16) - current.rgb[mask])
    return bool(diff.size and diff.mean() < 8 and np.count_nonzero(diff > 35) < .04 * diff.size)


class TargetWorker:
    def __init__(self, stop, segment, completion):
        self.cv = Condition()
        self.stop = stop
        self.segment = segment
        self.completion = completion
        self.request = self.result = None
        self.thread = Thread(target=self._run, daemon=True, name="scene-targets")
        self.thread.start()

    def offer(self, seq, source, tracks, held):
        with self.cv:
            self.request = seq, source, tracks, held
            self.cv.notify()

    def close(self):
        self.stop.set()
        with self.cv:
            self.cv.notify_all()
        self.thread.join()

    def _run(self):
        sam = SegmentWorker(self.stop)
        try:
            while not self.stop.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.request is not None or self.stop.is_set())
                    if self.stop.is_set():
                        return
                    seq, source, tracks, held = self.request
                    self.request = None
                start = monotonic()
                try:
                    items = measure_targets(source, tracks, held, self.segment, self.completion, seq,
                                            segment_worker=sam)
                    timing = {"tracking": (monotonic() - start) * 1000, "segment": sam.elapsed,
                              "segment_source": sam.source_seq, "completion": 0.}
                    # Trackers replace their masks, optical flow state and preview on each pass.
                    snapshots = {k: copy(t) for k, t in tracks.items()}
                    result = TargetBatch(seq, source, tracks, snapshots, items, timing)
                except Exception as exc:  # noqa: BLE001 - keep raw sensing live, invalidate the target layer
                    result = TargetBatch(seq, source, {}, {}, {}, {}, str(exc) or type(exc).__name__)
                with self.cv:
                    self.result = result
                    self.cv.notify_all()
        finally:
            sam.close()

    def latest(self, seq, source, tracks, held):
        with self.cv:
            batch = self.result
        items, snapshots = {}, {}
        bound = {v[0] for v in held.values()}
        for key, tr in tracks.items():
            # Never read mutable tracker state here. Even absent tracks need
            # an empty preview so no previous detection leaks into the UI.
            snapshots[key] = Tracker(tr.label, at=tr.at, query=tr.query)
            if key in bound:
                continue
            if batch and batch.tracks.get(key) is tr and key in batch.items:
                item = batch.items[key]
                saved = batch.snapshots[key]
                if (not item["visible"] or seq == batch.seq or
                        _still_matches(batch.source, source, saved.mask)):
                    snapshots[key] = copy(saved)
                    if seq != batch.seq:
                        # Old alternatives and their pixel boxes are not current evidence.
                        snapshots[key].preview = (("flow", ((saved.mask, saved.score),), saved.mask, None, False)
                                                  if item["visible"] else None)
                    items[key] = dict(item, target_scene=batch.seq, target_stamp=batch.source.stamp)
                    continue
            reason = batch.error if batch and batch.error else "等待目标更新"
            items[key] = {"label": tr.label, "visible": False, "target_pending": True, "reason": reason}
        return items, snapshots, batch
