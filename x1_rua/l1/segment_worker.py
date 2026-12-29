"""Single-flight SAM refreshes. Only the capture thread applies masks to trackers."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic


@dataclass(frozen=True)
class Detection:
    matches: object
    elapsed_ms: float
    error: str | None


def _detect(segment, rgb, requests, stop):
    results = {}
    for tracker, query in requests.items():
        if stop.is_set():
            break
        start = monotonic()
        try:
            matches = segment(rgb, query, None, None, None)
        except Exception as exc:  # noqa: BLE001 - a failed model must not stop raw RGB-D capture
            results[tracker] = Detection(None, (monotonic() - start) * 1000, type(exc).__name__)
        else:
            results[tracker] = Detection(matches, (monotonic() - start) * 1000, None)
    return results


class SegmentWorker:
    """Batch misses from one exposure. Never queue intervening camera frames."""

    def __init__(self, stop):
        self.stop = stop
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="scene-sam")
        self.future = None
        self.active = set()
        self.source = None

    def begin(self, trackers, held):
        bound = {key for key, _, _ in held.values()}
        self.active.intersection_update(t for key, t in trackers.items() if key not in bound)
        self.ready = {}
        self.wanted = {}
        self.elapsed = 0.
        self.source_seq = None
        if self.future is not None and self.future.done():
            batch = self.future.result()
            self.future = None
            self.elapsed = sum(d.elapsed_ms for d in batch.values())
            self.source_seq = self.source[0]
            self.ready = {t: d for t, d in batch.items() if t in self.active}
            self.active.clear()

    def request(self, tracker, query):
        if self.future is None:
            self.wanted[tracker] = query

    def finish(self, frame, gray, seq, segment):
        self.ready.clear()
        if self.future is None:
            self.source = None
            if self.wanted and not self.stop.is_set():
                self.source = seq, frame, gray
                self.active = set(self.wanted)
                self.future = self.pool.submit(_detect, segment, frame.rgb.copy(), self.wanted, self.stop)

    def close(self):
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.future = self.source = None
        self.active.clear()
