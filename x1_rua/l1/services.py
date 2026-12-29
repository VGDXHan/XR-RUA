"""Shared, lazy local vision workers. A session may inject other camera services."""

from threading import Lock


class VisionServices:
    def __init__(self):
        self.segment_lock = Lock()
        self.depth_lock = Lock()
        self.segmenter = None
        self.completer = None

    def dense(self, frame):
        with self.depth_lock:
            if self.completer is None:
                from .depth import Completion

                self.completer = Completion()
            return self.completer(frame)

    def segment(self, *args):
        with self.segment_lock:
            if self.segmenter is None:
                from .sam import Segmenter

                self.segmenter = Segmenter()
            return self.segmenter.find(*args)
