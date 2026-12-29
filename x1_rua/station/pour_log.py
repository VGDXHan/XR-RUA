"""Lossless inputs to each liquid-level reading, grouped by pour in the task log."""

import json
from copy import deepcopy
from datetime import datetime
from itertools import count
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from ..session_state import encode


class PourLog:
    def __init__(self, directory, writer, size, *, emit):
        self.directory, self.writer, self.emit = directory, writer, emit
        self.folder = datetime.now().strftime("pour_%H%M%S_%f")
        self.frames = count(1)
        self.size = tuple(size)

    def record(self, raw, row, center, axis, details):
        """Return a task-relative filename immediately. The session drains the writer on exit."""
        name = f"{self.folder}/{next(self.frames):06d}.npz"
        sample = deepcopy({
            "stamp": raw.stamp, "received": raw.received, "k": raw.k, "pose": raw.pose,
            "row": row, "positions": raw.positions, "center": center, "axis": axis,
            "size": self.size, "details": details,
        })
        # Each published exposure owns its arrays. Keep them alive without copying two full images.
        sample.update(rgb=raw.rgb, depth=raw.depth, depth_source=raw.depth_source)
        self.writer.submit(self._write, name, sample)
        return name

    def _write(self, name, sample):
        path = self.directory / name
        try:
            for key in ("positions", "details"):
                sample[key] = json.dumps(sample[key], ensure_ascii=False, default=encode)
            path.parent.mkdir(mode=0o700, exist_ok=True)
            pending = path.with_suffix(".tmp")
            # NPZ with fast deflate. NumPy 1.26's savez_compressed cannot disable pickle.
            with ZipFile(pending, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
                for key, value in sample.items():
                    with archive.open(key + ".npy", "w") as stream:
                        np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)
            pending.replace(path)
        except Exception as exc:  # noqa: BLE001 - report on the timeline without interrupting the pour
            self.emit("pour", phase="archive_error", archive=name, reason=f"{type(exc).__name__}: {exc}")
