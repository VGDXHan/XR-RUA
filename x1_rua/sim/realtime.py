"""One wall-clock owner of MuJoCo steps. Controllers only submit targets and wait."""

import time
from threading import Condition, Event, Thread

from ..config import HZ


class Realtime:
    def __init__(self, env):
        self.env = env
        self.changed = Condition(env.lock)
        self.done = Event()
        self.error = None
        self.elapsed = None
        self.max_lag_s = 0.0
        self.thread = Thread(target=self._run, name="mujoco-physics")

    def __enter__(self):
        with self.changed:
            if self.env.realtime is not None:
                raise RuntimeError("仿真时钟已经启动")
            self.env.realtime = self
            self.started = time.monotonic()
            self.thread.start()
        return self

    def _run(self):
        frame = 1
        try:
            while True:
                deadline = self.started + frame / HZ
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    if self.done.wait(remaining):
                        break
                else:
                    # Yield outside env.lock so waiting readers can take a snapshot
                    # between catch-up steps. Keep every step and the original deadline.
                    time.sleep(0)
                with self.changed:
                    if self.done.is_set() or self.env.clock.is_set():
                        break
                    self.env._advance()
                    self.max_lag_s = max(self.max_lag_s, time.monotonic() - deadline)
                    frame += 1
                    self.changed.notify_all()
        except Exception as exc:  # noqa: BLE001 - propagate worker errors to the controlling thread
            self.error = exc
            self.env.clock.set()
        finally:
            with self.changed:
                self.done.set()
                self.changed.notify_all()

    def wait(self, ticks):
        with self.changed:
            target = self.env.tick + ticks
            self.changed.wait_for(lambda: self.env.tick >= target or self.done.is_set())
            if self.error:
                raise RuntimeError(f"仿真推进失败 · {self.error}") from self.error
            return self.env.clock.is_set()

    def __exit__(self, exc_type, exc, tb):
        self.done.set()
        self.thread.join()
        self.elapsed = time.monotonic() - self.started
        self.env.realtime = None
        if self.error and exc is None:
            raise RuntimeError(f"仿真推进失败 · {self.error}") from self.error
