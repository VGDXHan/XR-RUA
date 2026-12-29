"""Run the GLM/RUA kernel against MuJoCo, keeping simulator state out of the kernel."""

from concurrent.futures import ThreadPoolExecutor
from functools import cache
from time import monotonic

import numpy as np

from ..agent.events import metrics, read_events
from ..agent.types import Verdict
from ..config import CAMS, HZ
from ..runtime import Engines, run_session
from ..station.task import StationTask
from .demo import Trace
from .env import SIM_INSTRUCTION, CocktailEnv
from .realtime import Realtime


@cache
def vision_services():
    """Share the inference engines across sequential sessions, never the camera frames."""
    from ..l1.services import VisionServices
    return VisionServices()


class SimCameras:
    """Keep EGL on one thread across RUA and scene capture."""

    def __init__(self, env):
        self.services = vision_services()
        self.env = env
        self.camera = env.render_copy()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-camera")

    def _capture(self, cam, geometry):
        self.env.snapshot(self.camera)
        captured = monotonic()
        frame = self.camera.frame(cam, geometry)
        frame.received = captured
        if frame.depth is not None:
            frame.depth_source = "sensor"
        return frame, self.camera.state()

    def station_preview(self, frame, images):
        if getattr(images["head"],"preview_paths",None) is not None:
            self.env.station_snapshot = images["head"].tick, frame, images, images["head"].preview_paths

    def frame(self, cam, geometry=True):
        return self.worker.submit(self._capture, cam, geometry).result()[0]

    def _decision(self, names):
        head, row = self._capture("head", True)
        frames = {"head": head}
        for name in names:
            if name != "head":
                frame = self.camera.frame(name, False)
                frame.received = head.received
                frames[name] = frame
        head.tick, head.preview_paths = self.camera.tick, self.camera.preview_paths
        return frames, row

    def decision_frame(self, state, names=CAMS, *, tracking=False):
        return self.worker.submit(self._decision, names).result()

    @property
    def segment(self):
        return self.services.segment

    @property
    def dense(self):
        return self.services.dense

    def close(self):
        try:
            self.worker.submit(self.camera.close).result()
        finally:
            self.worker.shutdown()


class ModelTrace(Trace):
    def __init__(self, timer):
        super().__init__(0)
        self.timer = timer
        self.result = None
        self.metrics = {}

    def report(self, env):
        report = super().report(env)
        if hasattr(env.task, "queues"):
            report["planning"] = env.task.queues.stats
        wall = self.timer.elapsed
        report["wall_seconds"] = wall
        report["realtime_factor"] = report["duration_s"] / wall if wall else None
        report["max_clock_lag_s"] = self.timer.max_lag_s
        commands = np.array([frame["command"] for frame in self.frames])
        changes = np.abs(np.diff(commands, axis=0)).reshape(-1, 2, 7)
        both = (changes[:, :, :6].max(axis=2) > 1e-6).all(axis=1)
        report["simultaneous_arm_steps"] = int(both.sum())
        report["simultaneous_arm_s"] = int(both.sum()) / HZ
        if not env.tick:
            # An initial snapshot on an early stop is not a physics step or a return.
            report.update(success=False, duration_s=0, stages_s={}, returned=False)
        report["agent"] = self.metrics
        report["handoff"] = self.result is not None and self.result.stop_reason == "task"
        if isinstance(env.task, StationTask):
            report["success"] = (
                report["success"]
                and report["handoff"]
                and report["held_during_shake"]
                and report["shake_cycles"] == report["shake_target_cycles"]
                and report["in_cup"] == report["dose"]
                and not report["collisions"]
            )
            if hasattr(env.task, "queues"):
                report["scene_timing"] = env.task.queues.scene.timing()
        report["verdict"] = Verdict.PASS if report["success"] else Verdict.FAIL
        report["stop_reason"] = self.result.stop_reason if self.result else "error"
        report["rounds"] = self.result.turns if self.result else 0
        return report

    def record(self, env):
        # These labels affect playback only. Tilt and contact come from physics.
        vertical = env.data.body("shaker").xmat[8]
        if env.stage == "pick" and env.held("left"):
            env.stage = "cup"
        elif env.stage == "pour" and env.dispensed and vertical > 0.15:
            env.stage = "return"
        elif env.stage == "return" and max(env.command[6], env.command[13]) > 0.9:
            env.stage = "release"
        super().record(env)


def run_glm(env, dest, *, max_turns=24, policy=None, profile="station"):
    if not isinstance(env, CocktailEnv) or env.tick:
        raise ValueError("请使用刚重置的 MuJoCo 环境")
    timer = Realtime(env)
    trace = ModelTrace(timer)
    cameras = SimCameras(env)
    engines = Engines(policy=policy, vision=cameras)
    env.cameras, env.callback, env.stage = cameras, trace.record, "pick"
    try:
        engines.require_policy()
        from ..ros2.runtime import station_graph

        with station_graph(env, dest, env.clock.is_set, env.log), timer:
            trace.result = run_session(
                env,
                SIM_INSTRUCTION,
                env.clock,
                engines,
                env.log,
                lambda *_: None,
                max_turns=max_turns,
                log_root=dest / "logs",
            )
        if trace.result.stop_reason != "task":
            trace.error = trace.result.summary
    except RuntimeError as exc:
        trace.error = str(exc)
    finally:
        if not trace.frames:
            trace.record(env)
        env.callback, env.cameras = None, env
        cameras.close()
    for path in sorted((dest / "logs").glob("*/events.jsonl"))[-1:]:
        trace.metrics = metrics(path.parent)
        if profile == "station":
            trace.metrics["interrupted_turns"] = [
                e["turn"]
                for e in read_events(path)
                if e["event"] == "statements"
                and any(status in ("FAILED", "INTERRUPTED") for status in e["rows"])
            ]
    return trace
