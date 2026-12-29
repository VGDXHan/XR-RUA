"""One independent observer for the actions submitted by one Python call."""

import json
from threading import Thread
from time import monotonic

from .. import rap
from ..duplex import StopToken
from ..model import message
from ..prompts import read
from ..stream import Dropped
from ..trace import archive
from .context import camera_parts, live_observations


def decision(reply):
    result = json.loads(reply or "")
    if not isinstance(result, dict) or set(result) != {"speed", "reason"} or not isinstance(result["reason"], str):
        raise ValueError("监测模型应返回 speed 和 reason")
    speed = result["speed"]
    if speed is not None and (type(speed) is not int or not 0 <= speed <= 100):
        raise ValueError("监测速度应为 0 到 100 的整数或 null")
    return speed, result["reason"]


class Monitor:
    def __init__(self, session, index, spec):
        self.session = session
        self.model = session.engines.require_monitor()
        self.system = message("system", read("runtime/monitor.txt"))
        self.name = f"T{session.turn}.P{index}"
        self.instruction = spec["instruction"]
        self.views = spec.get("views", ["head"])
        self.cancel = StopToken(session.cancel)
        self.speed = 100
        self.reason = ""
        self.pending = 1  # The Python producer may still submit more actions.
        self.active = set()
        self.worker = None
        with session.changed:
            session.monitors.add(self)

    def reserve(self):
        with self.session.changed:
            self.pending += 1

    def start(self, action):
        with self.session.changed:
            if self.cancel.is_set():
                return
            self.active.add(action)
            if self.worker is None:
                self.worker = Thread(target=self.run, name=f"monitor-{self.name}", daemon=True)
                self.session.monitor_workers.add(self.worker)
                self.worker.start()

    def release(self, action=None):
        with self.session.changed:
            self.active.discard(action)
            self.pending -= 1
            if not self.pending:
                self.close()

    def close(self):
        self.cancel.revoked.set()
        self.session.monitors.discard(self)

    def run(self):
        try:
            self.poll()
        except (Dropped, ValueError, RuntimeError) as exc:
            with self.session.changed:
                if not self.cancel.is_set():
                    self.session.reasons.append(f"{self.name} 监测不可用：{exc}")
                    self.close()
        finally:
            with self.session.changed:
                self.session.monitor_workers.discard(self.worker)

    def poll(self):
        s = self.session
        live = s.robot.live_scene
        previous, stamp, poll = [], None, 0
        while not self.cancel.is_set():
            with live.cv:
                live.cv.wait_for(lambda: self.cancel.is_set() or live.frame is not None
                                 and live.frame.stamp != stamp, timeout=0.1)
                if self.cancel.is_set():
                    return
                if live.frame is None or live.frame.stamp == stamp:
                    continue
                scene, frames = live.frame, live.camera_frames
                stamp = scene.stamp
            with s.changed:
                actions = self.active.copy()
            if not actions:
                continue
            images, poses = camera_parts(frames, [v for v in self.views if v in frames])
            text = live_observations(s.robot, s.task, s.robot.state(), scene, frames,
                                     [v for v in self.views if v not in frames], "", poses)
            now = [{"type": "text", "text": "\n\n" + text}, *images]
            user = message("user", f"[Instruction] {self.name} {self.instruction}\n\n" + rap.declarations(s.task))
            if previous:
                user["content"].append({"type": "text", "text": "\n\n上一份观测"})
                user["content"].extend(previous)
            user["content"].append({"type": "text", "text": "\n\n当前观测"})
            user["content"].extend(now)
            previous = now
            poll += 1
            path = s.directory / "monitor" / self.name / f"{poll:04d}"
            with archive(path, s.notify, self.cancel) as record:
                record.update(kind="monitor", actions=sorted(actions), stamp=stamp)
                reply = self.model.answer([self.system, user], self.cancel, timeout=90)
                if self.cancel.is_set():
                    return
                speed, reason = decision(reply)
                age = monotonic() - scene.received
                record.update(speed=speed, reason=reason, age_s=age)
                self.apply(actions, speed, reason, stamp, age)

    def apply(self, actions, speed, reason, stamp, age):
        s = self.session
        with s.changed:
            if self.cancel.is_set() or not self.active.intersection(actions):
                return
            self.reason = reason
            s.events.emit("monitor", batch=self.name, stamp=stamp, age_s=age, speed=speed, reason=reason)
            if speed == 0:
                notice = f"{self.name} 监测中断全部动作（采样 {stamp:.6f}s，帧龄 {age:.2f}s）：{reason}"
                if s.work and s.work.started is not None:
                    s.reasons.append(notice)
                s.interrupt(notice)
            elif speed is not None:
                self.speed = speed
        if speed:
            for path in s.robot.descents.copy().values():
                if path.monitor is self and path.action in actions:
                    path.retime(speed)
