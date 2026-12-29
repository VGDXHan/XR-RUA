"""A serial consumer shares one confined kernel with a cancellable model producer."""

import re
from threading import Event, Timer
from time import monotonic

from rua_harness.kernel.host import CallFailed, CellResult

from ..action import monitor_scope
from ..duplex import Ledger, StopToken
from ..l0.device import checkpoint
from ..trace import current, pretty
from .lookahead import foreseeable
from .scene_log import bindings
from .tools import Effect
from .units import complete_lines, preview_code, split

WATCHDOG_SECONDS = 180.0
MAX_UNITS = 128


class Turn:
    def __init__(self, session, record):
        self.s, self.record = session, record
        self.stop = StopToken(session.cancel)
        self.abort = Event()
        self.ledger = Ledger(session.robot, session.turn)
        self.cell = CellResult("", None)
        self.monitor = None
        self.units = []
        self.futures = []
        self.prefix = ""
        self.started = None
        self.failure = ""
        self.overrun = Event()
        self.watchdog = Timer(WATCHDOG_SECONDS, self.expire)
        self.watchdog.daemon = True
        self.last_raw = 0
        self.next_preview = 0
        self.closed = False
        self.changed = session.changed
        self.moved = False  # a motion has begun
        self.motion_returned = False
        self.touched = set()  # objects this turn takes, moves or sets down

        self.reason = ""  # why the turn was interrupted
        self.halting = 0  # interruptions on their way to the arms
        self.texts, self.reasons = [], []  # what the user said and what happened since the last turn

    def expire(self):
        self.overrun.set()
        self.stop.revoked.set()
        self.s.cancel.set()
        with self.changed:
            self.changed.notify_all()

    @property
    def queues(self):
        return getattr(self.s.task, "queues", None)

    def interrupt(self, reason):
        """Stop writing and moving and think again with the reason. Any thread may call it."""
        with self.changed:
            if reason not in self.reason:
                self.reason = "；".join(filter(None, (self.reason, reason)))
            self.failure = "interrupted"
            self.stop.revoked.set()
            self.changed.notify_all()
        if self.queues:
            self.queues.interrupt(reason)

    def seal(self):
        """Leave later interruptions to the next turn. Returns the reason if this one was interrupted."""
        with self.changed:
            self.changed.wait_for(lambda: not self.halting)
            if self.s.work is self:
                self.s.work = None
        if self.reason:
            self.cell.error = f"Blocked: {self.reason}"
        return self.reason

    def __enter__(self):
        s = self.s
        with self.changed:
            s.work = self
            self.texts = s.inbox.take()
            self.reasons, s.reasons = s.reasons, []
        if self.queues:
            if self.queues.halt:
                try:
                    self.queues.join()
                except CallFailed as exc:
                    self.reasons.append(exc.text)
            with self.changed:
                if not self.reason:
                    self.queues.resume()
        s.robot.records.turn = s.turn
        if s.robot.identify is not None:
            s.robot.identify.cancel = self.stop
        s.robot.vision.pictures.clear()
        s.robot.vision.supplements.clear()
        s.robot.readings.clear()
        s.kernel.dispatch = self.dispatch
        self.watchdog.start()
        return self

    def dispatch(self, name, args, kwargs):
        # A Python handler may catch Blocked. Keep the interruption latched
        # on the host until a fresh decision opens the next turn.
        if self.reason or self.failure == "scene_interrupted":
            raise CallFailed("Blocked", self.reason or "动作已中断，请下一轮重新规划")
        motion = False
        try:
            if name in self.s.robot.api:
                spec = self.s.robot.api.resolve(name, args, kwargs)
                motion = spec.effect == Effect.MOTION
            if motion:
                self.touched |= self.held() | {v for v in (*args, *kwargs.values()) if isinstance(v, str)}
                with self.changed:
                    self.moved = True
                    self.changed.notify_all()
            token = monitor_scope.set(self.monitor)
            try:
                result = self.ledger.dispatch(name, args, kwargs, line=self.s.kernel.call_line)
            finally:
                monitor_scope.reset(token)
            self.motion_returned |= motion
            return result
        except CallFailed as exc:
            if name in ("scene", "task.tilt") and exc.kind == "Blocked":
                self.failure = "scene_interrupted"
                self.cell.error = f"Blocked: {exc.text}"
                self.stop.revoked.set()
            raise
        finally:
            if motion:
                self.touched |= self.held()

    def held(self):
        scene = self.s.robot.live_scene
        return {held[0] for held in scene.held.copy().values()} if scene else set()

    def __exit__(self, kind, exc, tb):
        if kind or (self.units and not self.closed):
            self.abort.set()
        try:
            self.drain()
        finally:
            self.seal()
            self.watchdog.cancel()
            self.ledger.finish(self.cell, getattr(self.queues, "outcomes", None),
                               getattr(getattr(self.s.task, "finds", None), "results", None))
            self.record.update(
                statements=self.ledger.rows,
                actions=self.ledger.calls,
                output=self.cell.output,
                calls=self.cell.calls,
                readings=self.s.robot.readings.copy(),
                variables=self.s.variables,
                scene_handles=bindings(self.s.robot, self.s.scene_handles),
                stopped=self.cell.stopped,
                restarted=self.cell.restarted,
                execution_seconds=self.cell.elapsed,
                streamed_units=sum(r["early"] for r in self.ledger.rows),
            )
            if self.cell.error:
                self.record.update(error=self.cell.error, status="tool_error")
            if self.overrun.is_set():
                raise RuntimeError("本轮看门狗超时，停止会话并复核设备状态")
        return False

    def feed(self, raw):
        if self.stop.is_set() or len(raw) <= self.last_raw:
            return
        now = monotonic()
        preview = preview_code(raw) if now >= self.next_preview else ""
        if preview:
            self.progress(preview)
            self.next_preview = now + 0.08
        if r"\n" not in raw[max(self.last_raw - 1, 0) :]:
            self.last_raw = len(raw)
            return
        self.last_raw = len(raw)
        # Do not dispatch a prefix if a monitor could still follow the code.
        if getattr(self.s.task, "supports_monitor", False):
            raw, ready = re.subn(r'^\s*\{\s*"monitor"\s*:\s*null\s*,', "{", raw)
            if not ready:
                return
        code = complete_lines(raw)
        if not code or not code.startswith(self.prefix) or code == self.prefix:
            return
        try:
            units = split(code, final=False)
        except (SyntaxError, ValueError, RecursionError, OverflowError):
            return  # unfinished expression, multiline call, comment or suite
        if len(self.ledger.rows) - len(self.units) + len(units) > MAX_UNITS:
            return
        if len(units) > len(self.units):
            if not preview:
                self.progress(preview_code(raw) or code)
            self.enqueue(units, early=True)
            self.prefix = code
            self.record["partial_code"] = code

    def progress(self, code=None):
        trace = current.get()
        if trace:
            calls = list(self.record.get("tool_calls", ()))
            if code:
                calls.append({"name": "python", "arguments": {"code": code}, "status": "executing"})
            data = {"tool_calls": calls, "streaming": bool(code)}
            if len(calls) == 1:
                data.update(tool=calls[0]["name"], arguments=calls[0]["arguments"])
            if "source" in self.record:
                data["source"] = self.record["source"]
            trace.save(trace.write, "progress.json", pretty(data))

    def enqueue(self, units, *, early):
        if units[: len(self.units)] != self.units:
            raise RuntimeError("流式语句与最终代码不一致，禁止重放")
        rows = self.ledger.rows
        # NativeBatch appends the current call only once its arguments are complete.
        call_index = len(self.record["tool_calls"]) - (0 if early else 1)
        for unit in units[len(self.units) :]:
            self.units.append(unit)
            row = {
                "id": f"T{self.s.turn}.S{self.s.next_step}",
                "call_index": call_index,
                "line": unit.line,
                "code": unit.code,
                "status": "QUEUED",
                "early": early,
                "intent": unit.intent,
            }
            rows.append(row)
            self.s.next_step += 1
            if not self.stop.is_set():
                index = len(rows) - 1
                future = self.s.pool.submit(self.execute, index, unit, row)
                self.futures.append(future)
                future.add_done_callback(self._wake)

    def _wake(self, _):
        with self.changed:
            self.changed.notify_all()

    def running(self):
        jobs = list(self.queues.jobs.values()) if self.queues else []
        return any(not job.done() for job in (*self.futures, *jobs))

    def speculate(self, start):
        """Have the next block written as soon as this one moves, unless that needs this one's result."""
        if not start or self.s.pending_motion or not foreseeable(self.ledger.code, self.s.robot.api.motions()):
            return
        with self.changed:
            self.changed.wait_for(lambda: self.stop.is_set() or self.moved or all(f.done() for f in self.futures))
            if self.stop.is_set() or not self.moved or not self.running() or self.s.robot.vision.pictures:
                return
        start(self)

    def drain(self):
        for future in self.futures:
            future.result()
        self.futures.clear()
        self.join_pending()

    def join_pending(self):
        finds = getattr(self.s.task, "finds", None)
        if finds and finds.pending:
            # An async find can issue a separate recognition request while the GLM stream is open.
            self.s.pool.submit(finds.join, cancel=self.abort.is_set() or self.stop.is_set()).result()
        if self.abort.is_set() or self.stop.is_set() or self.failure:
            self.join_motion()

    def join_motion(self):
        queues = self.queues
        if queues and queues.jobs:
            if (self.abort.is_set() or self.stop.is_set()) and not self.reason:
                queues.abort.set()
            try:
                result = queues.join()
                self.cell.output += "\n[task.join] " + str(result)
            except CallFailed as exc:
                self.cell.error = self.cell.error or f"{exc.kind}: {exc.text}"
                self.failure = self.failure or "queue"
                self.stop.revoked.set()

    def finish(self, code, start=None, *, last=True):
        if not code.startswith(self.prefix):
            raise RuntimeError("流式前缀与完整调用不一致，停止后续执行")
        self.ledger.code = "\n".join(filter(None, (self.ledger.code, code)))
        try:
            units = split(code, final=True)
            if len(self.ledger.rows) - len(self.units) + len(units) > MAX_UNITS:
                raise ValueError(f"每轮最多 {MAX_UNITS} 个执行单元")
        except (SyntaxError, ValueError, RecursionError, OverflowError) as exc:
            self.abort.set()
            self.drain()
            self.cell.error = self.cell.error or f"{type(exc).__name__}: {exc}"
            self.failure = "invalid_code"
        else:
            self.enqueue(units, early=False)
            self.speculate(start)
            self.drain()
            if units and not self.stop.is_set():
                self.merge(self.s.kernel.run("", mode="flush"))
        if last:
            self.closed = True
            self.seal()
        else:
            self.units = []
            self.last_raw = 0
            self.prefix = ""
        self.verify()
        return self.cell

    def broken_off(self, reason):
        """The rest of the code never came. The lines that did are carried out, and the next turn goes on from there."""
        self.drain()
        self.failure = self.failure or "generation"
        self.cell.error = self.cell.error or f"{reason}，代码只收到上面这些。接着写还没做的"
        return self.cancelled_result()

    def cancelled_result(self):
        self.drain()
        self.seal()
        self.verify()
        if not self.failure:
            raise RuntimeError("生成取消且无法确认已执行范围")
        self.ledger.code = "\n".join(filter(None, (self.ledger.code, self.prefix)))
        self.closed = True
        return self.cell

    def verify(self):
        checkpoint(self.s.cancel)
        if self.s.robot.fatal:
            raise self.s.robot.fatal
        if self.cell.stopped or self.cell.restarted:
            raise RuntimeError(self.cell.error or "Python 会话已结束")

    def merge(self, part):
        for call in part.calls:
            call["t"] = round(call["t"] + self.cell.elapsed, 4)
        self.cell.calls.extend(part.calls)
        self.cell.elapsed += part.elapsed
        self.cell.output = (self.cell.output + part.output)[-200000:]
        self.cell.error = self.cell.error or part.error
        self.cell.stopped |= part.stopped
        self.cell.restarted |= part.restarted

    def execute(self, index, unit, row):
        if self.stop.is_set() or self.abort.is_set():
            return
        s = self.s
        self.ledger.index = index
        if self.started is None:
            self.started = self.ledger.started = monotonic()
        try:
            row["status"] = "RUNNING"
            s.events.emit("unit", turn=s.turn, unit=row["id"], early=row["early"],
                          line=unit.line, call_index=row["call_index"])
            before = len(self.ledger.calls)
            part = s.kernel.run("\n" * (unit.line - 1) + unit.code, mode="part")
            s.events.emit("unit_end", turn=s.turn, unit=row["id"],
                          error=(part.error or "").strip().split("\n")[-1])
            self.merge(part)
            s.variables = part.variables
            s.scene_handles = part.scene_handles
            if row["early"] and len(self.ledger.calls) > before:
                self.record.setdefault("streamed_prefix", self.ledger.calls[before]["name"])
            if self.failure == "scene_interrupted" or self.reason and part.error:
                row["status"] = "INTERRUPTED"
            elif part.error or part.stopped or part.restarted:
                self.failure = "execution"
                self.stop.revoked.set()
            else:
                row["status"] = "COMPLETED"
        except Exception:
            self.stop.revoked.set()
            raise
