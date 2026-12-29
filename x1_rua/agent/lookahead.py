"""One speculative model request. Its producer never has a kernel or device handle."""

import ast
from queue import SimpleQueue

import numpy as np

from ..duplex import StopToken
from ..l0.device import Paused, checkpoint
from ..model import message
from ..trace import archive, current, pretty
from .units import complete_lines

SEEN = ("look", "pour")  # the next decision needs post-motion observations and feedback
MOVED_M = 0.02  # an object that nobody was to touch


def called(node):
    """The name of the function or method a node calls, or None."""
    return getattr(node.func, "attr", getattr(node.func, "id", None)) if isinstance(node, ast.Call) else None


def foreseeable(code, motions):
    """Whether the next block can be written before the result of this one is known.

    Wait for visual feedback or a result shown after the last motion.
    """
    def moves(node):
        trial = isinstance(node, ast.Call) and any(
            k.arg == "dry_run" and ast.unparse(k.value) == "True" for k in node.keywords)
        return called(node) in motions and not trial

    def end(node):
        return node.end_lineno, node.end_col_offset

    nodes = list(ast.walk(ast.parse(code)))
    if any(isinstance(n, ast.Call) and called(n) == "goto" and
           any(k.arg == "contact" and ast.unparse(k.value) != "False" for k in n.keywords) for n in nodes):
        return False
    # An unjoined ticket needs a foreground turn with its live state and origin.
    barrier = max((end(n) for n in nodes if called(n) == "wait"), default=(0, 0))
    pending = set()
    for node in sorted((n for n in nodes if moves(n) and end(n) > barrier), key=end):
        arm = next((a.value for a in node.args if isinstance(a, ast.Constant) and a.value in ("left", "right")), None)
        if any(k.arg == "wait" and ast.unparse(k.value) != "True" for k in node.keywords):
            pending.add(arm)
        elif arm and called(node) == "goto":
            pending.discard(arm)  # A synchronous move joins the same arm's queue.
    if pending:
        return False
    last = max((end(node) for node in nodes if moves(node)), default=None)
    if last is None or any(called(node) in SEEN for node in nodes):
        return False
    return not any(
        called(node) == "print"
        or isinstance(node, ast.Expr) and not (moves(node.value) or called(node.value) == "wait")
        for node in nodes if isinstance(node, (ast.Call, ast.Expr)) and end(node) > last
    )


def disturbed(before, after, touched):
    """Whether an object moved that the hands had nothing to do with. One that is hidden tells nothing."""
    touched = touched | {held[0] for frame in (before, after) for held in frame.world.held.values()}
    return any(
        item["visible"] and other["visible"]
        and np.linalg.norm(np.subtract(item["center"], other["center"])) > MOVED_M
        for key, item in before.items.items()
        if key not in touched and (other := after.items.get(key))
    )


class Draft:
    def __init__(self, session, work, inputs):
        self.turn = session.turn + 1
        self.inputs = inputs
        self.source = f"round_{session.turn:03d}/lookahead"
        self.stop = StopToken(work.stop)
        self.events = session.events
        self.fragments = SimpleQueue()
        self.buffer = ""
        self.ready = False
        self.claimed = False
        self.scene = session.robot.live_scene
        self.frame = inputs.scene_frame
        self.touched = work.touched
        self.events.emit("request", turn=self.turn, kind="lookahead", source=self.source)
        self.future = session.producer.submit(
            self.generate, session.policy, session.directory / self.source, session.notify
        )

    def prefix(self, raw):
        # Each fragment is cumulative. Keep only the most recent prefix until
        # the previous turn's motion has returned and the consumer is attached.
        if self.stop.is_set():
            return
        if r"\n" not in raw[max(0, len(self.buffer) - 1) :]:
            return
        self.buffer = raw
        if self.ready:
            self.fragments.put(raw)
        else:
            code = complete_lines(raw)
            if code and code != getattr(self, "shown", ""):
                self.shown = code
                trace = current.get()
                if trace:
                    data = {"tool": "python", "arguments": {"code": code}}
                    trace.save(trace.write, "progress.json", pretty(data))

    def generate(self, policy, directory, notify):
        try:
            with archive(directory, notify, self.stop) as record:
                record.update(
                    phase="speculative",
                    turn=self.turn,
                    prompt_version=self.inputs.version,
                    pose_sample_ns=self.inputs.sampled_ns,
                    state_views=self.inputs.state_views,
                )
                answer = policy.decide(self.inputs, self.stop, self.prefix)
                record.update(tool=answer.name, arguments=answer.args, tool_calls=answer.calls)
                return answer
        finally:
            self.events.emit(
                "generation_end", turn=self.turn, source=self.source, cancelled=self.stop.is_set()
            )
            self.fragments.put(None)

    def discard(self, reason):
        if not self.claimed:
            self.claimed = True
            self.stop.revoked.set()
            self.events.emit("lookahead_discarded", turn=self.turn, source=self.source, reason=reason)

    def valid(self, session):
        if (
            self.stop.is_set()
            or session.turn != self.turn
            or self.inputs.version != session.task.prompts.version
        ):
            return False
        if self.scene is not session.robot.live_scene:
            return False
        return not self.frame or not disturbed(self.frame, self.scene.frame, self.touched)

    def consume(self, session, work):
        """Only the foreground turn can submit a prefix, including a buffered one."""
        if not self.valid(session):
            self.discard("context_changed")
            return None
        self.stop.parent = work.stop
        self.ready = True
        try:
            if not self.future.done():
                work.feed(self.buffer)
                while (raw := self.fragments.get()) is not None:
                    checkpoint(work.stop)
                    work.feed(raw)
            answer = self.future.result()
            checkpoint(work.stop)
        except (Paused, RuntimeError, ValueError, TimeoutError):
            if work.units:
                self.adopt()
                raise
            if work.stop.is_set():
                self.discard("cancelled")
                raise
            self.discard("generation_error")
            return None
        usable = answer.name in ("python", "skill", "batch") or answer.args.get("status") == "done"
        if not work.units and not (usable and self.valid(session)):
            self.discard("invalid_or_stale")
            return None
        self.adopt()
        return answer

    def adopt(self):
        self.claimed = True
        self.events.emit("lookahead_used", turn=self.turn, source=self.source)


def start_draft(work):
    s = work.s
    row = work.ledger.rows[work.ledger.index]
    motions = s.robot.api.motions()
    given = "、".join(ast.unparse(n) for n in ast.walk(ast.parse(work.ledger.code)) if called(n) in motions)
    latest = work.ledger.observation(
        message(
            "tool",
            f"[In flight] {row['id']} 执行中。已提交的代码包含 {given}，结果未确认。只准备后续动作，避免重复。"
            "当前位姿与图片采于运动期间。",
        )
    )
    try:
        inputs = s.context.build(
            latest,
            s.history.summary(),
            turn=s.turn + 1,
            variables=s.variables,
            selected=s.next_views,
            in_flight=True,
        )
    except (ValueError, RuntimeError) as exc:
        s.log(f"提前请求未启动 · {exc}")
        return
    # Slow perception can outlast the motion. Then use the completed feedback.
    with work.changed:
        if work.running() and not work.stop.is_set():
            s.draft = Draft(s, work, inputs)
