"""One ledger and one revocable generation per decision turn."""

from threading import Event
from time import monotonic

from rua_harness.kernel.host import CallFailed, Stop

from .action import current, finding
from .agent.scene_log import record_scene


class Ledger:
    """Index top-level statements separately from actual calls (loops, branches)."""

    def __init__(self, robot, turn):
        self.robot, self.turn, self.code = robot, turn, ""
        self.elapsed = None
        self.index = None
        self.calls = []
        self.started = monotonic()
        self.rows = []

    def dispatch(self, name, args, kwargs, *, line=None):
        op = args[1] if name == "scene" and len(args) > 1 else ""
        record = {
            "id": f"T{self.turn}.A{len(self.calls) + 1}",
            "turn": self.turn,
            "statement": self.index,
            "statement_id": self.rows[self.index]["id"] if self.index is not None else None,
            "name": f"{name}.{op}" if op else name,
            "status": "RUNNING",
        }
        self.calls.append(record)
        if line is not None:
            record["line"] = line
        if name in ("goto", "gripper", "grasp", "bind", "place", "pour", "shake"):
            record["arm"] = kwargs.get("arm") or next((a for a in args if isinstance(a, str)
                                                       and a in ("left", "right")), None)
        token = current.set(record)
        fields = {
            "turn": self.turn,
            "rpc": record["id"],
            "statement": record["statement_id"],
            "line": line,
            "tool": record["name"] if name in self.robot.api else "unknown",
        }
        self.robot.emit("rpc", **fields, status="RUNNING")
        try:
            value = self.robot.dispatch(name, args, kwargs)
        except (CallFailed, Stop) as exc:
            record["status"] = (
                "INTERRUPTED" if isinstance(exc, Stop) or exc.kind == "Blocked" else "FAILED"
            )
            record["reason"] = str(exc)
            record["kind"] = getattr(exc, "kind", "stop")
            if name == "scene":
                record_scene(record, fields, self.robot, args, kwargs)
            self.robot.emit(
                "rpc", **fields, status=record["status"], reason=record["kind"],
                receipt={"kind": record["kind"], "reason": record["reason"]},
            )
            raise
        finally:
            current.reset(token)
        if isinstance(value, dict) and (value.get("submitted") or "find_ticket" in value):
            record["submitted"] = True
            if "ticket" in value:
                record["ticket"] = value["ticket"]
            if "find_ticket" in value:
                record["find_ticket"] = value["find_ticket"]
        elif name in ("find", "find_result") and isinstance(value, dict):
            record["finding"] = finding(value)
        if (value.get("dry_run") if isinstance(value, dict) else getattr(value, "dry_run", None)) is True:
            record["dry_run"] = True
        record["status"] = "COMPLETED"
        if name == "scene":
            record_scene(record, fields, self.robot, args, kwargs, value)
        record.pop("result", None)
        if name == "things" and isinstance(value, list):
            labels = [
                f"{item['id']} {item['label']}" if item.get("id") else item.get("label", "")
                for item in value if isinstance(item, dict)
            ]
            summary = f"{len(value)} 个跟踪对象" + (f"：{'、'.join(labels)}" if labels else "")
            record["result"] = summary[:480]
        if name in (
            "gripper",
            "task.shake",
            "task.tilt",
            "task.prepare_shake",
            "task.join",
            "task.parallel",
            "task.pour",
            "bind",
        ):
            record["result"] = str(value)[:480]
        if name == "scene" and op == "pair":
            record["result"] = str(value)[:260]
        if name == "scene" and op == "execute":
            record["result"] = f"实测误差 {value['err_mm']:.1f} mm / {value['err_deg']:.1f}°"
        if name in ("goto", "grasp", "place", "pour", "shake") and isinstance(value, dict):
            record["result"] = str(value)[:1000]
        elif name == "goto":
            record["result"] = (
                f"试算 reached={value.reached}"
                if value.dry_run
                else f"实测误差 {value.err_mm:.1f} mm / {value.err_deg:.1f}°"
            )
        receipt = {k: record[k] for k in ("arm", "result", "finding", "ticket", "find_ticket", "submitted")
                   if k in record}
        self.robot.emit("rpc", **fields, status="COMPLETED", receipt=receipt)
        return value

    @staticmethod
    def settle(calls, outcomes):
        """Only a settled ticket can prove that its queued command was skipped."""
        changed = False
        for call in calls:
            if "ticket" not in call or not call.get("submitted"):
                continue
            outcome = outcomes.get(call["ticket"])
            if outcome is None:
                call["status"] = "SUBMITTED"
                call.pop("result", None)
                continue
            changed = True
            del call["submitted"]
            if call.get("queued_only"):
                call.update(status="SKIPPED", reason="前序动作未完成，未开始执行")
                call.pop("result", None)
                continue
            call["status"] = "INTERRUPTED" if call.pop("interrupted", False) else outcome["status"].upper()
            if outcome.get("reason"):
                call["reason"] = outcome["reason"]
            call["result"] = str(outcome)[:1000]
        return changed

    def finish(self, cell, outcomes=None, findings=None):
        self.settle(self.calls, outcomes or {})
        for call in self.calls:
            if findings and call.get("find_ticket") in findings:
                call.pop("submitted", None)
                call["finding"] = finding(findings[call["find_ticket"]])
            if call.get("queued_only") and "ticket" not in call:
                call.update(status="SKIPPED", reason="前序动作未完成，未开始执行")
                call.pop("result", None)
        self.elapsed = monotonic() - self.started
        cancelled = cell.stopped or any(row["status"] == "INTERRUPTED" for row in self.rows)
        for row in self.rows:
            if row["status"] == "QUEUED":
                row["status"] = "CANCELLED" if cancelled else "SKIPPED"
            if row["status"] == "RUNNING":
                row["status"] = (
                    "INTERRUPTED"
                    if cell.stopped or cell.restarted
                    else "FAILED"
                    if cell.error
                    else "COMPLETED"
                )

        self.robot.emit("statements", turn=self.turn, rows=[row["status"] for row in self.rows])

    def text(self):
        elapsed = self.elapsed if self.elapsed is not None else monotonic() - self.started
        lines = [f"[Execution State] T{self.turn} +{elapsed:.2f}s · 顶层语句与实际调用"]
        for row in self.rows[:60]:
            intent = " · " + row["intent"] if row.get("intent") else ""
            lines.append(f"{row['id']} L{row['line']} {row['status']}{intent}")
        if len(self.rows) > 60:
            lines.append("另有语句，详见执行记录")
        for call in self.calls[-20:]:
            owner = "" if not call["statement_id"] else f" · {call['statement_id']}"
            lines.append(f"{call['id']} {call['name']} {call['status']}{owner} {call.get('result', '')}")
        return "\n".join(lines)

    def observation(self, latest):
        return {**latest, "code": self.code, "execution": self.text(), "turn": self.turn}


class StopToken:
    def __init__(self, parent):
        self.parent, self.revoked = parent, Event()

    def wait(self, seconds):
        until = monotonic() + seconds
        while not self.is_set():
            remaining = until - monotonic()
            if remaining <= 0:
                return False
            self.revoked.wait(min(0.02, remaining))
        return True

    def is_set(self):
        return self.parent.is_set() or self.revoked.is_set()
