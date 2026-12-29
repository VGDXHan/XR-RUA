"""Ordered native calls for one adopted decision. Speculative producers never own a batch."""

from ..config import CAMS
from ..model import parse_call
from ..skills import file_parts
from ..view_selection import select_views
from .monitor import Monitor


class NativeBatch:
    def __init__(self, work):
        self.work = work
        self.s = work.s
        self.calls = work.record["tool_calls"] = []
        self.names = {item["function"]["name"] for item in self.s.task.prompts.tools}
        self.failure = ""
        self.finish = None
        self.pending = None
        self.fragments = {}
        self.notes = []
        self.output_offset = 0

    def __call__(self, raw):
        """Compatibility with producers that only stream Python."""
        self.work.feed(raw)

    def advance(self, fragments):
        """Wait for contiguous indices. A later call may arrive before an earlier one."""
        self.fragments = fragments
        while not self.failure and not self.work.stop.is_set():
            index = len(self.calls)
            part = fragments.get(index)
            if (
                not part
                or part["type"] != "function"
                or not isinstance(part["id"], str)
                or not part["id"].strip()
            ):
                return
            if any(row["id"] == part["id"] for row in self.calls):
                return
            name = part["function"]["name"]
            # Only a complete, adopted response may end the task.
            if name not in self.names or name == "finish":
                return
            if name == "python":
                self.pending = part["id"]
                self.work.feed(part["function"]["arguments"])
                # Keep the final tail pending until the response is confirmed.
                following = fragments.get(index + 1)
                if (
                    not following
                    or following["type"] != "function"
                    or not following["id"]
                    or following["id"] == part["id"]
                    or following["function"]["name"] not in self.names
                ):
                    return
            valid, args = parse_call(part)
            if not valid:
                return
            self.execute({"id": part["id"], "name": name, "arguments": args})
            self.work.progress()

    def interrupted(self, reason):
        """A partial Python prefix may already have run. Account for known later calls too."""
        if self.work.prefix:
            self.calls.append(
                {
                    "id": self.pending,
                    "name": "python",
                    "arguments": {"code": self.work.prefix},
                    "status": "interrupted",
                    "feedback": reason,
                }
            )
        for index in sorted(self.fragments):
            if index < len(self.calls):
                continue
            part = self.fragments[index]
            name, args = parse_call(part)
            if name:
                self.calls.append(
                    {"id": part["id"], "name": name, "arguments": args, "status": "skipped", "feedback": ""}
                )

    def complete(self, calls, speculate):
        for index, call in enumerate(calls):
            if index < len(self.calls):
                if any(self.calls[index][key] != value for key, value in call.items()):
                    raise RuntimeError("已执行的流式调用发生变化，禁止重放")
                continue
            self.execute(call, speculate if len(calls) == 1 else None, last=index == len(calls) - 1)
            if index + 1 < len(calls):
                self.work.progress()

    def execute(self, call, speculate=None, *, last=False):
        w, s = self.work, self.s
        name, args = call["name"], call["arguments"]
        row = {**call, "status": "skipped", "feedback": ""}
        self.calls.append(row)
        if self.failure or w.stop.is_set() or w.cell.error:
            return
        if name not in self.names:
            self.fail(row, "本任务没有开放该工具或参数")
        elif s.task.skilled and "views" in args and any(v not in CAMS for v in args["views"]):
            self.fail(row, "工位只支持相机视角 " + "、".join(CAMS))
        elif name == "finish":
            self.finish = row  # Confirm only after all execution feedback is known.
        elif name == "python":
            self.pending = None
            s.next_views = select_views(args["views"]) if "views" in args else None
            w.record["next_views"] = s.next_views
            first = len(w.ledger.rows) - len(w.units)
            # Publish the complete source before the final statement can block.
            row["status"] = "executing"
            w.progress()
            row["status"] = "interrupted"
            if args.get("monitor"):
                try:
                    w.monitor = Monitor(s, len(self.calls), args["monitor"])
                except (ValueError, RuntimeError) as exc:
                    s.reasons.append(f"无法启动监测，本次代码未执行：{exc}")
                    self.fail(row, str(exc))
                    return
            try:
                cell = w.finish(args["code"], None if w.monitor else speculate, last=last)
            finally:
                if w.monitor:
                    w.monitor.release()
                    w.monitor = None
            row["statements"] = [r["id"] for r in w.ledger.rows[first:]]
            row["feedback"] = cell.output[self.output_offset :]
            self.output_offset = len(cell.output)
            if cell.error:
                row["feedback"] += "\n" + cell.error.strip().splitlines()[-1]
                row["status"] = "interrupted" if w.reason else "tool_error"
            else:
                row["status"] = "completed"
        elif name == "skill":
            try:
                text = self.skill(args, row)
            except ValueError as exc:
                self.fail(row, str(exc))
                return
            row.update(status="completed", feedback=text)
            self.notes.append(text)
            s.log(text)

    def fail(self, row, reason):
        row.update(status="invalid_call", feedback=reason)
        self.failure = reason
        self.notes.append(reason)
        self.s.log(reason)

    def skill(self, args, row):
        s = self.s
        prompts = s.task.prompts
        names, files = args.get("names"), args.get("files")
        books = dict(prompts.disclosed)
        new_active = prompts.active_skills
        if names:
            missing = [item for item in names if item not in prompts.catalog]
            if missing:
                raise ValueError(f"目录中没有 {'、'.join(missing)}，本次未读取。请用 Skill 目录中的名称。")
            new_active = tuple(dict.fromkeys((*prompts.active_skills, *names)))
            for item in names:
                books[item] = prompts.catalog[item]
        parts = file_parts(files, books.values(), row.setdefault("sources", [])) if files else None
        notes = []
        if names:
            prompts.active_skills = new_active
            prompts.disclosed = books
            s.conversation.skills = new_active
            s.events.emit("skill", turn=s.turn, names=names, active=new_active)
            notes.append("已读 Skill · " + "、".join(new_active))
        if files:
            s.context.skill_files.extend(parts)
            notes.append("参考文件仅随下一轮提供：" + "、".join(files))
        return "\n".join(notes)
