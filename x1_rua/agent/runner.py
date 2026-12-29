"""Turn boundaries, policy decisions and task feedback."""

from time import monotonic_ns

from ..l0.device import Paused, checkpoint
from ..model import message
from ..stream import Dropped
from .executor import Turn
from .lookahead import start_draft
from .native import NativeBatch
from .types import RunResult


class Runner:
    def run(self, session, limit):
        try:
            with session.open() as s:
                for turn in range(1, limit + 1):
                    s.turn = turn
                    checkpoint(s.cancel)
                    s.log(f"第 {turn} 轮 · 模型决策")
                    if turn > 1:
                        s.task.prompts.reload()
                    s.history.compression_prompt = s.task.prompts.compression
                    result = self.step(s, allow_ahead=turn < limit and s.policy.lookahead)
                    if result:
                        return result
                    if s.failures >= 3:
                        return RunResult(
                            "failure_limit", "连续三轮未能完成执行，停止本次任务", turns=s.turn
                        )
                return RunResult("limit", "已达到任务轮数，未确认完成", turns=s.turn)
        except Paused:
            return RunResult("cancelled", "已暂停", turns=session.turn)

    def step(self, s, *, allow_ahead):
        draft, s.draft = s.draft, None
        source = f"round_{s.turn:03d}"
        with s.archive_turn(source) as record:
            with Turn(s, record) as work:
                s.collect_motion()
                batch = NativeBatch(work)
                latest = self.latest(s, work.reasons)
                if draft and (work.texts or work.reasons or s.context.skill_files or s.pending_motion):
                    draft.discard("interrupted")
                    draft = None
                try:
                    s.hear(work.texts)
                    answer = None
                    if draft:
                        record["source"] = draft.source
                        inputs = draft.inputs
                        record.update(
                            prompt_version=inputs.version,
                            pose_sample_ns=inputs.sampled_ns,
                            state_views=inputs.state_views, view_stamps=inputs.view_stamps,
                        )
                        try:
                            answer = draft.consume(s, work)
                        finally:
                            if answer is not None or work.units:
                                s.preview(inputs)
                                record["in_flight"] = True
                                if s.conversation:
                                    # An adopted draft counts for the budget. Its input is already frozen.
                                    s.conversation.budget(inputs.request, inputs.tools,
                                                          s.context.compress, s.log, cancel=work.stop)
                    if answer is None:
                        record.pop("source", None)
                        if s.pending_motion:
                            record["in_flight"] = True
                        inputs = s.context.build(
                            latest,
                            s.history.summary(),
                            turn=s.turn,
                            variables=s.variables,
                            selected=s.next_views, cancel=work.stop,
                        )
                        s.preview(inputs)
                        s.context.skill_files.clear()
                        # Handbooks are in this foreground request. A draft cannot unlock tools.
                        if methods := s.robot.api.activate(s.task.prompts.active_skills):
                            s.kernel.expose(methods)
                        s.events.emit("request", turn=s.turn, kind="main", source=source)
                        record.update(
                            prompt_version=inputs.version,
                            pose_sample_ns=inputs.sampled_ns,
                            state_views=inputs.state_views, view_stamps=inputs.view_stamps,
                        )
                        try:
                            answer = s.policy.decide(inputs, work.stop, batch)
                        finally:
                            s.events.emit(
                                "generation_end",
                                turn=s.turn,
                                source=source,
                                cancelled=work.stop.is_set(),
                            )
                except (Paused, Dropped) as exc:
                    batch.interrupted(work.reason or str(exc) or "本轮已停止")
                    checkpoint(s.cancel)
                    dropped = isinstance(exc, Dropped)
                    cell = work.broken_off(str(exc)) if dropped else work.cancelled_result()
                    record.update(tool="batch" if len(batch.calls) > 1 else "python",
                                  arguments={"code": work.ledger.code}, generation_cancelled=True)
                    s.events.emit("generation_cancelled", turn=s.turn, reason=work.failure)
                else:
                    checkpoint(s.cancel)
                    # Only an adopted request consumes a loss event, never a discarded draft.
                    s.context.last_lost = inputs.lost_targets
                    record.update(tool=answer.name, arguments=answer.args, content=answer.content)
                    s.events.emit(
                        "decision", turn=s.turn, tool=answer.name, speculative="source" in record,
                        source=record.get("source", source), version_id=inputs.version[:12],
                    )
                    if not answer.calls:
                        batch.interrupted("工具流无效")
                        if work.units:
                            cell = work.broken_off("工具流无效，已执行部分禁止重放")
                        else:
                            reason = answer.error or "未收到完整工具调用"
                            s.next_views = None
                            record.update(status="invalid_call", feedback=f"{reason}，余下调用未执行")
                            s.log(record["feedback"])
                            s.history.append(s.turn, message("user", s.task.prompts.retry))
                            s.failures += 1
                            return None
                    else:
                        if work.units and (len(batch.calls) >= len(answer.calls)
                                           or answer.calls[len(batch.calls)]["name"] != "python"):
                            raise RuntimeError("工具流无效，已有执行记录，禁止重放")
                        batch.complete(answer.calls, start_draft if allow_ahead else None)
                        if batch.finish:
                            work.join_motion()
                        work.seal()
                        cell = work.cell
            if s.draft and (cell.error or s.robot.vision.pictures):
                s.draft.discard(work.failure or "unverified")
                s.draft = None
            if work.reason and work.started is None:
                with s.changed:
                    s.reasons[:0] = [*work.reasons, work.reason]
                return None
            if cell.error:
                s.next_views = None
                record["next_views"] = None
            if not work.reason:
                s.failures = s.failures + 1 if cell.error or batch.failure else 0
            if batch.failure:
                record["status"] = "invalid_call"
            if batch.notes:
                record["feedback"] = "\n".join(batch.notes)
            if work.ledger.code or cell.error:
                s.ledger = work.ledger
                s.log(work.ledger.code)
                decision = self.feedback(s, work.ledger.code, cell, record, motion_returned=work.motion_returned)
                if decision:
                    return decision
                python = [c for c in batch.calls if c["name"] == "python" and c["status"] != "skipped"]
                if len(python) == 1:
                    python[0]["feedback"] = record["feedback"]
            if batch.finish and not cell.error:
                result = self.finish(s, batch.finish["arguments"], record)
                if result:
                    batch.finish.update(status="completed", feedback=result.summary)
                    return result
                batch.finish.update(status="interrupted", feedback=record.get("feedback", "收到新指令"))
            return None

    def latest(self, s, reasons):
        """The last observation, and what interrupted the task since."""
        latest = s.history.latest
        if s.ledger and latest and latest.get("code"):
            latest = s.ledger.observation(latest)
        if not reasons:
            return latest
        note = "\n".join(dict.fromkeys(reasons))
        if latest is None:
            return {**message("tool", note), "notice": note}
        if s.task.skilled:
            return {**latest, "notice": note}
        feedback, *pictures = latest["content"]
        return {**latest, "content": [{**feedback, "text": feedback["text"] + "\n" + note}, *pictures]}

    def finish(self, s, args, record):
        """Confirm completion after draining the turn and checking the task."""
        status, summary = args["status"], args["summary"]
        if status != "done":
            s.log("模型结束 · " + summary)
            return RunResult(status, "任务未完成 · " + summary, turns=s.turn)
        reason = s.task.close(summary)
        if reason:
            s.log(reason)
            record["feedback"] = reason
            s.history.append(s.turn, message("tool", reason))
            return None
        if s.inbox.texts or s.reasons:
            return None  # said while this was checked
        s.log("模型结束 · " + summary)
        return RunResult("task", summary, *s.task.evaluate(), turns=s.turn)

    def feedback(self, s, code, cell, record, *, motion_returned):
        robot = s.robot
        result = cell.output or ""
        if len(result) > 16000:
            result = result[:8000] + "\n[输出过长，完整内容见执行记录]\n" + result[-8000:]
        refresh_views = any(c.get("error", "").startswith("Blocked:") for c in cell.calls)
        if refresh_views:
            robot.vision.pictures.clear()
            robot.vision.supplements.clear()
            try:
                robot.vision.look("all")
            except ValueError as exc:
                result += f"\n动作后画面不可用 · {exc}"
        if robot.notices:
            result += "\n[动作提示]\n" + "\n".join(robot.notices)
            robot.notices.clear()
        # A motion can finish before Python fails to store its return value.
        # Sample after draining the queue, independently of earlier print output.
        if refresh_views or (cell.error and motion_returned):
            try:
                measured = robot.state()
                if s.task.skilled:
                    record["post_motion_ns"] = monotonic_ns()
                    record["post_motion"] = {arm: str(status) for arm, status in measured.arms.items()}
                result += "\n[异常后双臂实测]\n" + str(measured)
            except (ValueError, RuntimeError) as exc:
                result += f"\n异常后双臂状态不可用 · {exc}"
        diagnostic = None
        if cell.error:
            diagnostic = cell.error.rstrip().rsplit("\n", 1)[-1][-1000:]
            result += "\n" + diagnostic
            s.log(cell.error[-600:])
        else:
            extra, decision = s.task.assess(cell.output or "", robot, s.turn)
            if decision:
                return decision
            if extra:
                result += "\n" + extra
            if cell.output.strip():
                s.log("Python · " + cell.output.strip()[:400])
        checkpoint(s.cancel)
        attachments = robot.vision.pictures
        if hasattr(s.device.cameras, "decision_frame"):
            # Plain camera views come from the next state. Retain explicit overlays/crops.
            attachments = robot.vision.supplements
            if not attachments:
                result = result.replace("[picture attached:", "[look 请求，当前相机见 State ·")
        response = message("tool", result or s.task.prompts.no_output, attachments[-3:])
        record["feedback"] = response["content"][0]["text"]
        s.history.append(
            s.turn,
            response,
            code=code,
            calls=cell.calls,
            readings=robot.readings,
            error=diagnostic,
        )
        return None
