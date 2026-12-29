"""Only validated, complete native calls cross the model boundary."""

import ast
from dataclasses import dataclass

from ..l0.device import checkpoint
from ..model import parse_calls
from ..stream import has_action_text


@dataclass(frozen=True)
class Decision:
    name: str | None
    args: dict
    error: str = ""
    calls: tuple = ()
    content: str = ""


def acknowledgement_only(code):
    """A literal acknowledgement cannot carry out an action shown in prose."""
    try:
        body = ast.parse(code).body
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return False
    for node in body:
        if isinstance(node, ast.Pass):
            continue
        if not isinstance(node, ast.Expr):
            return False
        expr = node.value
        if isinstance(expr, ast.Constant):
            continue
        if not (
            isinstance(expr, ast.Call)
            and isinstance(expr.func, ast.Name)
            and expr.func.id == "print"
            and not expr.keywords
            and all(isinstance(arg, ast.Constant) for arg in expr.args)
        ):
            return False
    return True


class Policy:
    def __init__(self, model, *, legacy_log=None):
        self.model = model
        self.legacy_log = legacy_log
        self.lookahead = legacy_log is None and getattr(model, "lookahead", False) is True
        self.compress = getattr(model, "compress", None)

    def decide(self, inputs, cancel, on_prefix=None):
        checkpoint(cancel)
        if self.legacy_log is not None:
            reply = self.model.generate(inputs.request, cancel, self.legacy_log, inputs.tools)
        else:
            reply = self.model.generate(inputs.request, cancel, tools=inputs.tools, on_prefix=on_prefix)
        checkpoint(cancel)
        calls = parse_calls(reply)
        text = (reply.get("content") or "") if isinstance(reply, dict) else ""
        if not calls:
            return Decision(None, {}, content=text)
        if has_action_text(text):
            for call in calls:
                name, args = call["name"], call["arguments"]
                if name == "finish" and args["status"] in ("done", "keep_partial"):
                    return Decision(None, {}, f"正文包含未提交的动作，{args['status']} 会终止整个任务")
                if name == "python" and acknowledgement_only(args["code"]):
                    return Decision(None, {}, "动作仅出现在正文，Python 参数中没有对应操作")
        first = calls[0]
        name, args = (first["name"], first["arguments"]) if len(calls) == 1 else ("batch", {})
        return Decision(name, args, calls=tuple(calls), content=text)
