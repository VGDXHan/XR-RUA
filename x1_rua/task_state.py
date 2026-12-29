"""Read-only preview of the dynamic inputs for one decision. No image data is stored."""

import json
import os
import tempfile
from pathlib import Path

from .config import CAMS, ROOT

STATE_FILE = ROOT / "logs" / "task-state.json"


def decision_snapshot(session, turn, block, request, cameras, latest=None):
    """Use the actual request before inference, not a reconstruction from the execution log."""
    observation = None
    if latest:
        observation = {
            "turn": latest.get("turn", turn - 1),
            "kind": "tool" if latest["role"] == "tool" else "retry",
            "feedback": latest["content"][0]["text"],
            "images": sum(item["type"] == "image_url" for item in latest["content"]),
        }
        if latest.get("code"):
            observation["code"] = latest["code"]
        if latest.get("execution"):
            observation["execution"] = latest["execution"]
    content = request[1]["content"]
    if any("[Robot Declarations]" in part.get("text", "") for part in content):
        block = "".join(part.get("text", "") for part in content[1:]).strip()
        observation = None
    return {
        "session": session,
        "phase": "running",
        "turn": turn,
        "block": block,
        "initial": content[0]["text"],
        "user": "".join(part["text"] for part in content if part["type"] == "text"),
        "initialImages": list(cameras),
        "observation": observation,
    }


def publish(path, snapshot, log):
    """Replace one local snapshot. The robot never reads instructions back from this file."""
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            try:
                stream.write(json.dumps({**snapshot, "pid": os.getpid()}).encode())
                stream.flush()
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
    except OSError as exc:
        log(f"任务状态预览未更新 · {exc}")


def read_preview():
    path = STATE_FILE
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("任务状态路径无效")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        initial = "[Instruction]\n{本次任务指令}"
        block = "[Observations]\n等待会话观测"
        return {
            "session": None,
            "turn": 0,
            "phase": "idle",
            "block": block,
            "initial": initial,
            "user": initial + "\n\n" + block,
            "initialImages": list(CAMS),
            "observation": None,
        }
    if not isinstance(data, dict) or not isinstance(data.get("pid"), int):
        raise TypeError("任务状态快照无效")
    pid = data.pop("pid")
    # Legacy snapshots included the model reply. Keep only feedback in the editor.
    if isinstance(data.get("previous"), dict):
        data["previous"].pop("answer", None)
    if data.get("phase") == "running" and not Path(f"/proc/{pid}").is_dir():
        data["phase"] = "interrupted"
    return data
