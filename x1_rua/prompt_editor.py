"""Loopback-only editor for the same prompt files that the runtime reads."""

import hashlib
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from . import prompts, skills
from .task_state import read_preview
from .tasks.catalog import COCKTAIL, TASKS

PORT = 8765
_MAX_BYTES = 256 * 1024
_WRITE_LOCK = Lock()
# Display metadata stays out of model messages. The system text and tool schema
# travel separately on every decision, while feedback is added only on a trigger.
DOCUMENTS = {
    **{
        path: ("实机提示词", Path(path).stem, "每轮作为系统提示词发送。")
        for path in prompts.STATION_FILES
    },
    "tools.json": ("工具定义", "工具参数说明", "每轮随工具定义发送。skill 仅在工位任务中提供。"),
    "runtime/monitor.txt": ("运行反馈", "动作监测", "由主模型按次指定监测条件。"),
    "runtime/restore.txt": ("运行反馈", "会话目标复核", "恢复会话时只读核对现场。"),
    "runtime/x1.txt": ("运行反馈", "X1 坐标与单位", "当前工位每轮在 Robot Declarations 中发送。"),
    "runtime/retry.txt": (
        "运行反馈",
        "调用不完整",
        "模型未返回可解析的工具调用或缺少有效的 Python 代码时，跳过执行并提示重试。",
    ),
    "runtime/identify.txt": (
        "运行反馈",
        "按编号辨认物体",
        "find 首次查找或跟丢后重找时发送，同批候选一次辨认。后接参考图、现场图和编号图。",
    ),
    "runtime/holding.txt": ("运行反馈", "持物异常", "持物等待期间发生异常时发送，只读分析。"),
    "compression/conversation.md": ("历史压缩", "会话压缩", "达到输入预算的 80% 时在后台压缩较早的会话记录。"),
    "runtime/no_output.txt": (
        "运行反馈",
        "没有输出",
        "Python 执行后没有文字输出时，作为最新观测的文字。保留本次附图。",
    ),
}
if prompts.HISTORY_COMPRESSION:
    DOCUMENTS["compression/system.md"] = ("历史压缩", "历史压缩", "仅在后台压缩历史记录时使用。")


def _path(name):
    """A file of prompts/, or one of skills/ beside it."""
    root = skills.DIRECTORY.parent if name.startswith("skills/") else prompts.DIRECTORY
    path = root / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"请检查 {name} 是否为项目内的普通文件")
    return path


def resident_files(spec):
    return prompts.STATION_FILES


def documents_for(spec):
    docs = dict(DOCUMENTS)
    docs["common/rap.md"] = ("工位提示词", "通用决策规则", "每轮发送。")
    docs[prompts.STATION_TOOLS] = ("工位提示词", "机器人工具手册", "常驻接口及技能目录。")
    for book in skills.catalog().values():
        key = book.folder.name
        docs[f"skills/{key}/SKILL.md"] = ("技能手册", f"{key} · {book.name}", "按需读取，同会话复用。")
    return docs


def document(name, spec=COCKTAIL):
    section, title, usage = documents_for(spec)[name]
    live = name in resident_files(spec)
    raw = _path(name).read_bytes()
    text = raw.decode("utf-8-sig").replace("\r\n", "\n").removesuffix("\n")
    return {
        "path": name,
        "section": section,
        "title": title,
        "live": live,
        "page": "resident" if live or name == "tools.json" else "conditional",
        "usage": usage,
        "appendix": prompts.skill_directory(skills.catalog()) if name == prompts.STATION_TOOLS else "",
        "text": text,
        "version": hashlib.sha256(raw).hexdigest(),
    }


def save(data, spec=COCKTAIL):
    if not isinstance(data, dict) or not all(
        isinstance(data.get(k), str) for k in ("path", "version", "text")
    ):
        raise ValueError("需要文件名、版本和正文")
    name, text = data["path"], data["text"]
    if name not in documents_for(spec):
        raise ValueError("只能编辑目录中的提示词")
    if not text.strip() or "\0" in text:
        raise ValueError("提示词不能为空或含空字符")
    if name == "tools.json":
        prompts.tool_descriptions(text)
    if name.startswith("skills/"):
        skills.parse(text, _path(name).parent)
    # Serialize browser writers and check the disk version again just before replacement.
    # A same-directory rename keeps partial writes out of in-flight decision snapshots.
    with _WRITE_LOCK:
        path = _path(name)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temp = Path(f.name)
        try:
            temp.write_text(text + "\n", encoding="utf-8")
            temp.chmod(path.stat().st_mode & 0o777)
            current = document(name, spec)
            if current["version"] != data["version"]:
                return 409, {"error": "磁盘版本已更新，草稿已保留", "document": current}
            os.replace(temp, path)
            return 200, {"document": document(name, spec)}
        finally:
            temp.unlink(missing_ok=True)


class Editor(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Do not log editor requests or document contents.

    def _send(self, status, data, *, html=False, cache=False):
        body = data if html else json.dumps(data, ensure_ascii=False).encode()
        tag = '"' + hashlib.sha256(body).hexdigest() + '"' if cache else None
        if tag and self.headers.get("If-None-Match") == tag:
            status, body = 304, b""
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Cache-Control", "no-cache" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'none'; connect-src 'self'; "
            "script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'",
        )
        if tag:
            self.send_header("ETag", tag)
        if status != 304:
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _local(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return host in (f"127.0.0.1:{port}", f"localhost:{port}") and self.headers.get("Origin") in (
            None,
            "http://" + host,
        )

    def _spec(self):
        url = urlsplit(self.path)
        if url.path == "/api/prompts":
            name = parse_qs(url.query).get("task", ["cocktail"])[0]
            return TASKS.get(name)
        return None

    def do_GET(self):
        if not self._local():
            return self._send(403, {"error": "仅支持本机访问"})
        try:
            if urlsplit(self.path).path in ("/", "/index.html", "/conditional"):
                return self._send(200, _path("index.html").read_bytes(), html=True)
            if self.path == "/api/task-state":
                return self._send(200, read_preview(), cache=True)
            if spec := self._spec():
                return self._send(200, {
                    "tasks": {name: item.title for name, item in TASKS.items()},
                    "documents": [document(k, spec) for k in documents_for(spec)],
                }, cache=True)
            self._send(404, {"error": "页面不存在"})
        except (OSError, TypeError, ValueError) as exc:
            self._send(422, {"error": str(exc)})

    def do_PUT(self):
        if not self._local() or self.headers.get("X-RUA-Editor") != "1":
            return self._send(403, {"error": "请从本机编辑器保存"})
        spec = self._spec()
        if spec is None:
            return self._send(404, {"error": "接口不存在"})
        if self.headers.get_content_type() != "application/json":
            return self._send(415, {"error": "仅接受 JSON"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= _MAX_BYTES:
                return self._send(413, {"error": "请保持提示词简短，单次请求上限为 256 KiB"})
            self._send(*save(json.loads(self.rfile.read(size)), spec))
        except (ValueError, OSError, RecursionError) as exc:
            self._send(422, {"error": str(exc)})


def serve():
    with ThreadingHTTPServer(("127.0.0.1", PORT), Editor) as server:
        print(f"X1 RUA 提示词编辑器  http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
