"""Loopback editor and turn-boundary reload. Uses only temporary prompt files."""

import json
import shutil
import tempfile
import unittest
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from x1_rua import prompts, skills
from x1_rua.prompt_editor import Editor


class EditorTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = shutil.copytree(prompts.DIRECTORY, Path(temp) / "prompts")
        self.enterContext(patch.object(prompts, "DIRECTORY", self.root))
        self.enterContext(patch.object(skills, "DIRECTORY", shutil.copytree(skills.DIRECTORY, Path(temp) / "skills")))
        self.state_file = Path(temp) / "task-state.json"
        self.enterContext(patch("x1_rua.task_state.STATE_FILE", self.state_file))
        self.server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Editor))
        worker = Thread(target=self.server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(worker.join, 1)
        self.addCleanup(self.server.shutdown)
        self.docs, self.tag = self.get_docs()

    def request(self, method="GET", path="/api/prompts", data=None, **headers):
        conn = HTTPConnection(*self.server.server_address, timeout=3)
        try:
            if data is not None:
                headers.update({"Content-Type": "application/json", "X-RUA-Editor": "1"})
            conn.request(method, path, json.dumps(data) if data else None, headers)
            response = conn.getresponse()
            body = response.read()
            if body and response.headers.get_content_type() == "application/json":
                body = json.loads(body)
            return response.status, body, response.headers.get("ETag")
        finally:
            conn.close()

    def get_docs(self):
        code, body, tag = self.request()
        self.assertEqual(code, 200)
        return {d["path"]: d for d in body["documents"]}, tag

    def test_overview_matches_runtime_and_external_edits(self):
        for path in ("/", "/conditional"):
            code, html, _ = self.request(path=path)
            self.assertEqual(code, 200)
            self.assertIn(b"<!doctype html>", html)
        self.assertFalse(any(p.startswith(("offline/", "compression/system.md")) for p in self.docs))
        live = [part.strip() for d in self.docs.values() if d["live"] for part in (d["text"], d["appendix"]) if part]
        self.assertEqual("\n\n".join(live), prompts.Prompts(station=True).system)
        self.assertEqual(self.request(**{"If-None-Match": self.tag})[0], 304)
        path = "common/rap.md"
        (self.root / path).write_text("文件已更新\n")
        docs, tag = self.get_docs()
        self.assertNotEqual(tag, self.tag)
        self.assertEqual(docs[path]["text"], "文件已更新")
        code, data, _ = self.request("PUT", data={**self.docs[path], "text": "旧页面的修改"})
        self.assertEqual(code, 409)
        self.assertEqual(data["document"], docs[path])
        self.assertEqual(prompts.read(path), "文件已更新")

    def test_pages_follow_the_actual_model_inputs(self):
        resident = [p for p, d in self.docs.items() if d["page"] == "resident"]
        conditional = [p for p, d in self.docs.items() if d["page"] == "conditional"]
        self.assertEqual(resident, [*prompts.STATION_FILES, "tools.json"])
        self.assertIn("runtime/restore.txt", conditional)
        self.assertIn("skills/cup/SKILL.md", conditional)
        self.assertNotIn("cocktail/task.md", self.docs)
        self.assertEqual(self.request(path="/api/prompts?task=locate")[0], 404)

    def test_station_directory_and_manual_share_the_edited_source(self):
        book = self.docs["skills/shake/SKILL.md"]
        header = book["text"].split("description:")[0]
        edited = header + "description: 试验用途\n---\n只有读取后才可见的正文"
        self.assertEqual(self.request("PUT", data={**book, "text": edited})[0], 200)
        docs, _ = self.get_docs()
        directory = docs[prompts.STATION_TOOLS]["appendix"]
        self.assertIn("试验用途", directory)
        session = prompts.Prompts(station=True)
        self.assertIn(directory, session.system)
        self.assertNotIn("只有读取后才可见的正文", session.system)
        session.active_skills = ("shake",)
        session.reload()
        self.assertIn("只有读取后才可见的正文", session.system)

    def test_legacy_preview_omits_reply_and_leaves_original_file_untouched(self):
        legacy = {
            "pid": 123,
            "phase": "ended",
            "previous": {"role": "tool", "answer": "private-code", "feedback": "print output", "images": 1},
        }
        self.state_file.write_text(json.dumps(legacy))
        status, data, _ = self.request(path="/api/task-state")
        self.assertEqual(status, 200)
        self.assertEqual(data["previous"]["feedback"], "print output")
        self.assertNotIn("private-code", str(data))
        self.assertEqual(json.loads(self.state_file.read_text()), legacy)

    def test_save_validation_and_local_access(self):
        for name, text in [
            ("common/03_station.md", "  "),
            ("offline/user.txt", "invalid"),
            ("compression/system.md", "invalid"),
            ("tools.json", "{}"),
            ("tools.json", "{"),
            ("skills/pour/SKILL.md", "没有开头"),
            ("skills/pour/vessels.json", "{}"),
            ("../config.py", "invalid"),
            ("index.html", "<script>"),
        ]:
            with self.subTest(name=name):
                data = {**self.docs["tools.json"], "path": name, "text": text}
                self.assertEqual(self.request("PUT", data=data)[0], 422)
        self.assertEqual(
            self.request("PUT", data=self.docs["tools.json"], Origin="https://example.org")[0], 403
        )
        self.assertEqual(self.request(Host="other.invalid")[0], 403)
        self.assertEqual(self.request(path="/../main.py")[0], 404)
        self.assertEqual(self.request("PUT")[0], 403)
        self.assertEqual(self.get_docs()[1], self.tag)
        source = self.root / "common/03_station.md"
        source.unlink()
        source.symlink_to(self.root / "tools.json")
        self.assertEqual(self.request("PUT", data=self.docs["common/03_station.md"])[0], 422)
