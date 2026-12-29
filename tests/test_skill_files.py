import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from x1_rua import skills
from x1_rua.model import parse_call


class SkillFiles(unittest.TestCase):
    def test_read_only_disclosed_files(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(skills, "DIRECTORY", path))
        book = skills.Skill("测试", "说明", path / "tools")
        book.folder.mkdir()
        (book.folder / "SKILL.md").write_text("private")
        (book.folder / "sub").mkdir()
        for name in ("sub/a.md", "b.txt", "meta.json", "exec.py"):
            (book.folder / name).write_text("file content")
        (book.folder / "link.txt").symlink_to(book.folder / "b.txt")
        names = ["tools/b.txt", "tools/meta.json", "tools/sub/a.md"]
        self.assertEqual(sorted(book.files()), names)
        sources = []
        self.assertEqual(len(skills.file_parts(names, [book], sources)), 3)
        self.assertEqual([s["id"] for s in sources], names)
        for path in (
            "../tools/b.txt",
            "tools/exec.py",
            "tools/link.txt",
            "/etc/hosts",
            "tools/SKILL.md",
        ):
            with self.assertRaises(ValueError):
                skills.file_parts([path], [book], [])
        with self.assertRaises(ValueError):
            skills.file_parts(names, [], [])

    def test_arguments(self):
        for args, good in [
            ({"files": ["a/b.md"]}, True),
            ({"names": ["cup"]}, True),
            ({"names": ["a"], "files": ["a/b"]}, True),
            ({"files": []}, False),
            ({}, False),
        ]:
            call = {
                "type": "function",
                "id": "x",
                "function": {"name": "skill", "arguments": json.dumps(args)},
            }
            self.assertEqual(bool(parse_call(call)[0]), good)
