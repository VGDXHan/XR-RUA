"""Task handbooks and the data beside them. Files only."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from x1_rua import skills


class SkillTests(unittest.TestCase):
    def test_each_handbook_says_when_it_fits_and_calls_no_task_tool(self):
        catalog = skills.catalog()
        self.assertEqual(set(catalog), {"pour", "shake", "cup"})
        for name, call in (("pour", "robot.pour("), ("shake", "robot.shake(")):
            body = catalog[name].body
            self.assertIn(call, body)
            self.assertNotRegex(body, r"放回|起始位|归位")
            self.assertNotIn("task.", body)
            self.assertNotIn("---", body)
            self.assertNotRegex(body, r"(?m)^#+ |^\d+\.|\d+°|\d+ 度")

    def test_vessels_answer_to_every_name_of_the_thing(self):
        self.assertEqual(skills.vessel("带冰杯"), {"spout_deg": None})
        self.assertEqual(skills.vessel("壶"), {})
        self.assertEqual(skills.vessel("瓶子"), {})
        self.assertEqual(skills.vessel("杯子"), {})  # two things share these words

    def test_the_recording_is_found_by_name(self):
        self.assertEqual(skills.recording("摇酒")["schema"], "x1_shake_routine_v1")
        with self.assertRaisesRegex(ValueError, "可用的有 摇酒"):
            skills.recording("倒酒")

    def test_data_of_several_skills_is_joined_and_a_bad_head_is_refused(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(skills, "DIRECTORY", root))
        for folder, data in (("a", {"瓶": {"seconds": 2}}), ("b", {"瓶": {"ml_per_s": 20}})):
            (root / folder).mkdir()
            (root / folder / "vessels.json").write_text(json.dumps(data))
        self.assertEqual(skills.vessel("瓶"), {"seconds": 2, "ml_per_s": 20})
        (root / "a/SKILL.md").write_text("# 没有开头\n")
        with self.assertRaisesRegex(ValueError, r"skills/a/SKILL\.md"):
            skills.catalog()


if __name__ == "__main__":
    unittest.main()
