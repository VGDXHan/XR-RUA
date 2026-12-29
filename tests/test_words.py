import unittest
from unittest.mock import Mock

import numpy as np

from tests.test_scene import Synthetic
from x1_rua import skills
from x1_rua.l1.tracking import Tracker
from x1_rua.words import english, sam_prompt, same_name


class WordTests(unittest.TestCase):
    def test_station_requires_description_even_for_registered_names(self):
        for name in ("雪克壶", "Shaker ", "塑料杯", "sponge"):
            with self.assertRaisesRegex(ValueError, "prompt"):
                sam_prompt(name)

    def test_chinese_never_reaches_sam(self):
        self.assertIsNone(english("海绵"))
        with self.assertRaisesRegex(ValueError, "英文"):
            sam_prompt("海绵")
        self.assertIsNone(Tracker("海绵").query)

    def test_explicit_english_takes_precedence_over_the_library(self):
        self.assertEqual(sam_prompt("摇酒壶", "steel bottle"), "steel bottle")
        self.assertEqual(sam_prompt("海绵", " yellow sponge "), "yellow sponge")
        for invalid in ("棕色瓶子", "", "   "):
            with self.assertRaisesRegex(ValueError, "prompt.*英文"):
                sam_prompt("雪克壶", invalid)

    def test_a_shared_prompt_does_not_make_two_things_one(self):
        self.assertEqual(sam_prompt("带冰杯", "cup"), sam_prompt("透明塑料杯", "cup"))
        self.assertNotEqual(same_name("带冰杯"), same_name("透明塑料杯"))
        self.assertEqual(same_name("透明杯"), same_name("clear cup"))

    def test_skill_associates_aliases_with_captioned_images(self):
        for row in skills.examples():
            self.assertTrue(row["caption"])
            self.assertTrue(row["names"])
            self.assertTrue(skills.references(row["names"][0]))

    def test_several_instances_are_never_settled_by_score(self):
        frame = Synthetic().frame("head")
        gray = frame.rgb[:, :, 0]
        good = gray > 0
        other = np.roll(good, 70, axis=1)
        frame.depth[other] = frame.depth[good]
        segment = Mock(return_value=[(good, 0.96), (other, 0.58)])
        tracker = Tracker("透明塑料杯")
        self.assertIsNone(tracker.update(frame, gray, segment, 1))
        self.assertIn("2 个候选", tracker.reason)
        self.assertEqual(segment.call_args.args[1], "transparent plastic cup")
        self.assertIsNone(Tracker("海绵", query="yellow sponge").update(frame, gray, segment, 1))
        self.assertEqual(segment.call_args.args[1], "yellow sponge")
        chosen = Tracker("透明塑料杯", at=(250, 150))
        self.assertEqual(chosen.update(frame, gray, segment, 1)["score"], 0.58)


if __name__ == "__main__":
    unittest.main()
