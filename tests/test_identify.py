"""Choosing among numbered SAM3 outlines, with a scripted answer instead of GLM."""

import tempfile
import unittest
from pathlib import Path
from threading import Condition, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from x1_rua.identify import Identifier, numbers, pooled
from x1_rua.l1.tracking import SceneFrame, Tracker, joined
from x1_rua.session_state import ObjectIds
from x1_rua.station.scene import FindQueue, StationScene


def block(left, right, top=100, bottom=200):
    mask = np.zeros((720, 1280), bool)
    mask[top:bottom, left:right] = True
    return mask


class IdentifyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.model = SimpleNamespace(answer=Mock())
        from x1_rua.skills import references
        self.identify = Identifier(self.model, references, Path(folder.name), Mock(), Event())
        self.rgb = np.zeros((720, 1280, 3), np.uint8)
        # Best score first, as SAM3 gives them. Numbered from left to right.
        self.matches = [(block(600, 700), 0.9), (block(100, 200), 0.7), (block(300, 400), 0.5)]

    def test_numbers_count_from_the_left_and_pieces_become_one(self):
        self.model.answer.return_value = "雪克壶 = 1+3"
        mask, score = self.identify(self.rgb, {"雪克壶": self.matches})["雪克壶"]
        np.testing.assert_array_equal(mask, self.matches[1][0] | self.matches[0][0])
        self.assertEqual(score, 0.9)

    def test_several_objects_share_one_picture_and_one_request(self):
        same = block(302, 400)  # the outline of another word round the same thing
        matches = {"雪克壶": self.matches[1:], "带冰杯": [(same, 0.8), self.matches[0]]}
        self.assertEqual([m[1] for m in pooled(matches)], [0.7, 0.5, 0.9])
        self.model.answer.return_value = "带冰杯 = 2+3\n雪克壶 = null"
        found = self.identify(self.rgb, matches)
        self.model.answer.assert_called_once()
        self.assertIsNone(found["雪克壶"])
        np.testing.assert_array_equal(found["带冰杯"][0], self.matches[2][0] | self.matches[0][0])
        user = self.model.answer.call_args.args[0][1]
        self.assertEqual(sum(b["type"] == "image_url" for b in user["content"]), 4)  # two references, scene, numbers
        self.assertIn("雪克壶、带冰杯", str([b.get("text") for b in user["content"]]))

    def test_only_the_references_of_the_objects_go_along(self):
        for name, pictures in (("摇酒壶", 2), ("带冰杯", 4), ("海绵", 2)):  # the scene and the numbers are two of them
            self.model.answer.return_value = f"{name} = 2"
            self.identify(self.rgb, {name: self.matches})
            user = self.model.answer.call_args.args[0][1]
            self.assertEqual(sum(b["type"] == "image_url" for b in user["content"]), pictures, name)

    def test_null_is_nothing_and_a_bad_answer_is_an_error(self):
        self.model.answer.return_value = "雪克壶 = null（没有）"
        self.assertIsNone(self.identify(self.rgb, {"雪克壶": self.matches})["雪克壶"])
        for reply in ("好的", "雪克壶 = 4", "雪克壶 = 0", "带冰杯 = 1", "2", ""):
            self.model.answer.return_value = reply
            with self.subTest(reply), self.assertRaises(ValueError):
                self.identify(self.rgb, {"雪克壶": self.matches})

    def test_answers(self):
        self.assertEqual(numbers(" 杯 =  2 + 5\n盘 = 12。", ["盘", "杯"], 12), {"盘": [12], "杯": [2, 5]})
        # GLM sometimes answers with a name from the caption of the reference.
        self.assertEqual(numbers("雪克壶 = 4\n带冰透明杯 = 5", ["雪克壶", "带冰杯"], 5), {"雪克壶": [4], "带冰杯": [5]})

    def test_pieces_are_joined_only_where_the_object_is(self):
        place = block(90, 410)
        (mask, score), = joined(self.matches, place)
        np.testing.assert_array_equal(mask, self.matches[1][0] | self.matches[2][0])
        self.assertEqual(score, 0.7)
        self.assertEqual(joined(self.matches[:1], place), [])


class FindTests(unittest.TestCase):
    """What find does with the answer. The capture worker is replaced by `see`."""

    def setUp(self):
        self.rgb = np.zeros((720, 1280, 3), np.uint8)
        self.mask = block(100, 200)
        scene = self.scene = StationScene.__new__(StationScene)
        scene.cv, scene.generation, scene.revision, scene.counter = Condition(), 1, 0, 0
        scene.trackers, scene.held, scene.tilts, scene.jobs = {}, {}, {}, {}
        scene.homes, scene.last_homes, scene.turned, scene.pickup_items = {}, {}, {}, {}
        scene.home_bases, scene.release_events, scene.relation_version = {}, {}, 0
        scene.binding_changed = 0.
        scene.grasp_spouts = {}
        scene.measured_masks = {}
        scene.aliases, scene.redirects, scene.pair_choices = {}, {}, {}
        scene.finds = FindQueue(scene)
        self.addCleanup(scene.finds.worker.shutdown)
        scene.closing = lambda: False
        scene.robot = SimpleNamespace(
            identify=Mock(side_effect=lambda rgb, matches: dict.fromkeys(matches, (self.mask, 0.8))), cancel=Event(),
            device=SimpleNamespace(state=lambda: np.zeros(14)),
            vision=SimpleNamespace(segment=Mock(return_value=[(self.mask, 0.8)]), initial_tracks={}),
            perception=None, emit=Mock(), call_id=None, records=SimpleNamespace(turn=1),
        )
        self.items = {}
        scene.frame = SimpleNamespace(items=self.items, raw=SimpleNamespace(rgb=self.rgb), row=np.zeros(14),
                                      stamp=1.0, received=1.0, seq=1)
        scene.current = lambda *_, **__: self.see()

    def see(self):
        """Every tracker with an outline is visible, as after the next exposure."""
        for key, tracker in self.scene.trackers.items():
            if tracker.mask is not None and key not in self.items:
                self.items[key] = {"label": tracker.label, "visible": True, "center": (0.8, 0.2, 0.2), "size": (0.07, 0.07, 0.2)}
        return self.scene.frame

    def test_the_chosen_outline_is_tracked(self):
        self.scene._await_sight = lambda key: self.see().items[key]
        found = self.scene.find("雪克壶", prompt="metal cylinder")
        self.assertTrue(found["found"])
        self.assertEqual(self.scene.robot.vision.segment.call_args.args[1], "metal cylinder")
        tracker, = self.scene.trackers.values()
        np.testing.assert_array_equal(tracker.mask, self.mask)
        self.scene.find("雪克壶")  # the same name, nothing is asked again
        self.scene.robot.identify.assert_called_once()

    def test_nothing_is_tracked_without_an_answer(self):
        self.scene.robot.identify.side_effect = lambda rgb, matches: dict.fromkeys(matches)
        self.assertIn("没有认出", self.scene.find("雪克壶", prompt="metal cylinder")["reason"])
        self.scene.robot.identify.side_effect = RuntimeError("请求超时")
        found = self.scene.find("雪克壶", prompt="metal cylinder")
        self.assertFalse(found["found"])
        self.assertIn("请求超时", found["reason"])
        self.assertEqual(self.scene.trackers, {})

    def test_background_segmentation_then_one_question_for_two_objects(self):
        self.scene._await_sight = lambda key: self.see().items[key]
        cup, started, go = block(300, 400), Event(), Event()

        def segment(rgb, query, *_):
            self.assertIs(rgb, self.rgb)
            started.set()
            self.assertTrue(go.wait(3))
            return [(self.mask if query == "steel cylinder" else cup, 0.8)]

        self.see = self.placed
        robot = self.scene.robot
        robot.vision.segment.side_effect = segment
        robot.identify.side_effect = lambda rgb, matches: {"雪克壶": (self.mask, 0.8), "带冰杯": (cup, 0.7)}
        first = self.scene.find("雪克壶", prompt="steel cylinder", wait=False)
        self.assertTrue(started.wait(2))
        second = self.scene.find("带冰杯", prompt="transparent plastic cup", wait=False)
        self.assertEqual(second, self.scene.find("带冰透明杯", wait=False))
        go.set()
        self.scene.finds.join()
        robot.identify.assert_called_once()
        self.assertEqual(list(robot.identify.call_args.args[1]), ["雪克壶", "带冰杯"])
        self.assertTrue(self.scene.finds.result(first["find_ticket"])["found"])
        self.assertTrue(self.scene.finds.result(second["find_ticket"])["found"])
        self.assertEqual({t.label: t.query for t in self.scene.trackers.values()},
                         {"雪克壶": "steel cylinder", "带冰杯": "transparent plastic cup"})
        self.assertTrue(self.scene.find("带冰透明杯")["found"])
        robot.identify.assert_called_once()

    def placed(self):
        for n, (key, tracker) in enumerate(self.scene.trackers.items()):
            self.items.setdefault(key, {"label": tracker.label, "visible": True, "center": (0.8, 0.2 * n, 0.2), "size": (0.07, 0.07, 0.2)})
        return self.scene.frame

    def test_a_miss_does_not_discard_the_other_result(self):
        self.scene._await_sight = lambda key: self.see().items[key]
        robot = self.scene.robot
        robot.vision.segment.side_effect = lambda rgb, query, *_: [] if query == "red mug" else [(self.mask, 0.8)]
        miss = self.scene.find("马克杯", prompt="red mug", wait=False)
        hit = self.scene.find("壶", prompt="metal pitcher", wait=False)
        self.assertTrue(self.scene.finds.result(hit["find_ticket"])["found"])
        failed = self.scene.finds.result(miss["find_ticket"])
        self.assertFalse(failed["found"])
        self.assertIn("red mug", failed["reason"])
        self.assertEqual(list(robot.identify.call_args.args[1]), ["壶"])

    def publish(self, timeout):
        scene = self.scene
        self.see()
        for key, tracker in scene.trackers.items():
            self.items[key]["depth_source"] = "lingbot"
            scene.measured_masks.setdefault(key, tracker.mask)
        if scene.reconcile_tracks(scene.frame, scene.measured_masks):
            for key in self.items.keys() - scene.trackers.keys():
                del self.items[key]
                del scene.measured_masks[key]

    def test_different_names_for_one_body_keep_the_first_id(self):
        with patch.object(self.scene.cv, "wait", side_effect=self.publish):
            first = self.scene.find("透明塑料杯", prompt="transparent plastic cup", wait=False)
            second = self.scene.find("带冰杯", prompt="transparent plastic cup", wait=False)
            self.scene.finds.join()
        for item in (first, second):
            self.assertEqual(self.scene.finds.result(item["find_ticket"])["id"], "O1")
        self.assertEqual(list(self.scene.trackers), ["O1"])
        self.assertEqual(self.scene.find("带冰杯")["id"], "O1")
        self.scene.robot.identify.assert_called_once()

    def test_moved_body_waits_for_original_track_before_returning_a_new_name(self):
        scene = self.scene
        with patch.object(scene.cv, "wait", side_effect=self.publish):
            first = scene.find("容器", prompt="container")
        self.items["O1"].update(visible=False, remembered=True, center=(.73, .2, .2))
        scene.measured_masks["O1"] = block(100, 175)

        def confirm(timeout):
            if "O2" in self.items:
                self.items["O1"].update(visible=True, remembered=False, center=(.803, .2, .2))
                scene.measured_masks["O1"] = block(100, 190)
            self.publish(timeout)

        with patch.object(scene.cv, "wait", side_effect=confirm) as wait:
            found = scene.find("红色容器", prompt="red container")
        self.assertEqual(wait.call_count, 2)
        self.assertEqual(found["id"], first["id"])
        self.assertEqual(found["center"], (.803, .2, .2))
        self.assertEqual(list(scene.trackers), ["O1"])

    def test_late_convergence_redirects_previous_handle_and_keeps_home(self):
        scene = self.scene
        scene.measured_masks["O2"] = block(205, 305)
        with patch.object(scene.cv, "wait", side_effect=self.publish):
            first = scene.find("容器", prompt="container")
            second = scene.find("另一容器", prompt="container")
        self.assertNotEqual(first["id"], second["id"])
        scene.homes["O1"] = (.7, .1, .2)
        scene.measured_masks["O2"] = self.mask
        self.publish(0)
        self.assertEqual(scene.tracked_object(second["id"])["id"], "O1")
        ids = ObjectIds()
        ids.bind("O2", "O7")
        self.assertEqual(ids.arguments("grasp", ["O7", "left"], {}, scene)[0][0], "O1")
        self.assertEqual(ids.arguments("goto", [], {"key": "O7"}, scene)[1]["key"], "O1")
        self.assertEqual(scene.find("另一容器")["first_pickup_center"], scene.homes["O1"])
        self.assertEqual(list(scene.trackers), ["O1"])

    def test_capture_rebuilds_merged_scene_before_publishing(self):
        scene = self.scene
        scene.inputs, scene.persistent = True, False
        scene.target_worker = scene.first_capture = None
        scene.robot.plan, scene.robot.vision.completion = Mock(), None
        scene.stop = Event()
        scene.trackers = {"O1": Tracker("甲", query="container"), "O2": Tracker("乙", query="container")}
        exposures = iter((1, 2))
        scene.capture_frames = lambda _: ({}, None, SimpleNamespace(stamp=next(exposures)))
        scene.closing = lambda: scene.stop.is_set() or bool(scene.error)
        scene.error = ""
        seen = []

        def observe(kin, source, row, tracks, held, segment, completion, seq, *, relations):
            seen.append(tuple(tracks))
            scene.display_tracks = tracks
            for t in tracks.values():
                t.start(self.mask, .9, self.rgb[:, :, 0])
            items = {k: dict(label=t.label, visible=True, depth_source="lingbot",
                             center=(.8, .2, .2), size=(.07, .07, .2)) for k, t in tracks.items()}
            return SceneFrame(seq, source.stamp, source.stamp, row, None, None, items, None)

        scene.observe = observe
        scene.on_frame = Mock(side_effect=lambda frame: scene.stop.set())
        scene.capture()
        self.assertFalse(scene.error)
        self.assertEqual(seen, [("O1", "O2"), ("O1",)])
        scene.on_frame.assert_called_once_with(scene.frame)
        self.assertEqual(list(scene.frame.items), ["O1"])

    def test_similar_outlines_alone_never_merge_bodies(self):
        scene = self.scene
        scene.trackers = {"O1": Tracker("甲", query="container"), "O2": Tracker("乙", query="container")}
        body = dict(visible=True, center=(.8, .2, .2), size=(.07, .07, .2), depth_source="lingbot")
        self.items["O1"] = dict(body, label="甲")
        for change in (dict(center=(.91, .2, .2)), dict(size=(.02, .02, .2)), dict(remembered=True),
                       dict(source="occluded"), dict(attached="left"), dict(depth_source="raw")):
            with self.subTest(change=change):
                self.items["O2"] = dict(body | change, label="乙")
                self.assertFalse(scene.reconcile_tracks(scene.frame, {"O1": self.mask, "O2": self.mask}))
        self.items["O2"] = dict(body, label="乙")
        self.assertFalse(scene.reconcile_tracks(scene.frame, {"O1": self.mask}))

    def test_pixels_and_boxes_still_select_an_existing_track(self):
        self.scene._await_sight = lambda key: self.see().items[key]
        cup = self.scene.find("带冰杯", prompt="transparent plastic cup")
        self.scene.display_tracks = self.scene.trackers
        point = self.scene.find(at=(150, 130), wait=False)
        box = self.scene.find(box=(100, 100, 210, 210))
        self.assertEqual(self.scene.finds.result(point["find_ticket"])["id"], cup["id"])
        self.assertEqual(box["id"], cup["id"])
        self.scene.robot.identify.assert_called_once()

    def test_an_interrupted_batch_does_not_install_tracks(self):
        search = self.scene.find("雪克壶", prompt="metal cylinder", wait=False)
        self.scene.finds.join(cancel=True)
        self.assertEqual(self.scene.finds.result(search["find_ticket"])["reason"], "查找已取消")
        self.assertEqual(self.scene.trackers, {})
        self.scene.robot.identify.assert_not_called()

    def test_a_new_prompt_is_retained_for_reacquisition(self):
        self.scene._await_sight = lambda key: self.see().items[key]
        item = self.scene.find("容器", prompt="metal pitcher")
        key = item["id"]
        self.items[key]["visible"] = False
        self.scene._await_sight = lambda token: self.items[token].update(visible=True)
        self.assertEqual(self.scene.find("容器")["id"], key)
        self.assertEqual(self.scene.robot.vision.segment.call_args.args[1], "metal pitcher")
        self.items[key]["visible"] = False
        self.assertEqual(self.scene.find("容器", prompt="silver jug")["id"], key)
        self.assertEqual(self.scene.trackers[key].query, "silver jug")

    def test_the_policy_can_change_a_failed_query_without_a_translation_call(self):
        self.scene._await_sight = lambda key: self.see().items[key]
        robot = self.scene.robot
        robot.vision.segment.side_effect = lambda rgb, query, *_: [(self.mask, 0.8)] if query == "brown bottle" else []
        self.assertIn("prompt", self.scene.find("药瓶")["reason"])
        self.assertIn("prompt", self.scene.find("药瓶", prompt="amber bottle")["reason"])
        self.assertEqual(robot.vision.segment.call_count, 1)
        robot.identify.assert_not_called()
        self.assertTrue(self.scene.find("药瓶", prompt="brown bottle")["found"])
        self.assertEqual(next(iter(self.scene.trackers.values())).query, "brown bottle")

    def test_home_stays_and_the_turn_in_the_hand_adds_up(self):
        hand = {"yaw": 0.0, "at": (0.8, 0.2, 0.2)}
        scene, self.items["O1"] = self.scene, {"label": "雪克壶", "visible": True, "center": (0.8, 0.2, 0.2), "size": (0.07, 0.07, 0.2)}
        self.assertIsNone(scene.find("雪克壶")["first_pickup_center"])

        def flange(*_, **__):
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("z", hand["yaw"]).as_matrix()
            pose[:3, 3] = hand["at"]
            return (pose,)

        scene.robot.plan = SimpleNamespace(kin=SimpleNamespace(fk_and_jacobian=flange))
        scene.robot.state = lambda: {"left": SimpleNamespace(joints=np.zeros(6))}
        scene.reached = {}

        def attach(op, key, arm):
            if op == "attach":
                local = np.eye(4)
                local[:3, :3] = flange()[0][:3, :3].T  # upright, with the axes of lift_link, as `payload` builds it
                scene.held[arm] = key, local, (0.07, 0.07, 0.2)
            else:
                del scene.held[arm]

        with patch("x1_rua.l1.scene.Scene.attachment", side_effect=attach):
            for end in (0.5, 1.2):
                scene.attachment("attach", "O1", "left")
                hand.update(yaw=end, at=(0.5, 0.1, 0.4))
                scene.attachment("detach", "O1", "left")
                self.assertAlmostEqual(scene.turned["O1"], end)
        np.testing.assert_allclose(scene.homes["O1"], (0.8, 0.2, 0.2))
        self.items["O1"]["center"] = (0.5, 0.1, 0.4)
        np.testing.assert_allclose(scene.find("雪克壶")["first_pickup_center"], (0.8, 0.2, 0.2))
        np.testing.assert_allclose(scene.find("雪克壶")["last_pickup_center"], (0.5, 0.1, 0.4))

    def test_a_lost_target_is_asked_for_again_and_keeps_its_identity(self):
        self.scene.trackers["O1"] = old = Tracker("雪克壶")
        lost = {"label": "雪克壶", "visible": False}
        self.items["O1"] = lost.copy()
        self.scene._await_sight = lambda key: self.items.update(O1=lost | {"visible": True, "center": (0.8, 0.2, 0.2), "size": (0.07, 0.07, 0.2)})
        self.assertTrue(self.scene.find("雪克壶", prompt="metal cylinder")["found"])
        self.assertIsNot(self.scene.trackers["O1"], old)
        self.items["O1"] = lost | {"attached": "left"}
        self.scene.robot.identify.reset_mock()
        self.assertTrue(self.scene.find("雪克壶", prompt="metal cylinder")["found"])  # in the hand it is never lost
        self.scene.robot.identify.assert_not_called()


if __name__ == "__main__":
    unittest.main()
