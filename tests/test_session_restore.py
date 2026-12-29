"""Session persistence and review, using recorded-style observations only. No driver or ROS."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Condition, Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from x1_rua.conversation import Conversation
from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import World
from x1_rua.l1.object_geometry import geometry_from_item
from x1_rua.l1.object_model import model_of
from x1_rua.l1.scene import Attachment, Relations, Scene, changed
from x1_rua.l1.tracking import WorldSnapshot
from x1_rua.model import message
from x1_rua.restore import matches, restore_session
from x1_rua.session_state import capture


class RestoreTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.chat = Conversation(self.root)
        self.addCleanup(self.chat.close)
        self.chat.start_task(self.root / "first", "看杯子")
        self.rgb = np.zeros((72, 128, 3), np.uint8)
        self.mask = np.zeros(self.rgb.shape[:2], bool)
        self.mask[5:45, 4:32] = True
        self.rgb[self.mask] = 255
        self.device = SimpleNamespace(
            begin=Mock(side_effect=AssertionError),
            execute=Mock(side_effect=AssertionError),
        )
        self.scene = self.new_scene()
        self.physical = self.device.physical = SimpleNamespace(
            scene=self.scene, record=None, display=None
        )
        self.found = {
            "label": "杯子",
            "visible": True,
            "shape": "cylinder",
            "center": (0.6, 0.1, 0.2),
            "size": (0.08, 0.08, 0.2),
            "depth_source": "lingbot",
        }
        self.scene.frame.items["O7"] = self.found
        self.scene.trackers["O7"] = SimpleNamespace(query="cup", label="杯子")
        self.scene.frame_masks["O7"] = self.mask

    def new_scene(self):
        head = Frame(self.rgb.copy(), 100.0)
        frame = SimpleNamespace(
            stamp=100.0,
            row=np.zeros(14),
            world=SimpleNamespace(held={}, body_joints={"lift_joint": 0.3}),
            seq=2,
            items={},
            raw=head,
        )
        return SimpleNamespace(
            cv=Condition(),
            frame=frame,
            camera_frames={"head": head},
            trackers={},
            homes={},
            last_homes={},
            home_bases={},
            frame_masks={},
            held={},
            generation=2,
            robot=SimpleNamespace(device=self.device),
            current=lambda: frame,
        )

    def save(self):
        view = message("user", "", [self.rgb])["content"][1]
        self.chat.record(
            1,
            {
                "view_stamps": {"head": 100.0},
                "actions": [{"id": "T1.A1", "name": "find", "status": "COMPLETED"}],
            },
            {"head": view},
            capture(self.scene, self.chat.ids),
        )
        self.chat.end_task("已找到", "task")

    def open(self):
        self.chat.close()
        chat = Conversation(self.root, self.chat.id)
        self.addCleanup(chat.close)
        return chat

    def test_slow_writer_does_not_block_decisions_and_only_publishes_complete_snapshots(
        self,
    ):
        started, release = Event(), Event()
        original = self.chat.store.save_snapshot

        def blocked(snapshot):
            started.set()
            release.wait(4)
            return original(snapshot)

        with patch.object(self.chat.store, "save_snapshot", blocked):
            self.save()
            try:
                self.assertTrue(started.wait(2))
                self.assertNotIn(
                    "snapshot",
                    json.loads((self.chat.path / "session.json").read_text()),
                )
                self.assertEqual(self.chat.next_turn, 2)
                self.chat.checkpoint(self.physical)
            finally:
                release.set()
            chat = self.open()
        self.assertTrue(chat.needs_review)
        folder = chat.path / "snapshots" / chat.store.snapshot
        self.assertEqual(list((chat.path / "snapshots").iterdir()), [folder])
        self.assertTrue(
            (folder / "images/head.jpg").samefile(chat.path / "views/T1/head.jpg")
        )
        with Image.open(folder / "masks/O7.png") as mask:
            np.testing.assert_array_equal(np.array(mask) > 0, self.mask)
        self.assertEqual(chat.next_turn, 2)
        self.assertEqual(chat.recent_actions()[0]["name"], "find")
        self.assertNotIn("O7", chat.ids.links)

    def test_move_and_review_without_motion_or_replaying_history(self):
        self.save()
        chat = self.open()
        scene = self.new_scene()
        moved = np.roll(self.mask, 55, axis=1)
        scene.frame.raw.rgb = np.roll(self.rgb, 55, axis=1)
        self.device.graph = SimpleNamespace(sam3=Mock(return_value=[(moved, 0.8)]))
        robot = Mock(cancel=Event())
        robot.state.return_value = "空手"

        def attach(r):
            r.live_scene = scene
            scene.robot = r
            return scene

        self.physical.attach = attach
        self.physical.restore = Mock()
        self.physical.detach = Mock()

        def start(*args, **kwargs):
            np.testing.assert_array_equal(kwargs["seen"][0], moved)
            scene.frame.items["O1"] = dict(self.found, center=(0.5, 0.2, 0.3))
            return "O1"

        scene.rpc = Mock(side_effect=start)
        scene._measured = Mock(return_value={"id": "O1", "found": True})
        model = Mock()
        model.answer.return_value = '{"O7":[1]}'
        with patch("x1_rua.restore.Robot", return_value=robot):
            msg = restore_session(chat, self.device, model, robot.cancel, Mock())
        self.assertIn("已恢复 1", msg)
        self.assertEqual(chat.next_turn, 2)
        self.assertEqual(chat.ids.public("O1"), "O7")
        self.assertNotEqual(chat.ids.public("O7"), "O7")
        self.assertEqual(chat.ids.arguments("grasp", ["O7", "left"], {})[0][0], "O1")
        self.assertEqual(chat.ids.arguments("tracked_object", ["O7"], {})[0][0], "O1")
        self.assertEqual(chat.ids.result("tracked_object", {"id": "O1"})["id"], "O7")
        self.assertEqual(chat.ids.result("grasp", {"attached": "O1"})["attached"], "O7")
        self.assertEqual(scene.frame.items["O1"]["center"], (0.5, 0.2, 0.3))
        robot.api.freeze.assert_called_once_with(())
        self.device.begin.assert_not_called()
        self.device.execute.assert_not_called()
        self.physical.detach.assert_called_once_with(robot)
        self.assertFalse(chat.needs_review)

    def test_disappeared_ambiguous_and_foreign_candidates_stay_unknown(self):
        objects = dict.fromkeys(["O1", "O2", "O3"])
        self.assertEqual(matches('{"O1":[1],"O2":[1],"O3":null}', objects, 2), {})
        self.assertEqual(
            matches('{"O1":[3],"O2":[1,2],"O4":[2]}', objects, 2), {"O2": [1, 2]}
        )
        self.assertEqual(matches("{}", objects, 0), {})

    def test_refresh_uses_chat_ids_and_never_reinterprets_an_unconfirmed_number(self):
        ids = self.chat.ids
        ids.bind("O1", "O7")
        self.assertEqual(ids.arguments("find", ["O7"], {"refresh": True})[0], ["O1"])
        self.assertEqual(ids.arguments("find", [], {"refresh": True, "target": "O7"})[1]["target"], "O1")
        self.assertEqual(ids.arguments("find", ["杯子"], {"refresh": True})[0], ["杯子"])
        self.assertEqual(ids.arguments("find", ["O7"], {})[0], ["O7"])
        for token in ("O1", " O1 ", "O2"):
            with self.assertRaisesRegex(ValueError, "编号未确认"):
                ids.arguments("find", [token], {"refresh": True})

    def test_snapshot_serializes_only_public_geometry_and_same_version_relations(self):
        scene, ids = self.scene, self.chat.ids
        scene.measured_masks = scene.frame_masks
        head = scene.camera_frames["head"]
        geometry = replace(geometry_from_item(self.found), missing=("bottom",), revision=3)
        item = dict(self.found, geometry=geometry, source="head")
        model = model_of("O7", scene.trackers["O7"], item, 16, head.stamp, np.eye(3), np.empty((0, 3)))
        item["model"] = model
        scene.relation_version = 4
        home = (.5, .3, .1)
        relations = Relations(4, {}, {}, {"O7": home}, {}, {})
        scene.frame = WorldSnapshot(16, 1., head.stamp, np.zeros(14), None, None, {"O7": item},
                                    World(None, (), None, {}), models={"O7": model}, epoch="fresh", relations=relations)
        view = capture(scene, ids)
        obj = json.loads(json.dumps(view.objects, allow_nan=False))["O7"]
        self.assertIsNone(obj["center"])
        self.assertIsNone(obj["size"])
        self.assertEqual(obj["geometry_missing"], ["bottom"])
        self.assertEqual(obj["geometry_version"], 3)
        self.assertEqual(obj["first_pickup_center"], list(home))
        self.assertNotIn("measured_surface", obj)
        np.testing.assert_array_equal(view.masks["O7"], self.mask)
        released = dict(item, source="released")
        scene.frame = replace(scene.frame, items={"O7": released})
        setup = capture(scene, ids)
        self.assertIsNone(setup.objects["O7"]["last_seen"])
        self.assertFalse(setup.masks)
        scene.relation_version = 5
        self.assertIsNone(capture(scene, ids))
        binding = Attachment("O7", np.eye(4), geometry, 5, 1.)
        scene.held["left"] = binding
        attached = dict(item, attached="left", visible=False, source="attached")
        held = scene.held.copy()
        scene.frame = replace(scene.frame, relations=replace(relations, version=5, held=held),
                              world=replace(scene.frame.world, held=held), items={"O7": attached})
        snap = capture(scene, ids)
        self.assertEqual(snap.objects["O7"]["binding_id"], 5)
        self.assertEqual(snap.objects["O7"]["flange_from_object"], np.eye(4).tolist())
        self.assertEqual(snap.observation["relation_version"], 5)
        self.assertEqual(snap.observation["grippers"]["left"]["attached"], "O7")

    def test_scene_snapshot_uses_measured_surface_and_revokes_stale_geometry(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        geometry = geometry_from_item(dict(self.found, payload_size=(.09, .09, .2)))
        item = dict(self.found, geometry=geometry, center_offset=(.02, 0., 0.))
        local = np.array([[.03, .01, .08]])
        model = model_of("O7", None, item, 3, 20., rotation, local)
        item["model"] = model
        frame = WorldSnapshot(3, 1., 20., np.zeros(14), None, None, {"O7": item},
                              World(None, (), None, {}), models={"O7": model}, epoch="a")
        scene = Scene.__new__(Scene)
        scene.jobs, scene.pickups = {}, {}
        scene.robot = SimpleNamespace(cancel=Event())
        scene.fresh = lambda: frame
        scene.closing = lambda: False
        public = json.loads(json.dumps(scene.snapshot("O7"), allow_nan=False))
        self.assertNotIn("geometry", public)
        self.assertNotIn("model", public)
        self.assertNotIn("cloud", public)
        self.assertEqual(public["size"], [.09, .09, .2])
        np.testing.assert_allclose(scene.snapshot("O7", cloud=True)["cloud"], [[.59, .11, .28]])
        self.assertFalse(changed(frame, replace(frame, seq=4)))
        newer = replace(model, geometry=replace(geometry, revision=2))
        self.assertTrue(changed(frame, replace(frame, models={"O7": newer})))
        self.assertTrue(changed(frame, replace(frame, epoch="b")))

    def test_torn_turn_is_not_replayed_or_joined_to_the_next_record(self):
        self.save()
        self.chat.close()
        with (self.chat.path / "turns.jsonl").open("ab") as stream:
            stream.write(b'{"partial":')
        restored = self.open()
        restored.start_task(self.root / "second", "重新观察")
        restored.record(1, {"content": "ok"}, {})
        restored.end_task("完成", "task")
        restored.close()
        lines = (restored.path / "turns.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["seq"] for line in lines], [1, 2])

    def test_interrupted_session_is_not_an_active_task(self):
        self.chat.record(1, {"content": "待复核"}, {})
        reopened = self.open()
        self.assertFalse(reopened.needs_review)
        self.assertIsNone(reopened.task_number)
        self.assertEqual(reopened.tasks()[0]["status"], "interrupted")
        self.assertIn("未确认", reopened.context())


class PlanningDiagnostics(unittest.TestCase):
    def test_only_the_returned_witness_and_nearby_cells_are_logged(self):
        from x1_rua.l0.geometry import Check, fixed_box
        from x1_rua.l0.planner import RouteBlocked
        from x1_rua.station.motion import Motion

        fixture = fixed_box("near", [0.5, 0.2, 0.3], [0.01] * 3)
        far = fixed_box("far", [0.8, 0.2, 0.3], [0.01] * 3)
        frame = SimpleNamespace(
            seq=5,
            stamp=2.0,
            row=np.zeros(14),
            world=SimpleNamespace(fixtures=[fixture, far], held={}),
        )
        robot = SimpleNamespace(
            emit=Mock(), records=SimpleNamespace(turn=2), call_id="T2.A1"
        )
        motion = SimpleNamespace(stats=[], robot=robot)
        check = Check(
            -0.002, "blocked", "left", 16, ("claw", "环境点云"), (0.501, 0.2, 0.3)
        )
        for witness in (check, None):
            failure = RouteBlocked("blocked", witness)
            with self.assertRaises(RouteBlocked):
                Motion._search(motion, "trace", frame, Mock(side_effect=failure))
        record, missing = motion.stats
        self.assertEqual(record["collision"]["sample"], 16)
        self.assertEqual(record["collision"]["penetration_mm"], 2)
        self.assertEqual(record["nearby_voxels_m"], [[0.5, 0.2, 0.3]])
        self.assertIsNone(missing["collision"])
        self.assertEqual(robot.emit.call_args.kwargs["rpc"], "T2.A1")
