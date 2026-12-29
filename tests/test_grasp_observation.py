"""Pure station API checks with in-memory observations. No ROS, devices or simulator."""

import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from rua_harness.benches.robotwin.station import Robot as Proxy
from rua_harness.benches.robotwin.station import TrackedObject

from x1_rua import native
from x1_rua.agent.tools import Effect
from x1_rua.l0.aperture import GRASP_MARGIN
from x1_rua.l0.geometry import GRIP_END_X, PAD_EDGE, aux_rest, finger_half
from x1_rua.l0.kinematics import DEFAULT_TCP_OFFSET
from x1_rua.l1.robot import Robot
from x1_rua.station.motion import Motion
from x1_rua.station.planning import StationPlanner
from x1_rua.station.scene import FindQueue, StationScene
from x1_rua.station.squeeze import Closing
from x1_rua.station.task import StationTask


def motion_error(motion, **options):
    try:
        motion.goto("left", key="O1", **options)
    except ValueError as exc:
        return str(exc)
    return ""


class GraspObservationTests(unittest.TestCase):
    def setUp(self):
        self.item = {
            "label": "瓶子",
            "visible": True,
            "shape": "cylinder",
            "center": (0.62, 0.18, 0.24),
            "size": (0.075, 0.075, 0.22),
            "wall_height": 0.16,
        }
        self.scene = object.__new__(StationScene)
        self.scene.aliases, self.scene.redirects = {}, {}
        self.frame = SimpleNamespace(items={"O1": self.item}, seq=1, row=np.zeros(14), stamp=0.)
        self.scene.current = Mock(return_value=self.frame)
        self.scene.finds = FindQueue(self.scene)
        self.addCleanup(self.scene.finds.worker.shutdown)
        self.planner = StationPlanner(Mock(), self.scene)

    def test_scene_publishes_observations_only(self):
        for name in ("grasp", "goal", "family", "body", "selection"):
            self.assertFalse(hasattr(StationScene, name), name)

    def test_goto_passes_the_object_and_the_planner_builds_the_grasp(self):
        for side in ("left", "right"):
            obj = TrackedObject(Mock(), dict(self.item, id="O1"))
            robot = object.__new__(Proxy)
            robot._call = Mock(return_value={"feasible": True})
            robot.goto(side, obj, dry_run=True)
            self.assertEqual(robot._call.call_args.args[:2], ("goto", (side, None)))
            self.assertEqual(robot._call.call_args.args[2]["key"], "O1")
            with self.assertRaisesRegex(ValueError, "未找到"):
                robot.goto(side, TrackedObject(Mock(), {"id": None, "label": "unknown"}))
            self.frame.row = np.ones(14)
            self.frame.world = SimpleNamespace(held={}, stroke=0.0975)
            goal = self.planner.goal(self.frame, "O1", side, pitch=20)
            self.assertEqual((goal.target, goal.grasp.shape, goal.grasp.center), ("O1", "cylinder", (0.62, 0.18, 0.24)))
            self.assertEqual((goal.grasp.yaw, goal.grasp.pitch, goal.grasp.wall), (None, 20, 0.16))
            self.assertAlmostEqual(goal.grasp.opening, 0.0975 - GRASP_MARGIN)
        # Comparing paths takes time a moving target does not leave.
        self.assertEqual(self.planner.goal(self.frame, "O1", "left", moving=True).tries, 1)
        self.assertGreater(self.planner.goal(self.frame, "O1", "left").tries, 1)

    def spread(self, arm, yaw=None, pitch=None):
        """All grasps of the item that hold it on the soft pads, reachable or not."""
        item = self.item
        return native.robot().grasps(arm, DEFAULT_TCP_OFFSET, item["shape"], np.array(item["center"]), np.array(item["size"]),
                                     item.get("wall_height", 0), yaw, pitch)

    def test_every_grasp_keeps_the_pads_on_the_wall_and_leans_the_body_on_the_claw(self):
        bottom = self.item["center"][2] - self.item["size"][2] / 2
        half, limit = finger_half(), GRIP_END_X - DEFAULT_TCP_OFFSET[0]
        self.assertEqual((self.spread("right")[0]["yaw"], self.spread("right")[0]["pitch"]), (0, 0))
        for arm in ("left", "right"):
            found = self.spread(arm)
            self.assertGreater(len(found), 100)
            for g in found:
                height, pitch = g["point"][2], g["pitch"]
                if pitch < np.radians(60):
                    reach = half[0] * np.sin(pitch) + half[2] * np.cos(pitch)
                    self.assertGreaterEqual(height - reach, bottom)
                    self.assertLessEqual(height + reach, bottom + self.item["wall_height"])
                else:
                    self.assertGreater(height - limit, bottom)  # the fingertips stay over the table
                rest = aux_rest(arm, 0.0375, g["pose"][:3, 0])
                if arm == "left" or pitch >= np.radians(60):
                    self.assertAlmostEqual(g["back"], rest)
                self.assertLessEqual(rest, limit - PAD_EDGE)
                self.assertEqual(g["leans"], arm == "left" and pitch < np.radians(60))
                self.assertAlmostEqual(g["line"], limit - g["back"])
        # Without a claw the foremost part behind the fingers keeps 25 % of the diameter to the body.
        reach = DEFAULT_TCP_OFFSET[0] - native.robot().front("right")
        self.assertAlmostEqual(reach, 0.038)  # the camera housing, the palm is at 41 mm
        for width in (0.03, 0.06, 0.0758, 0.09, 0.1):
            self.item["size"] = (width, width, 0.22)
            level = next(g for g in self.spread("right") if g["pitch"] == 0)
            self.assertAlmostEqual(level["back"], max(0, 0.75 * width - reach))
        # The claw only steadies the body. However wide it is, the hand may come in level.
        for width in (0.06, 0.075, 0.08):
            self.item["size"] = (width, width, 0.22)
            self.assertEqual(self.spread("left")[0]["pitch"], 0)
        self.assertGreater(sum(g["pitch"] == 0 for g in self.spread("left")), 100)

    def test_bands_are_relative_to_the_body_centre_and_supply_their_own_width(self):
        center = np.array(self.item["center"])
        bands = ((-.11, -.03, .07), (.025, .11, .042))
        choices = native.robot().grasps("right", DEFAULT_TCP_OFFSET, "cylinder", center, np.array(self.item["size"]),
                                        0, 0, 0, bands)
        self.assertEqual({g["width"] for g in choices}, {.07, .042})
        for g in choices:
            z = g["point"][2] - center[2]
            self.assertTrue(any(lo <= z <= hi and width == g["width"] for lo, hi, width in bands))

    def test_observed_contact_band_survives_an_unknown_bottom_but_width_is_required(self):
        self.frame.world = SimpleNamespace(held={}, stroke=.0975)
        self.frame.row[6] = 1
        self.item["size"] = (.12, .12, .2)
        self.item["geometry"] = geometry = SimpleNamespace(
            shape="cylinder", grasp_bands=((-0.05, 0.045, .066),), missing=("bottom",)
        )
        target = self.planner.goal(self.frame, "O1", "left").grasp
        self.assertEqual(target.grasp_bands, geometry.grasp_bands)
        geometry.missing = ("width",)
        with self.assertRaisesRegex(ValueError, "夹持宽度"):
            self.planner.goal(self.frame, "O1", "left")

    def test_station_registry_is_read_only_and_never_joins_motion(self):
        device = SimpleNamespace(
            cameras=None, live=True, shake_recipe=None, state=lambda: np.zeros(14), graph=Mock()
        )
        robot = Robot(device, "offline", Event(), None, Mock(), Mock())
        task = StationTask("offline", robot)
        kernel = Mock()
        kernel.run.return_value = SimpleNamespace(error=None, stopped=False, restarted=False)
        with patch("x1_rua.station.task.Motion") as motion:
            motion.return_value.scene = self.scene
            motion.return_value.planner = self.planner
            task.setup(kernel, robot)
        robot.api.freeze(task.enabled_tools)
        self.assertNotIn("grasp_pose", task.enabled_tools)
        self.assertEqual(robot.api.resolve("find", (), {}).effect, Effect.OBSERVE)
        device.state = Mock(side_effect=AssertionError("unexpected feedback read"))
        self.scene.held, self.scene.tilts, self.scene.homes = {}, {}, {}
        self.scene.last_homes = {}
        self.scene.robot = SimpleNamespace(identify=None, device=SimpleNamespace(state=lambda: np.zeros(14)))
        self.frame.stamp = 0.0
        self.item["label"] = "透明塑料杯"
        self.assertEqual(robot.dispatch("find", ("cup",), {})["id"], "O1")
        task.queues.join.assert_not_called()
        device.graph.shake_planner.assert_not_called()

    def test_missing_or_old_target_cannot_be_grasped(self):
        self.frame.world = SimpleNamespace(held={})
        for key in (None, "missing"):
            with self.assertRaises(ValueError):
                self.planner.goal(self.frame, key, "left")
        self.item.update(visible=False, remembered=True)
        with self.assertRaises(ValueError):
            self.planner.goal(self.frame, "O1", "left")

    def test_a_grasp_closes_until_the_body_is_felt_and_an_opening_asked_for_is_kept(self):
        motion = object.__new__(Motion)
        sent = []
        motion.scene = SimpleNamespace(held={}, contact={}, frame=self.frame)
        motion.watch, motion.handled = SimpleNamespace(opening=set()), {}
        motion._between_pads = lambda arm: []
        motion._confirm = lambda goals, *_: {arm: SimpleNamespace(goal=goal) for arm, goal in goals.items()}

        def run_path(_, goals):
            if isinstance(goals["left"], Closing):
                goals["left"].felt, goals["left"].steps = True, [0.44]
            sent.append(goals["left"])
            return 1

        motion.robot = SimpleNamespace(felt=set(), run_path=run_path, state=lambda: {"left": SimpleNamespace(gripper=1.0)})
        for label, threshold, hold_m in (("shaker", 0.8, 0.004), ("塑料杯", 0.6, 0.003), ("瓶子", 0.6, 0.003)):
            self.item["label"] = label
            self.assertEqual(motion._grips({"left": (None, "O1")})["left"].goal, 0.44)
            self.assertEqual((sent[-1].threshold, sent[-1].hold_m), (threshold, hold_m))
        self.assertEqual(motion.robot.felt, {"left"})  # less resistance will do from now on
        self.assertEqual(motion._grips({"left": (0.4, None)})["left"].goal, 0.4)
        self.assertEqual((len(sent), sent[-1], motion.robot.felt), (4, 0.4, set()))

    def test_closed_gripper_blocks_trial_only_and_stale_target_cannot_execute(self):
        self.frame.row = np.zeros(14)
        self.frame.world = SimpleNamespace(held={"right": ("other", np.eye(4), (.05, .05, .1))}, stroke=None)
        motion = object.__new__(Motion)
        motion.jobs, motion.tickets, motion.stats = {}, {}, []
        motion.scene, motion.planner = self.scene, self.planner
        motion.abort = Event()
        motion.coordinator = SimpleNamespace(sent={})
        self.scene.frame, self.scene.held, self.scene.contact = self.frame, {}, {}
        motion.robot = self.planner.robot
        motion.robot.pose.return_value = np.eye(4)
        motion.env = SimpleNamespace(state=lambda: self.frame.row)
        trial = motion.goto("left", key="O1", dry_run=True)
        self.assertFalse(trial["feasible"])
        self.assertIn("83.0 mm", trial["reason"])
        self.assertIn("由工具决定位姿", motion_error(motion, path="swing"))
        motion.robot.run_path.assert_not_called()

    def test_a_given_angle_is_kept_and_a_box_is_taken_on_its_sides(self):
        np.testing.assert_allclose([np.degrees(g["yaw"]) for g in self.spread("right", yaw=20)], 20)
        np.testing.assert_allclose([np.degrees(g["pitch"]) for g in self.spread("right", pitch=70)], 70)
        self.item["shape"] = "box"
        self.assertEqual({round(np.degrees(g["yaw"])) % 90 for g in self.spread("right")}, {0})

    def test_positions_are_arrays_and_calls_carry_plain_numbers(self):
        obj = TrackedObject(Mock(return_value=dict(self.item, id="O1", top=None)), dict(self.item, id="O1"))
        home = obj.center.copy()
        np.testing.assert_allclose(home + [0, 0, 0.1], [0.62, 0.18, 0.34])
        self.assertIsNone(obj.top)
        robot = object.__new__(Proxy)
        robot._call = Mock(return_value={"feasible": False, "nearest": [0.5, 0.0, 0.3], "top": None})
        trial = robot.goto("left", home, dry_run=True)
        self.assertEqual(robot._call.call_args.args[1], ("left", [0.62, 0.18, 0.24]))
        self.assertIsInstance(trial.nearest, np.ndarray)
