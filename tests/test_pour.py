"""The pour tool on an arm that only exists here. Real kinematics, no ROS, planning node, devices or simulator."""

import unittest
from threading import Event
from time import monotonic
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from rua_harness.kernel.host import CallFailed
from scipy.spatial.transform import Rotation

from tests.test_grasp_tool import Fixture
from x1_rua.config import ARMS, HZ
from x1_rua.l0 import motion
from x1_rua.l0.device import Paused
from x1_rua.l0.geometry import World, fixed_box
from x1_rua.l0.joint_planner import _rate_ratio
from x1_rua.l0.planner import Planner
from x1_rua.l1.object_geometry import geometry_from_item
from x1_rua.l1.robot import joints
from x1_rua.station import pour
from x1_rua.station.coordinator import Retraced
from x1_rua.station.scene import body_state
from x1_rua.tasks.cocktail.poses import pose

TABLE = fixed_box("table", [0.7, 0, 0.07], [0.8, 1.4, 0.09])  # its top is at 0.115
TALL, LOW = (0.075, 0.075, 0.21), (0.066, 0.066, 0.12)
SAG = np.radians([0, -0.8, 0, -1.6, 0, 0])


def angle(a, b):
    return abs((np.degrees(a - b) + 180) % 360 - 180)


class VesselTests(unittest.TestCase):
    def test_local_turn_and_placed_turn_have_the_same_grip_path(self):
        grip = pose([-.031, .012, .019], Rotation.from_rotvec([.02, -.03, .37]).as_matrix())
        source = pour.Vessel(grip, .21, np.eye(3), np.zeros(3), -1.4, .038, radius=.038)
        cup = pour.Vessel(None, .12, np.eye(3), np.zeros(3), radius=.033)
        for limit, off, yaw in ((pour.DEFAULT_TILT, .1, -.8), (pour.FULL, 0., 1.2),
                                (pour.METERED, -.1, -2.), (pour.METERED, .2, .6)):
            layout = next(pour.relative_turns(source, cup, off, limit))
            rotation = Rotation.from_rotvec(pour.UP * (yaw - off - source.spout)).as_matrix()
            rim = np.array([.67, .09, .26])
            actual = layout.poses(source, rim, yaw, rotation)
            expected = pour.turn(source, rotation, rim, yaw, 0., limit, layout.above, off, limit=limit)
            np.testing.assert_allclose([pose(*p) for p in actual], [pose(*p) for p in expected], atol=1e-12)

    def test_near_rim_at_the_lift_transition_rules_out_low_turns_before_ik(self):
        # Measured envelopes from the 20:00 run. The closest approach falls between the regular samples.
        source = pour.Vessel(np.eye(4), .21455, np.eye(3), np.zeros(3), -1.7, .04255, radius=.04255)
        cup = pour.Vessel(np.eye(4), .0887, np.eye(3), np.zeros(3), radius=.05222)
        heights = [t.above for t in pour.relative_turns(source, cup, 0., pour.METERED)]
        self.assertEqual(heights, [.07, .075, .08, .085, .09])
        with patch.object(pour, "ABOVE", (.06, .065)), patch.object(motion, "inverse") as inverse:
            with self.assertRaisesRegex(ValueError, "容器间距不足"):
                next(pour.places(np.zeros(14), TABLE, source, cup, lambda: False, limit=pour.METERED))
            inverse.assert_not_called()

    def test_workspace_search_alternates_heights_even_when_the_first_is_unreachable(self):
        source = pour.Vessel(np.eye(4), .18, np.eye(3), np.zeros(3), -1.5, .03, radius=.03)
        cup = pour.Vessel(None, .12, np.eye(3), np.array([.6, .1, .2]), radius=.03)
        tried = []

        def inverse(arm, seed, point, rotation):
            tried.append(point[2])
            return []

        with patch.object(motion, "inverse", inverse):
            list(pour.places(np.zeros(14), TABLE, source, cup, lambda: len(tried) == len(pour.ABOVE)))
        np.testing.assert_allclose(np.diff(tried), np.diff(pour.ABOVE))

    def test_righting_keeps_the_jet_over_the_rim_then_withdraws_horizontally(self):
        rim = np.array([0.60, -0.04, 0.23])
        for height, direction in ((0.15, 0.0), (0.21, 1.3), (0.27, -2.1)):
            vessel = pour.Vessel(np.eye(4), height, np.eye(3), np.zeros(3), direction, 0.04)
            path = pour.turn(vessel, np.eye(3), rim, direction, pour.METERED, pour.CHECK, limit=pour.METERED)
            for center, rot in path:
                lip = center + rot @ [0.04 * np.cos(direction), 0.04 * np.sin(direction), height / 2]
                velocity = vessel.jet_m_s * rot[:, 2]
                flight = max(np.roots([-pour.GRAVITY / 2, velocity[2], lip[2] - rim[2]]))
                np.testing.assert_allclose(lip[:2] + velocity[:2] * flight, rim[:2], atol=1e-8)
            side = pour.turn(vessel, np.eye(3), rim, direction, pour.CHECK, 0, limit=pour.METERED)
            centers = np.array([c for c, _ in side])
            np.testing.assert_allclose(centers[0], path[-1][0])
            np.testing.assert_allclose(centers[:, 2], centers[0, 2])
            distances = np.linalg.norm(centers[:, :2] - rim[:2], axis=1)
            self.assertTrue(np.all(np.diff(distances) > 0))
            self.assertAlmostEqual(distances[-1] - distances[0], height / 2)

    def test_the_spout_turns_with_the_hand(self):
        vessel = pour.Vessel(np.eye(4), 0.2, np.eye(3), np.zeros(3), np.radians(-130))
        for direction, twist, off in vessel.ways():
            self.assertAlmostEqual(direction, np.radians(-130) + twist + off)
            self.assertLessEqual(abs(np.degrees(off)), 15)

    def test_a_round_mouth_is_poured_over_any_side(self):
        ways = pour.Vessel(np.eye(4), 0.2, np.eye(3), np.zeros(3)).ways()
        self.assertEqual({off for *_, off in ways}, {0})
        self.assertEqual(len({direction for direction, *_ in ways}), 12)

    def test_the_modelled_jet_from_the_actual_lip_crosses_the_cup_center(self):
        rim = np.array([0.64, 0.08, 0.24])
        pouring = (np.pi / 2 + pour.FULL) / 2
        for degrees, skew, speed in ((-104, 0, 0.245), (33, 12, 0.15), (142, -6, 0.32)):
            direction, off = np.radians([degrees, skew])
            source = pour.Vessel(np.eye(4), 0.2, np.eye(3), np.zeros(3), direction - off, 0.04, speed)
            center, rot = pour.turn(source, np.eye(3), rim, direction, 0, pouring, 0.08, off)[-1]
            lip = center + rot @ [0.04 * np.cos(source.spout), 0.04 * np.sin(source.spout), 0.1]
            velocity = speed * rot[:, 2]
            flight = max(np.roots([-pour.GRAVITY / 2, velocity[2], lip[2] - rim[2]]))
            np.testing.assert_allclose(lip[:2] + velocity[:2] * flight, rim[:2], atol=1e-8)

    def test_the_spout_is_known_from_the_hand_after_it_has_turned(self):
        turned = Rotation.from_euler("zx", [40, 3], degrees=True).as_matrix()
        plan = SimpleNamespace(fk=lambda arm, q: pose([0.5, 0, 0.4], turned))
        with patch.object(pour, "FLANGE_TCP", np.eye(4)):
            vessel = pour.Vessel.held(plan, "left", np.zeros(14), ("O1", np.eye(4), TALL), np.radians(-130))
        self.assertLess(angle(vessel.spout, np.radians(-90)), 0.5)
        np.testing.assert_allclose(vessel.upright[:, 2], [0, 0, 1], atol=1e-9)


class PourTests(Fixture):
    """Both hands hold something. The arms go where they are sent, but hang lower."""

    def setUp(self):
        super().setUp()
        m, self.kin = self.motion, Planner()
        self.sent, self.phases, self.known = [], [], {"seconds": 1}
        self.goals = {}
        for arm, at in (("left", [0.55, 0.22, 0.32]), ("right", [0.55, -0.12, 0.26])):
            self.goals[arm] = self.kin.solve(arm, np.zeros(6), np.array(at), np.eye(3))
        self.commanded = {arm: q + SAG for arm, q in self.goals.items()}
        m.coordinator = SimpleNamespace(sent=self.commanded, went={})
        self.behind = np.zeros(6)  # how far the left arm stays behind on top of the sag
        items = {
            "O1": {"label": "壶", "size": TALL, "visible": False}, "O2": {"label": "杯子", "size": LOW, "visible": False},
        }
        held = {"left": ("O1", self.held("left"), TALL), "right": ("O2", self.held("right"), LOW)}
        self.frame = SimpleNamespace(items=items, raw="picture", world=World(TABLE, (), None, held))
        m.scene.held, m.scene.frame, m.scene.held_bodies = held, self.frame, self.bodies
        m.scene.current = Mock(side_effect=lambda after=0.0: self.frame)
        m.scene.observe_feature = Mock()
        status = SimpleNamespace(holding=True)
        self.camera = SimpleNamespace(seen=lambda: (self.exposure(), self.state()))
        device = SimpleNamespace(state=self.state, station_phase=self.phases.append, cameras=self.camera)
        self.enterContext(patch.object(pour, "robot_pixels", return_value=np.zeros((1, 1), bool)))
        self.rim = self.enterContext(patch.object(pour, "held_rim", side_effect=lambda raw, top, *_: top))
        m.robot = SimpleNamespace(
            plan=self.kin, device=device, cancel=m.robot.cancel, log=Mock(), state=lambda: dict.fromkeys(ARMS, status),
            records=SimpleNamespace(turn=2), run_path=self.run_path, wait=Mock(), check_fill=None,
            pose=lambda arm, row: self.kin.fk(arm, joints(row, arm)),
        )
        m.env, m.moveit = device, SimpleNamespace(check_path=self.check, plan=Mock(side_effect=self.straight))
        node = SimpleNamespace(review=lambda row, world, rows, **_: motion.Motion(rows, clearance=0.05, between=0.05))
        for change in (
            patch.object(motion, "planner", lambda: node), patch.object(m, "vessel", lambda key: self.known),
        ):
            change.start()
            self.addCleanup(change.stop)
        m.scene.pickup_items = {
            arm: {"center": self.body(arm, self.goals[arm])["center"] - np.array([0, 0, 0.08]),
                  "size": held[arm][2]} for arm in ARMS
        }
        self.tool = pour.Pour(m)

    @staticmethod
    def exposure(level=None):
        t = monotonic()
        return SimpleNamespace(received=t, stamp=t, level=level, depth_source="lingbot", depth=np.ones((1, 1)))

    def test_nothing_is_poured_before_both_vessels_are_lifted(self):
        self.motion.scene.pickup_items["right"]["center"] += [0, 0, 0.08]
        with self.assertRaisesRegex(ValueError, "right 手里的杯子还立在原处"):
            self.tool("left", "O2")
        self.assertEqual(self.sent, [])

    def test_held_rim_is_measured_after_approach_and_moves_the_entire_turn(self):
        initial = self.motion.scene.held["right"][1].copy()
        shift = np.array([.038, -.007, .004])

        def measure(raw, top, *_):
            self.assertEqual(len(self.sent), 1)
            np.testing.assert_allclose(top, self.bodies(self.state())["O2"]["top"])
            return top + shift

        self.rim.side_effect = measure
        with patch.object(pour, "turn", wraps=pour.turn) as turn:
            self.tool("left", "O2")
        self.rim.assert_called_once()
        feature = self.motion.scene.observe_feature.call_args
        self.assertEqual((feature.args[0], feature.kwargs["name"]), ("O2", "rim"))
        self.assertEqual(feature.kwargs["stamp"], self.rim.call_args.args[0].stamp)
        self.assertEqual(feature.kwargs["camera"], "head")
        self.assertTrue(all(set(paths) == {"left"} for paths in self.sent[1:]))
        np.testing.assert_allclose(self.motion.scene.held["right"][1], initial)
        for call in turn.call_args_list[-3:]:  # full review, pretilt, final tilt
            np.testing.assert_allclose(call.args[2], self.rim.call_args.args[1] + shift, atol=1e-6)

    def test_corrected_turn_prefers_room_for_the_measured_approach_error(self):
        job = pour.Job("left", "O1", "O2", {}, "right", None, receiver=self.frame.world.held["right"],
                       tracking_error=.011)
        choices = [pour.Place({}, np.eye(3), 0., 0., h, h, ()) for h in (.065, .07, .08)]
        for gaps, expected in [((.016, .023, .027), 2), ((.016, .021, .018), 1)]:
            paths = [motion.Motion({}, clearance=g, between=g) for g in gaps]
            with patch.object(pour, "places", return_value=iter(choices)), patch.object(self.tool, "_tilt", side_effect=paths):
                place, _ = self.tool._choose(job, self.frame, self.state())
                self.assertEqual((place.above, place.between), (choices[expected].above, gaps[expected]))

    def test_rejected_turn_reports_the_limiting_pair_even_when_the_environment_is_nearer(self):
        profile = (.033, .027, .03, .033)
        geometry = geometry_from_item({"shape": "cylinder", "size": LOW, "wall_profile": profile})
        self.frame.world.models["O2"] = SimpleNamespace(geometry=geometry)
        self.motion.moveit.between_pair = Mock(return_value="left_arm_gripper_right_link / O2")
        trace = motion.trace

        def review(row, world, knots, **options):
            if len(self.sent) == 2:
                self.assertIs(world.models["O2"].geometry, geometry)
                return motion.Motion(knots, clearance=.011, between=.01395, nearest="环境点云 / left_arm_link5")
            return trace(row, world, knots, **options)

        with patch.object(motion, "trace", side_effect=review), self.assertRaises(CallFailed) as error:
            self.tool("left", "O2")
        self.assertIn("left_arm_gripper_right_link / 杯子 最小 13.95 mm，要求至少 15 mm", str(error.exception))
        self.assertNotIn("相撞", str(error.exception))
        self.assertEqual(len(self.sent), 3)
        self.assertIs(self.frame.world.models["O2"].geometry, geometry)

    def test_unseen_held_rim_ends_at_the_ready_pose(self):
        self.rim.side_effect = None
        self.rim.return_value = None
        with self.assertRaisesRegex(CallFailed, "未确认杯口"):
            self.tool("left", "O2")
        self.assertEqual((len(self.sent), self.phases), (1, []))

    def test_pre_arrival_frame_cannot_supply_the_rim(self):
        old = self.camera.seen()
        self.camera.seen = lambda: old
        with self.assertRaisesRegex(CallFailed, "LingBot"):
            self.tool("left", "O2")
        self.rim.assert_not_called()
        self.assertEqual(len(self.sent), 1)

    def test_sensor_depth_cannot_supply_the_held_rim(self):
        self.camera.seen = lambda: (SimpleNamespace(received=monotonic(), depth_source="sensor"), self.state())
        with self.assertRaisesRegex(CallFailed, "LingBot"):
            self.tool("left", "O2")
        self.rim.assert_not_called()
        self.assertEqual(len(self.sent), 1)

    def test_level_reading_tracks_the_corrected_receiver(self):
        gauge = self.readings(0.2, final=(0.69, 0.70, 0.71))
        shift = np.array([.023, .003, 0])
        self.rim.side_effect = lambda raw, top, *_: top + shift
        self.tool("left", "O2", level=.7, seconds=.4)
        expected = np.array(self.bodies(self.state())["O2"]["center"]) + shift
        np.testing.assert_allclose(gauge.call_args.args[1], expected, atol=1e-6)
        np.testing.assert_allclose(gauge.return_value.fraction.call_args.args[1], expected, atol=1e-6)

    def held(self, arm):
        """The body stands upright in the hand, its middle a little below the TCP."""
        tcp = self.kin.fk(arm, self.goals[arm])
        flange = tcp @ np.linalg.inv(pour.FLANGE_TCP)
        return np.linalg.inv(flange) @ pose(tcp[:3, 3] - [0, 0, 0.02])

    def state(self):
        row = np.full(14, 0.4)
        for arm in ARMS:
            joints(row, arm)[:] = self.commanded[arm] - SAG - (self.behind if arm == "left" else 0)
        return row

    def bodies(self, row):
        return {held[0]: self.body(arm, joints(row, arm)) for arm, held in self.motion.scene.held.items()}

    def body(self, arm, q):
        _, local, size = self.motion.scene.held[arm]
        return body_state(local, size, self.kin.fk(arm, q) @ np.linalg.inv(pour.FLANGE_TCP))

    def run_path(self, paths, grips=None):
        for arm, rows in paths.items():
            np.testing.assert_allclose(rows[0], self.commanded[arm], atol=1e-6)  # no arm loses the support it has
            self.commanded[arm] = rows[-1]
            self.motion.coordinator.went[arm] = [-SAG] * len(rows)
        self.sent.append(paths)
        return max(map(len, paths.values()))

    @staticmethod
    def check(world, row, paths, **_):
        return SimpleNamespace(ok=True, reason="", between=0.05, clearance=0.05, pair=())

    @staticmethod
    def straight(row, world, goals, **_):
        way = np.linspace(0, 1, 50)[:, None]
        now = {arm: joints(row, arm) for arm in goals}
        return motion.Motion({arm: now[arm] + way * (goal.joints[0] - now[arm]) for arm, goal in goals.items()})

    def tilts(self):
        return [max(self.body("left", q - SAG)["tilt"] for q in paths["left"]) for paths in self.sent]

    def assert_faster_return(self, ready, path):
        outward = np.vstack((ready[:-1], path[:path.turn + 1]))
        back = path[path.turn + 1:]
        self.assertEqual(3 * len(back), 2 * (len(outward) - 1))
        np.testing.assert_array_equal(back[1::2], outward[-4::-3])
        np.testing.assert_allclose(back[::2], (outward[-2::-3] + outward[-3::-3]) / 2)
        self.assertLessEqual(_rate_ratio(np.vstack((outward[0], outward, back, back[-1]))), 1)

    def test_default_reverses_at_85_degrees_in_one_stream_without_reading_fill(self):
        self.known.update(spout_deg=-100, seconds=3)
        self.motion.robot.check_fill = Mock()
        with patch.object(pour, "Level") as gauge:
            result = self.tool("left", "O2")
        gauge.assert_not_called()
        self.motion.robot.check_fill.assert_not_called()
        self.motion.robot.wait.assert_not_called()
        self.assertEqual((result["seconds"], result["level"]), (0, None))
        self.assertIn("未停留", result["message"])
        self.assertIn("85°", result["message"])
        self.assertIn("1.5 倍", result["message"])
        self.assertEqual(self.phases, ["pour"])
        _, ready, sweep = self.sent
        path = sweep["left"]
        peak = path.turn
        self.assertAlmostEqual(self.body("left", path[peak] - SAG)["tilt"], 85, delta=0.1)
        self.assertFalse(np.array_equal(path[peak], path[peak + 1]))
        self.assert_faster_return(ready["left"], path)
        axis = (np.linalg.inv(pour.FLANGE_TCP) @ self.motion.scene.held["left"][1])[:3, 2]

        def cruise(rows):
            angles = np.arccos([self.kin.fk("left", q - SAG)[2, :3] @ axis for q in rows])
            speed = np.degrees(np.diff(angles)) * HZ
            return speed[len(speed) // 4 : -len(speed) // 4]

        rate = np.mean(cruise(ready["left"]))
        np.testing.assert_allclose(cruise(ready["left"]), rate, atol=.02)
        np.testing.assert_allclose(cruise(path[:peak + 1]), rate, atol=.02)
        join = peak + 2 * peak // 3
        for segment in (path[peak:join + 1], path[join:]):
            np.testing.assert_allclose(cruise(segment), -1.5 * rate, atol=.02)
        self.assertLess(self.body("left", path[-1] - SAG)["tilt"], 1)

    def test_the_spout_pours_into_the_middle_and_the_vessel_comes_back_the_way_it_went(self):
        self.known["spout_deg"] = -100
        result = self.tool("left", "O2", seconds=1)
        self.assertEqual(result["seconds"], 1)
        self.assertLessEqual(abs(result["spout_off_deg"]), 15)
        there, ready, full, back = self.sent
        self.assertEqual(set(there), set(ARMS))
        self.assertEqual([set(paths) for paths in (ready, full, back)], [{"left"}] * 3)
        np.testing.assert_allclose(back["left"][::-1], np.vstack((ready["left"], full["left"])))
        self.assertEqual([round(t) for t in self.tilts()][1:4], [75, 102, 102])
        lowest = self.body("left", full["left"][-1] - SAG)
        cup = self.body("right", self.commanded["right"] - SAG)
        above = np.subtract(lowest["top"], cup["top"])
        self.assertAlmostEqual(above[2], pour.ABOVE[0], delta=0.002)
        self.assertLess(np.linalg.norm(above[:2]), 0.04)
        # The mouth has moved towards the side the spout is on.
        _, local, _ = self.motion.scene.held["left"]
        body = self.kin.fk("left", full["left"][-1] - SAG) @ np.linalg.inv(pour.FLANGE_TCP) @ local
        down = body[:3, :3].T @ [0, 0, -1]
        self.assertLess(angle(np.arctan2(down[1], down[0]), np.radians(-100)), 15)
        self.assertEqual(self.phases, ["pour"])
        self.assertEqual(self.motion.done, ["T2 · left 倒入 杯子，1 秒"])

    def behind_after(self, number, degrees):
        """The wrist of the left arm stays behind once this many motions have run."""
        run = self.run_path

        def run_path(paths, grips=None):
            run(paths)
            self.behind = np.radians([0, 0, 0, 0, 0, degrees]) if len(self.sent) >= number else self.behind

        self.motion.robot.run_path = run_path

    def test_a_loaded_wrist_that_stays_behind_still_pours_without_a_jump(self):
        self.behind_after(2, 8)  # as measured on the robot. run_path checks that every path goes on from the last command
        self.assertEqual(self.tool("left", "O2")["seconds"], 0)
        path = self.sent[2]["left"]
        self.assertIsInstance(path, Retraced)
        self.assertEqual(path.off.shape, path.shape)
        self.assert_faster_return(self.sent[1]["left"], path)

    def test_a_wrist_that_is_held_back_is_named_and_nothing_flows(self):
        self.behind_after(2, 14)
        with self.assertRaisesRegex(CallFailed, r"还没倒出，容器已扶正。left 第 6 关节差 1\d\.\d°.*上限 10°"):
            self.tool("left", "O2")
        self.assertEqual((len(self.sent), self.phases), (3, []))

    def test_a_standing_vessel_stays_where_it_is(self):
        self.motion.scene.held.pop("right")
        self.frame.world = World(TABLE, (), None, dict(self.motion.scene.held))
        self.frame.items["O2"] |= {"visible": True, "center": (0.60, 0.05, 0.175)}
        self.tool("left", "O2")
        self.assertTrue(all(set(paths) == {"left"} for paths in self.sent))
        path = self.sent[2]["left"]
        top = np.array(self.body("left", path[path.turn] - SAG)["top"])
        self.assertAlmostEqual(top[2], 0.235 + pour.ABOVE[0], delta=0.002)

    def test_measured_spout_and_standing_rim_reach_the_checked_path(self):
        self.motion.scene.held.pop("right")
        self.frame.world = World(TABLE, (), None, dict(self.motion.scene.held))
        self.frame.items["O2"] |= {"visible": True, "center": (0.60, 0.05, 0.175), "depth_source": "lingbot"}
        self.frame.raw = SimpleNamespace(pose=pose([0.2, 0, 0.52]), stamp=monotonic())
        self.frame.world.models["O2"] = SimpleNamespace(
            geometry=geometry_from_item({"shape": "cylinder", "size": LOW}), rotation=np.eye(3),
            center=self.frame.items["O2"]["center"])
        self.frame.row = self.state()
        self.known["spout_feature"] = "strainer"
        self.motion.scene.pickup_items["left"]["spout"] = (-100., "")
        rim = np.array([0.60, 0.054, 0.23])
        with patch.object(pour, "rim_center", return_value=rim) as read:
            result = self.tool("left", "O2")
        read.assert_called_once_with(self.frame.raw, self.frame.items["O2"])
        np.testing.assert_allclose(self.motion.scene.observe_feature.call_args.kwargs["local_xyz"], [0., .004, .055])
        self.assertEqual(result["spout_off_deg"], 0)
        _, ready, sweep = self.sent
        path = sweep["left"]
        top = self.body("left", path[path.turn] - SAG)["top"]
        self.assertAlmostEqual(top[2], rim[2] + pour.ABOVE[0], delta=0.002)
        self.assert_faster_return(ready["left"], path)

    def test_an_in_hand_turn_is_taken_up_by_the_lip_offset_then_the_wrist(self):
        self.frame.row = self.state()
        job = pour.Job("left", "O1", "O2", {}, "right", np.radians(-100))
        source, _ = self.tool._vessels(job, self.frame, self.frame.row)
        place = pour.Place({}, source.upright, source.spout, 0., 0.08, 0., ())
        for observed, offset, roll in ((-100, 0, 0), (-106, 6, 0), (-80, -12, 8), (-122, 12, -10)):
            adjusted, correction = place.corrected(np.radians(observed) - job.spout)
            self.assertAlmostEqual(np.degrees(adjusted.off), offset)
            self.assertAlmostEqual(np.degrees(correction), roll)
            path = pour.turn(source, adjusted.rotation, np.zeros(3), adjusted.direction,
                             pour.READY, pour.FULL, adjusted.above, adjusted.off, correction)
            rot = path[-1][1] @ source.tcp[:3, :3].T
            down = rot.T @ [0, 0, -1]
            self.assertLess(angle(np.arctan2(down[1], down[0]), np.radians(observed + offset)), 0.01)

    def test_the_right_arm_pours_as_well(self):
        self.tool("right", "O1")
        self.assertEqual([set(paths) for paths in self.sent[1:]], [{"right"}] * 2)
        self.assert_faster_return(self.sent[1]["right"], self.sent[2]["right"])

    def interrupt_after(self, ticks, reason="用户插话"):
        """The request comes while it flows."""
        waited = []

        def wait(n):
            waited.append(n)
            if sum(waited) >= ticks:
                self.motion.interrupt(reason)

        self.motion.robot.wait = wait
        return waited

    def test_a_stop_while_it_flows_rights_the_vessel_first(self):
        waited = self.interrupt_after(0.4 * HZ)
        with self.assertRaisesRegex(CallFailed, "已倒 0.4 秒，容器已扶正.*用户插话"):
            self.tool("left", "O2", seconds=3)
        self.assertEqual(sum(waited), 0.4 * HZ)
        self.assertEqual(len(self.sent), 4)  # upright, and nothing after that
        self.assertLess(self.body("left", self.commanded["left"] - SAG)["tilt"], 1)
        self.assertTrue(self.motion.abort.is_set())
        self.assertIn("已倒 0.4 秒", self.motion.done[-1])

    def test_a_stop_before_it_flows_rights_the_vessel_too(self):
        run = self.run_path

        def run_path(paths, grips=None):
            run(paths)
            if len(self.sent) == 2:
                self.motion.interrupt("没夹牢")

        self.motion.robot.run_path = run_path
        with self.assertRaisesRegex(CallFailed, "还没倒出，容器已扶正。没夹牢"):
            self.tool("left", "O2")
        self.assertEqual((len(self.sent), self.phases), (3, []))  # nothing flowed
        self.assertLess(self.body("left", self.commanded["left"] - SAG)["tilt"], 1)

    def break_off(self, *at):
        """The motions with these numbers fail half way."""
        run, count = self.run_path, []

        def run_path(paths, grips=None):
            count.append(1)
            if len(count) not in at:
                return run(paths)
            run({arm: rows[: len(rows) // 2] for arm, rows in paths.items()})
            raise RuntimeError("left 关节反馈时间戳未更新")

        self.motion.robot.run_path = run_path

    def test_an_error_while_it_tilts_rights_the_vessel_from_where_it_stopped(self):
        for number, poured in ((2, "还没倒出"), (3, "可能已倒出一些")):
            self.sent.clear()
            self.break_off(number)
            with self.assertRaisesRegex(CallFailed, f"{poured}，容器已扶正.*时间戳未更新"):
                self.tool("left", "O2")
            tilted, back = self.sent[-2:]
            np.testing.assert_allclose(back["left"][0], tilted["left"][-1])  # no jump
            self.assertLess(self.body("left", self.commanded["left"] - SAG)["tilt"], 1)
            self.assertFalse(self.motion.guarded)

    def test_a_vessel_that_cannot_be_righted_is_told_as_tilted(self):
        self.break_off(3, 4)
        with self.assertRaisesRegex(CallFailed, "可能已倒出一些，left 手里的壶仍倾斜.*pitch=0, roll=0"):
            self.tool("left", "O2")

    def test_error_on_return_continues_to_upright_without_repeating_the_peak(self):
        def interrupt_return(paths, grips=None):
            if len(self.sent) != 2:
                return self.run_path(paths)
            path = paths["left"]
            self.tail = path[path.turn + 10:]
            self.run_path({"left": path[:path.turn + 11]})
            raise RuntimeError("反馈中断")

        self.motion.robot.run_path = interrupt_return
        with self.assertRaisesRegex(CallFailed, "已扶正.*反馈中断"):
            self.tool("left", "O2")
        np.testing.assert_array_equal(self.sent[-1]["left"], self.tail)

    def test_esc_stops_it_where_it_is(self):
        def run_path(paths, grips=None):
            if len(self.sent) == 2:
                raise Paused()
            return self.run_path(paths)

        self.motion.robot.run_path = run_path
        with self.assertRaises(CallFailed):
            self.tool("left", "O2")
        self.assertEqual(len(self.sent), 2)

    def test_no_separate_lift_back_along_the_approach(self):
        self.motion.way_back = Mock()
        self.tool("left", "O2")
        self.motion.way_back.assert_not_called()
        self.assertIsInstance(self.sent[-1]["left"], Retraced)
        np.testing.assert_allclose(self.commanded["left"], self.sent[0]["left"][-1])

    def test_how_long(self):
        self.known = {"seconds": 4, "ml_per_s": 10}
        for call, seconds in (({}, 4), ({"seconds": 2}, 2), ({"ml": 30}, 3)):
            self.assertEqual(self.tool._seconds("壶", self.known, **{"seconds": None, "ml": None} | call), seconds)
        self.known = {}
        self.assertEqual(self.tool._seconds("壶", {}, None, None), pour.DRAIN_S)
        with self.assertRaisesRegex(ValueError, "没有壶的实测流量"):
            self.tool("left", "O2", ml=30)
        with self.assertRaisesRegex(ValueError, "只能选一项"):
            self.tool("left", "O2", ml=30, seconds=2)
        self.assertEqual(self.sent, [])

    def readings(self, initial=None, *, final=(None, None, None)):
        """The depth stream arrives before a full scene. Each final scene is a distinct exposure."""
        results = iter(final)
        self.known["seconds"] = 3
        self.motion.robot.emit = Mock()
        self.motion.robot.pour_log = Mock()
        self.camera.seen = lambda: (self.live, self.state())

        def scene(after=0):
            t = monotonic()
            level = next(results) if self.sent and isinstance(self.sent[-1]["left"], Retraced) else initial
            self.frame.raw = SimpleNamespace(received=t, stamp=t, level=level)
            self.frame.row, self.frame.received = self.state(), t
            if after and len(self.sent) == 1:
                self.expose(initial)
            return self.frame

        def run(paths):
            self.run_path(paths)
            self.expose(initial)

        self.motion.scene.current.side_effect = scene
        self.motion.robot.run_path = run
        made = self.enterContext(patch.object(pour, "Level"))
        made.return_value.flowing = False
        made.return_value.flow_state = "clear"
        made.return_value.diagnostics = {"method": "unknown"}
        made.return_value.fraction.side_effect = lambda raw, *_: raw.level
        return made

    def expose(self, level):
        self.live = self.exposure(level)

    def test_probe_without_fresh_feedback_reverses_after_one_window(self):
        made = self.readings(final=(0.49, 0.70, 0.50))
        result = self.tool("left", "O2", level=0.7)
        self.assertEqual((result["level"], result["seconds"]), (0.50, 0))
        self.assertIn("探流后仍看不清", result["message"])
        self.assertEqual(len(self.sent), 4)
        sweep = self.sent[2]["left"]
        self.assertLessEqual(sweep.back, 1 + 2 * pour.BRAKE)
        self.assertLessEqual(max(self.tilts()), np.degrees(pour.CHECK + pour.STEP))
        self.assertGreater(max(self.tilts()), np.degrees(pour.CHECK))
        self.assertTrue(np.all(np.diff(sweep.at[:sweep.at.argmax()]) > 0))
        self.assertEqual(self.motion.robot.pour_log.return_value.record.call_args_list[0].args[-1]["phase"], "baseline")
        self.assertEqual(self.motion.robot.pour_log.return_value.record.call_args_list[-1].args[-1]["phase"], "final")
        made.assert_called_once()
        _, center, size, axis = made.call_args.args
        self.assertTrue(made.call_args.kwargs["held"])
        self.assertTrue(self.motion.robot.emit.call_args.kwargs["receiver_held"])
        self.assertEqual(size, LOW)
        np.testing.assert_allclose(axis, [0, 0, 1], atol=1e-2)
        np.testing.assert_allclose(center, self.body("right", self.commanded["right"] - SAG)["center"])

    def test_already_filled_cup_is_not_tipped_into(self):
        self.readings(0.74)
        result = self.tool("left", "O2", level=0.7)
        self.assertEqual((result["seconds"], len(self.sent)), (0, 1))
        self.assertFalse(self.phases)

    def test_pulse_with_uncertain_initial_height_does_not_tip(self):
        self.readings()
        self.motion.robot.check_fill = Mock(return_value=None)
        with patch.object(pour, "scale"):
            result = self.tool("left", "O2", level=.7)
        self.assertEqual(result["flow_seen"], 0)
        self.assertIsNone(result["target_reached"])
        self.assertEqual(len(self.sent), 1)

    def test_pulse_without_a_jet_cannot_restart(self):
        self.readings()
        robot = self.motion.robot
        robot.check_fill = Mock(return_value=False)
        with patch.object(pour, "scale"):
            result = self.tool("left", "O2", level=.7)
        self.assertEqual(result["flow_seen"], 0)
        self.assertIsNone(result["target_reached"])
        self.assertEqual(self.phases, ["pour"])
        robot.check_fill.assert_called_once()
        self.assertIsInstance(self.sent[-1]["left"], Retraced)

    def test_interrupt_during_fill_review_cannot_start_a_turn(self):
        self.readings()
        def interrupt(views, target, cancel):
            self.motion.interrupt("用户插话")
            self.assertTrue(cancel.is_set())
            return False

        self.motion.robot.check_fill = interrupt
        with patch.object(pour, "scale"), self.assertRaisesRegex(CallFailed, "用户插话"):
            self.tool("left", "O2", level=.7)
        self.assertEqual(len(self.sent), 1)

    def test_pulse_latches_first_jet_and_only_repeats_after_upright_review(self):
        gauge = self.readings(final=(None,) * 18).return_value
        robot = self.motion.robot
        run = robot.run_path
        answers = iter([False, False, True])
        baseline = object()

        def review(views, target, cancel):
            self.assertIs(views[0], baseline)
            self.assertEqual(target, .7)
            if len(views) == 2:
                self.assertIsInstance(self.sent[-1]["left"], Retraced)
                self.assertLess(self.body("left", self.commanded["left"] - SAG)["tilt"], 1)
            return next(answers)

        def stream(paths):
            path = paths["left"]
            if isinstance(path, pour.LevelPath):
                path.mark_sent(15)
                brake, stopped = path.brake, Event()
                path.brake = lambda: (brake(), stopped.set())
                gauge.flowing, gauge.flow_state = True, "flowing"
                self.expose(None)
                self.assertTrue(stopped.wait(1))
                self.assertEqual(path.back, 17)
                gauge.flowing, gauge.flow_state = False, "clear"
            run(paths)

        robot.run_path = stream
        robot.check_fill = review
        with patch.object(pour, "scale", side_effect=[baseline, object(), object()]):
            result = self.tool("left", "O2", level=.7)
        self.assertEqual(self.phases, ["pour", "pour"])
        self.assertEqual(result["flow_seen"], 1)
        self.assertTrue(result["target_reached"])
        self.assertIsNone(result["level"])
        final = [c.args[-1] for c in robot.pour_log.return_value.record.call_args_list if c.args[-1]["phase"] == "final"]
        self.assertEqual([r["flow_seen"] for r in final], [1] * 6)

    def test_known_low_level_uses_one_controlled_turn_and_one_return(self):
        self.readings(0.20, final=(0.69, 0.70, 0.71))
        result = self.tool("left", "O2", level=0.7, seconds=0.4)
        self.assertEqual((len(self.sent), result["level"], result["seconds"]), (4, 0.70, 0.4))
        there, _, flow, back = self.sent
        self.assertIsInstance(flow["left"], pour.LevelPath)
        self.assertIsInstance(back["left"], Retraced)
        np.testing.assert_array_equal(back["left"][0], flow["left"][-1])
        np.testing.assert_array_equal(back["left"][-1], there["left"][-1])
        self.assertEqual(back["left"].shape, back["left"].off.shape)
        self.assertEqual(self.phases, ["pour"])

    def test_an_unknown_flow_and_level_cannot_start_the_probe(self):
        self.motion.scene.held.pop("right")
        self.frame.world = World(TABLE, (), None, dict(self.motion.scene.held))
        self.frame.items["O2"] |= {"visible": True, "center": (0.60, 0.05, 0.175)}
        made = self.readings(final=(None, 0.71, None))
        made.return_value.flow_state = "unknown"
        result = self.tool("left", "O2", level=0.7, seconds=0.2)
        self.assertFalse(made.call_args.kwargs["held"])
        self.assertFalse(self.motion.robot.emit.call_args.kwargs["receiver_held"])
        self.assertIsNone(result["level"])
        self.assertLessEqual(max(self.tilts()), np.degrees(pour.CHECK) + 0.1)
        self.assertTrue(all(set(paths) == {"left"} for paths in self.sent))

    def test_live_feedback_changes_angle_in_the_same_stream_and_interrupts(self):
        self.readings()
        run = self.motion.robot.run_path
        changed, stopped = Event(), Event()

        def stream(paths):
            path = paths["left"]
            if isinstance(path, pour.LevelPath):
                aim, brake = path.aim, path.brake
                path.aim = lambda target: (aim(target), changed.set())
                path.brake = lambda: (brake(), stopped.set())
                probe = path.snapshot()
                probe_max = path.at.max()
                path.mark_sent(10)
                self.expose(0.05)
                self.assertFalse(changed.wait(0.08))  # the first sighting alone cannot extend the probe
                self.expose(0.05)
                self.assertTrue(changed.wait(1))
                np.testing.assert_array_equal(path[:12], probe[:12])
                self.assertLess(path.at.max(), probe_max)
                self.motion.interrupt("用户插话")
                self.assertTrue(stopped.wait(1))
            run(paths)

        self.motion.robot.run_path = stream
        with self.assertRaisesRegex(CallFailed, "容器已扶正.*用户插话"):
            self.tool("left", "O2", level=0.7)
        self.assertEqual(len(self.sent), 4)
        self.assertIsInstance(self.sent[-1]["left"], Retraced)
        self.assertLess(self.body("left", self.commanded["left"] - SAG)["tilt"], 1)

    def test_a_level_seen_before_the_end_of_pretilt_brakes_and_reverses_only_the_sent_path(self):
        stopped = Event()
        made = self.readings(final=(0.7, 0.72, 0.74))
        original = self.motion.robot.run_path

        def run(paths):
            path = paths["left"]
            if isinstance(path, pour.PourPath):
                made.assert_called_once()
                path.mark_sent(30)
                brake = path.brake
                path.brake = lambda: (brake(), stopped.set())
                self.expose(0.72)
                self.assertTrue(stopped.wait(1))
            original(paths)

        self.motion.robot.run_path = run
        result = self.tool("left", "O2", level=0.7)
        self.assertEqual((len(self.sent), result["seconds"], result["level"]), (3, 0, 0.72))
        self.assertLess(max(self.tilts()), 75)
        back = self.sent[-1]["left"]
        np.testing.assert_allclose(back[::-1], self.sent[1]["left"].snapshot())
        self.assertEqual(back.shape, back.off.shape)

    def test_higher_tilt_when_flat_and_lower_when_filling_with_anticipation(self):
        gauge = Mock(flowing=False, flow_state="clear",
                     fraction=Mock(side_effect=[0.25, 0.25, 0.25, 0.30, 0.36, 0.49, 0.56, 0.62]))
        meter = pour.Meter(gauge, 0.7, flight=np.sqrt(2 * 0.06 / pour.GRAVITY))
        angles = []
        for i in range(8):
            at = 1 + i * 0.2
            with patch.object(pour, "monotonic", return_value=at + 0.2):
                meter.read(SimpleNamespace(received=at), None, None, np.radians(81))
            angles.append(meter.angle)
        self.assertGreater(angles[2], angles[0])
        self.assertLess(angles[-1], max(angles))
        self.assertTrue(all(pour.CHECK <= angle <= pour.METERED for angle in angles))
        self.assertIn("余流", meter.stop)
        self.assertLess(meter.value, meter.target)

    def test_large_error_takes_over_at_measured_angle_then_slews_only_to_five_past_horizontal(self):
        meter = pour.Meter(Mock(flowing=False, flow_state="clear", fraction=Mock(return_value=0.05)), 0.95)
        measured = np.radians(58)
        for i in range(100):
            at = 1 + i * .1
            with patch.object(pour, "monotonic", return_value=at + .2):
                meter.read(SimpleNamespace(received=at), None, None, measured)
            if i == 0:
                self.assertTrue(meter.probing)
                continue
            if i == 1:
                self.assertFalse(meter.probing)
                self.assertAlmostEqual(meter.angle, measured)
            self.assertLessEqual(meter.angle - measured, pour.SLEW * .1 + 1e-12)
            self.assertLessEqual(meter.angle, np.radians(95))
            measured = meter.angle
        self.assertAlmostEqual(np.degrees(measured), 95.)

    def test_jet_without_height_holds_for_fresh_views_before_return(self):
        made = self.readings()
        original = self.motion.robot.run_path
        held, stopped = Event(), Event()

        def run(paths):
            path = paths["left"]
            if isinstance(path, pour.LevelPath):
                seen = path.back - 5
                path.mark_sent(seen)
                brake, aim = path.brake, path.aim
                path.brake = lambda: (brake(), stopped.set())
                path.aim = lambda target: (aim(target), held.set())
                made.return_value.flowing = True
                made.return_value.flow_state = "flowing"
                self.expose(None)
                self.assertTrue(held.wait(1))
                self.assertFalse(stopped.is_set())
                poses = path.snapshot()[seen + 1 + pour.BRAKE:60]
                np.testing.assert_array_equal(poses, np.repeat(poses[:1], len(poses), axis=0))
                path.mark_sent(60)
                self.assertTrue(stopped.wait(2))
                np.testing.assert_array_equal(path[-1], path[0])
            original(paths)

        self.motion.robot.run_path = run
        result = self.tool("left", "O2", level=0.7)
        self.assertIn("保持观察后仍看不清液面", result["message"])
        self.assertGreater(result["seconds"], 0.)
        self.assertEqual(len(self.sent), 4)

    def test_hold_ignores_pre_braking_photos_and_resumes_on_a_pair_of_new_readings(self):
        gauge = Mock(flowing=True, fraction=Mock(side_effect=[None, 0.1, 0.12, 0.18, 0.21]))
        meter = pour.Meter(gauge, .70)
        tilt = np.radians(74)
        with patch.object(pour, "monotonic", return_value=1.):
            meter.read(SimpleNamespace(received=.82), None, None, tilt)
            meter.hold(tilt)
        for i, at in enumerate((1.05, 1.15, 1.33, 1.47)):
            with patch.object(pour, "monotonic", return_value=at + .2):
                meter.read(SimpleNamespace(received=at), None, None, tilt)
            self.assertEqual(meter.hold_after is None, i == 3)
            self.assertFalse(meter.stop)
        self.assertTrue(meter.observed)
        self.assertAlmostEqual(meter.angle, tilt)
        self.assertEqual(meter.hold_frames, 2)

    def test_unknown_after_three_new_hold_views_ends_the_pour(self):
        meter = pour.Meter(Mock(flowing=True, fraction=Mock(return_value=None)), .7)
        with patch.object(pour, "monotonic", return_value=1.):
            meter.hold(pour.READY)
        for i in range(3):
            meter.read(SimpleNamespace(received=1.4 + .1 * i), None, None, pour.READY)
            self.assertEqual(bool(meter.stop), i == 2)

    def test_only_confirmed_dry_views_can_resume_a_probe_paused_by_uncertainty(self):
        for see_flow in (False, True):
            gauge = Mock(flowing=False, flow_state="unknown", fraction=Mock(return_value=None))
            meter = pour.Meter(gauge, 0.7)
            for i, status in enumerate(("unknown", "flowing" if see_flow else "unknown", "clear", "clear")):
                gauge.flow_state, gauge.flowing = status, status == "flowing"
                at = (1.0, 1.4, 1.5, 1.6)[i]
                with patch.object(pour, "monotonic", return_value=at):
                    meter.read(SimpleNamespace(received=at), None, None, pour.READY)
                    meter.review(pour.READY, probing_path=True)
                if i < 3:
                    self.assertIsNotNone(meter.hold_after)
            if see_flow:
                self.assertIn("看不清液面", meter.stop)
            else:
                self.assertFalse(meter.stop)
                self.assertIsNone(meter.hold_after)
                self.assertTrue(meter.probing)

    def test_uncertain_flow_freezes_a_running_probe_before_stream_confirmation(self):
        gauge = self.readings().return_value
        job = pour.Job("left", "O1", "O2", {}, "right", None)
        source, _ = self.tool._vessels(job, self.frame, self.state())
        angles = np.linspace(pour.CHECK, pour.METERED, 201)
        path = pour.LevelPath(np.tile(angles[:, None], (1, 6)), angles, pour.METERED,
                              3 * HZ, probe=True, rate=pour.SLEW)
        meter = pour.Meter(gauge, .7, path=path, recorder=Mock())

        def observe(tick, state):
            path.mark_sent(tick)
            at = 1. + tick / HZ
            self.live = SimpleNamespace(received=at, stamp=at, level=None)
            gauge.flow_state, gauge.flowing = state, state == "flowing"
            with patch.object(pour, "monotonic", return_value=at + .2):
                self.tool._observe(job, source, meter)

        observe(10, "clear")
        before = path.snapshot()
        observe(18, "unknown")
        np.testing.assert_array_equal(path[:20], before[:20])
        self.assertIsNotNone(meter.hold_after)
        self.assertLess(path.snapshot()[:, 0].max(), before[:, 0].max())
        observe(24, "flowing")
        for tick in (45, 51, 57):
            observe(tick, "unknown")
        self.assertIn("看不清液面", meter.stop)
        path.brake()
        np.testing.assert_array_equal(path[-1], path[0])

    def test_jet_with_one_valid_reading_gets_a_second_frame_and_takes_over_without_rewinding(self):
        gauge = Mock(flowing=True, fraction=Mock(return_value=0.05))
        angle = np.radians(np.linspace(45, 95, 201))
        guide = np.tile(angle[:, None], (1, 6))
        path = pour.LevelPath(guide, angle, np.radians(70), 100, probe=True, rate=pour.SLEW)
        for tick in range(10, 151, 10):
            path.mark_sent(tick)
            path.probe()
        meter = pour.Meter(gauge, 0.70, path=path)
        for t in (1., 1.12):
            with patch.object(pour, "monotonic", return_value=t + 0.24):
                meter.read(SimpleNamespace(received=t), None, None, np.radians(58.8))
            self.assertFalse(meter.stop)
        self.assertAlmostEqual(meter.angle, path.handoff)
        self.assertGreater(meter.angle, np.radians(58.8))
        path.aim(meter.angle)
        self.assertTrue(np.all(np.diff(path.snapshot()[150:175, 0]) >= -1e-12))

    def test_measured_angle_ceiling_also_triggers_withdrawal(self):
        meter = pour.Meter(Mock(flowing=False, fraction=Mock(return_value=0.10)), .70)
        meter.read(SimpleNamespace(received=1.), None, None, np.radians(95))
        self.assertIn("倾角触及上限", meter.stop)

    def test_tail_uses_time_back_to_measured_onset(self):
        meter = pour.Meter(Mock(flowing=True, fraction=Mock(return_value=.45)), .70, flight=.11)
        meter.samples.extend((.37, .41))
        meter.at, meter.value = .9, .39
        meter.path = Mock(spec=pour.LevelPath)
        meter.path.return_seconds.return_value = .68
        with patch.object(pour, "monotonic", return_value=1.2):
            meter.read(SimpleNamespace(received=1.), None, None, np.radians(67))
        meter.path.return_seconds.assert_called_once_with(np.radians(67))
        self.assertAlmostEqual(meter.lag, .20 + .10 + .68 + .11)
        self.assertAlmostEqual(meter.predicted, meter.value + meter.rate * meter.lag)

    def test_single_jump_does_not_end_the_pour_and_loss_discards_rate(self):
        values = [0.49, 0.5, 0.5, 0.91, 0.5, None, 0.67]
        meter = pour.Meter(Mock(flowing=False, fraction=Mock(side_effect=values)), 0.70)
        for i in range(len(values)):
            at = 1 + i * 0.1
            with patch.object(pour, "monotonic", return_value=at + 0.3):
                meter.read(SimpleNamespace(received=at), None, None, pour.READY)
            self.assertFalse(meter.stop)
        self.assertEqual((meter.rate, meter.value), (0, 0.67))
        self.assertFalse(meter.observed)
        self.assertFalse(meter.probing)

    def test_one_bin_of_noise_still_allows_steepening_from_the_measured_tilt(self):
        meter = pour.Meter(Mock(flowing=False, flow_state="clear", fraction=Mock(side_effect=[0.50, 0.51] * 3)), 0.70)
        tilt = np.radians(78)
        for i in range(6):
            at = 1 + i * 0.10
            with patch.object(pour, "monotonic", return_value=at + 0.2):
                meter.read(SimpleNamespace(received=at), None, None, tilt)
        self.assertGreater(meter.angle, tilt)

    def test_repeated_depth_image_is_only_used_once_and_stale_stream_causes_withdrawal(self):
        self.readings()
        job = pour.Job("left", "O1", "O2", {}, "right", None)
        source, _ = self.tool._vessels(job, self.frame, self.state())
        meter = pour.Meter(pour.Level(), 0.7, recorder=Mock())
        self.expose(0.40)
        self.assertTrue(self.tool._observe(job, source, meter))
        self.assertFalse(self.tool._observe(job, source, meter))
        self.assertTrue(meter.probing)
        self.assertEqual(self.motion.robot.emit.call_count, 1)
        self.assertEqual(self.motion.robot.emit.call_args.kwargs["measured"], 0.40)
        self.motion.robot.device.cameras.seen = lambda: None
        self.tool._observe(job, source, meter)
        self.assertIn("中断", meter.stop)

    def test_visual_loss_during_flow_stops_steepening_and_rights_once(self):
        self.readings(0.20)
        original = self.motion.robot.run_path
        stopped = Event()

        def run(paths):
            path = paths["left"]
            if isinstance(path, pour.LevelPath):
                path.mark_sent(15)
                brake = path.brake
                path.brake = lambda: (brake(), stopped.set())
                self.expose(None)
                self.assertTrue(stopped.wait(2))
                self.assertLessEqual(path.at[-1], path.cursor[16])
            original(paths)

        self.motion.robot.run_path = run
        result = self.tool("left", "O2", level=0.7)
        self.assertIn("看不清液面", result["message"])
        self.assertEqual(len(self.sent), 4)
        self.assertIsInstance(self.sent[-1]["left"], Retraced)

    def test_what_cannot_be_poured_is_refused_before_anything_moves(self):
        for args, reason in (
            (("left", "O1"), "另一个"), (("left", "O7"), "另一个"), (("both", "O2"), "left 或 right"),
        ):
            with self.assertRaisesRegex(ValueError, reason):
                self.tool(*args)
        with self.assertRaisesRegex(ValueError, "0 到 1"):
            self.tool("left", "O2", level=70)
        self.motion.scene.held.pop("right")
        with self.assertRaisesRegex(ValueError, "看不到杯子"):
            self.tool("left", "O2")
        with self.assertRaisesRegex(ValueError, "right 没有拿着容器"):
            self.tool("right", "O1")
        self.assertEqual(self.sent, [])

    def test_hands_that_are_too_close_look_for_a_higher_pour(self):
        def check(world, row, paths, **_):
            low = self.looks % 2 == 0
            self.looks += 1
            return SimpleNamespace(ok=True, reason="", between=0.01 if low else 0.05, clearance=0.05,
                                   pair=("left_arm_gripper_right_link", "right_arm_gripper_left_link"))

        self.looks, seen = 0, []
        self.motion.moveit.check_path = check
        crowded, reasons, frame = set(), [], self.frame
        job = pour.Job("left", "O1", "O2", {}, "right", None)
        look = self.tool._look(job, frame, self.state(), crowded, reasons)
        vessels = self.tool._vessels(job, frame, self.state())
        for place in pour.places(self.state(), TABLE, *vessels, lambda: len(seen) > 5, "left", look, crowded):
            self.assertNotIn(place.hands, crowded)
            seen.append(place)
        self.assertTrue(crowded)
        self.assertEqual(reasons, [""] * len(crowded))

    def test_timeout_is_distinct_from_a_clearance_failure_and_sends_nothing(self):
        with patch.object(pour, "SEARCH_S", 0.), self.assertRaisesRegex(CallFailed, "搜索超时"):
            self.tool("left", "O2")
        self.assertEqual(self.sent, [])

    def test_detour_must_preserve_the_same_clearance_as_a_straight_approach(self):
        job = pour.Job("left", "O1", "O2", {}, "right", None)
        place = pour.Place(self.goals, np.eye(3), 0., 0., .08, 0., ())
        self.motion.moveit.plan.side_effect = None
        self.motion.moveit.plan.return_value = motion.Motion({}, clearance=.01, between=.01)
        with patch.object(motion, "track", side_effect=ValueError), self.assertRaisesRegex(ValueError, "接近时"):
            self.tool._approach(job, self.frame, self.state(), place)
        self.assertTrue(self.motion.moveit.plan.call_args.kwargs["measure_between"])


if __name__ == "__main__":
    unittest.main()
