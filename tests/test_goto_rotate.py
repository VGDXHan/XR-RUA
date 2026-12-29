"""goto turns in place about a chosen point. Real kinematics, no ROS, devices or simulator."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from rua_harness.motion.pose import rotation_of

from x1_rua.l0.kinematics import DEFAULT_TCP_OFFSET
from x1_rua.l0.planner import Planner
from x1_rua.l1.object_geometry import geometry_from_item
from x1_rua.l1.robot import BASIS
from x1_rua.l1.scene import Attachment
from x1_rua.station.motion import Aim, Motion, MotionRequest, explain
from x1_rua.station.scene import body_state

SIZE = (0.07, 0.07, 0.20)


class RotateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kin = Planner()

    def setUp(self):
        self.row = np.tile([0.0, 0.05, -0.10, 0.05, 0, 0, 1], 2)
        self.row[:6] = self.kin.solve("left", self.row[:6], np.array([0.55, 0.20, 0.35]), np.eye(3))
        self.flange_tcp = np.eye(4)
        self.flange_tcp[:3, 3] = DEFAULT_TCP_OFFSET
        self.local = self.flange_tcp.copy()
        self.local[2, 3] += 0.03  # held 30 mm below its middle
        self.motion = object.__new__(Motion)
        self.motion.scene = SimpleNamespace(held={"left": ("O1", self.local, SIZE)})
        self.motion.robot = SimpleNamespace(pose=lambda arm, row: self.kin.fk(arm, row[:6]), origin={})
        self.tcp = self.kin.fk("left", self.row[:6])

    def aim(self, **options):
        return self.motion._aim("left", MotionRequest(**options), self.row)

    def body(self, xyz, rot):
        hand = np.eye(4)
        hand[:3, :3], hand[:3, 3] = rot, xyz
        return body_state(self.local, SIZE, hand @ np.linalg.inv(self.flange_tcp))

    def test_turning_in_place_keeps_the_chosen_point_still(self):
        now = self.body(self.tcp[:3, 3], self.tcp[:3, :3])
        for point in ("center", "top"):
            aim = self.aim(angles=(None, None, 95.0), point=point)
            for xyz, rot in aim.waypoints(self.tcp):
                np.testing.assert_allclose(self.body(xyz, rot)[point], now[point], atol=1e-6)
            self.assertAlmostEqual(aim.load["tilt"], 95.0, delta=0.5)
            np.testing.assert_allclose(aim.waypoints(self.tcp)[-1][0], aim.xyz, atol=1e-6)
        aim = self.aim(angles=(None, None, 95.0))
        np.testing.assert_allclose(aim.xyz, self.tcp[:3, 3], atol=1e-6)

    def test_positive_roll_leans_the_top_to_the_right(self):
        aim = self.aim(angles=(None, None, 95.0), point="center")
        self.assertLess(aim.load["top"][1], self.body(self.tcp[:3, 3], self.tcp[:3, :3])["center"][1] - 0.09)

    def test_angles_are_absolute_so_a_repeated_call_does_not_turn_further(self):
        aim = self.aim(angles=(None, None, 60.0), point="center")
        self.row[:6] = self.kin.solve("left", self.row[:6], aim.xyz, aim.rot)
        again = self.aim(angles=(None, None, 60.0), point="center")
        self.assertLess(again.turn, 0.01)
        np.testing.assert_allclose(again.xyz, aim.xyz, atol=0.002)

    def test_a_position_can_name_the_top_of_the_load(self):
        goal = np.array([0.50, 0.15, 0.50])
        aim = self.aim(at=goal, point="top")
        np.testing.assert_allclose(aim.load["top"], goal, atol=1e-6)
        moved = self.aim(by=np.array([0, 0, 0.05]))
        np.testing.assert_allclose(moved.xyz - self.tcp[:3, 3], [0, 0, 0.05], atol=1e-9)
        np.testing.assert_allclose(moved.rot, self.tcp[:3, :3])

    def test_an_unreachable_goal_names_the_last_reachable_place(self):
        self.motion.robot.plan = self.kin
        begin = self.tcp[:3, 3]

        def reach(xyz, end=None):
            xyz = np.asarray(xyz, float)
            aim = Aim(xyz, self.tcp[:3, :3], begin, xyz if end is None else np.asarray(end), 0.0, {})
            return self.motion._reach("left", aim, self.row)

        text, nearest = reach(begin + [0, 0, 0.02])
        self.assertIn("终点够得到", text)
        self.assertIsNone(nearest)
        goal = begin + [2.0, 0, 0]
        text, nearest = reach(goal)
        self.assertIn("够不到终点", text)
        self.kin.solve("left", self.row[:6], np.array(nearest), self.tcp[:3, :3])
        # A point on the load is reported for that point, not for the hand.
        _, shifted = reach(goal, goal + [0, 0, 0.1])
        np.testing.assert_allclose(np.subtract(shifted, nearest), [0, 0, 0.1], atol=1e-9)

    def test_collision_messages_say_what_can_be_changed(self):
        items, held = {"O1": {"label": "杯子"}}, {"right": ("O1",)}
        self.assertIn("杯子 / table", explain("O1 / table", items, held))
        self.assertIn("可换位置", explain("left_arm_link4 / O1".replace("_arm", ".arm"), items, held))

    def test_unspecified_angles_stay_as_they_are(self):
        self.row[:6] = self.kin.solve(
            "left", self.row[:6], np.array([0.55, 0.20, 0.35]), BASIS.T @ rotation_of(0, 20, 0)
        )
        aim = self.aim(angles=(None, None, 10.0))
        np.testing.assert_allclose(aim.pose[3:], [0, 20, 10], atol=0.3)

    def test_a_point_on_the_load_needs_a_load(self):
        self.motion.scene.held.clear()
        with self.assertRaisesRegex(ValueError, "没有拿着物体"):
            self.aim(angles=(None, None, 95.0), point="center")

    def test_partial_geometry_only_supplies_known_reference_points(self):
        geometry = replace(geometry_from_item({"shape": "cylinder", "size": SIZE}), missing=("bottom",))
        body = Attachment("O1", self.local, geometry, 1, 0.)
        self.motion.scene.held["left"] = body
        self.aim(point="top", angles=(None, None, 10.))
        with self.assertRaisesRegex(ValueError, "center 未确认"):
            self.aim(point="center", angles=(None, None, 10.))
        self.motion.scene.held["left"] = replace(body, geometry=replace(geometry, missing=("top",)))
        with self.assertRaisesRegex(ValueError, "top 未确认"):
            self.aim(point="top", at=np.array([.5, .3, .4]))
        delta = np.array([0., 0., .02])
        move = self.aim(point="center", by=delta)
        np.testing.assert_allclose(move.xyz, self.tcp[:3, 3] + delta)
        self.assertIsNone(move.load["top"])


if __name__ == "__main__":
    unittest.main()
