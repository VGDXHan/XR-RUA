"""goto and grasp on an in-memory robot with the MoveIt node, plan only. No devices or simulator."""

import importlib.util
import tempfile
import unittest
from contextlib import ExitStack
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from rua_harness.benches.robotwin.station import Robot as Proxy
from rua_harness.benches.robotwin.station import SkillMethods
from rua_harness.kernel.host import CallFailed

from tests.test_motion import ROW, TOP, station
from x1_rua.l0.device import X1
from x1_rua.l0.planner import Planner
from x1_rua.l1.plan_view import StationDisplay
from x1_rua.l1.tracking import SceneFrame
from x1_rua.station.motion import POSITION_TOLERANCE_MM, Motion, MotionRequest

LEVEL = {"pitch": 0, "yaw": 0, "roll": 0}


class RequestTests(unittest.TestCase):
    def test_only_free_moves_may_take_a_detour(self):
        at = np.array([0.3, 0.4, 0.5])
        self.assertTrue(MotionRequest(at=at).flexible)
        self.assertTrue(MotionRequest(initial=True).flexible)
        self.assertTrue(MotionRequest(at=at, angles=(None, None, 30.0)).flexible)
        for request in (
            MotionRequest(by=at), MotionRequest(at=at, path="line"), MotionRequest(key="O1"),
            MotionRequest(angles=(None, None, 95.0)),
        ):
            self.assertFalse(request.flexible)
        self.assertTrue(request.turning)


class StationContractTests(unittest.TestCase):
    def test_ros_task_tools_and_handbook_are_independent_of_driver(self):
        from x1_rua.station.task import StationTask
        from x1_rua.tasks.catalog import COCKTAIL

        contracts = []
        for simulation in (True, False):
            # Offline descriptors only. No driver or robot session is created.
            device = SimpleNamespace(live=True, simulated=simulation)
            robot = SimpleNamespace(device=device, graph=object())
            task = COCKTAIL.factory("test", robot)
            self.assertIsInstance(task, StationTask)
            contracts.append((task.prompts.system, task.prompts.tools, task.enabled_tools, task.kernel_proxy))
        self.assertEqual(*contracts)
        self.assertFalse([name for name in contracts[0][2] if "." in name])
        self.assertLessEqual({"pour", "shake"}, contracts[0][2])
        self.assertEqual(task.targets, ())

    def task(self, **scene):
        from x1_rua.station.task import StationTask

        device = SimpleNamespace(live=True, simulated=False)
        task = StationTask("test", SimpleNamespace(device=device, graph=object(), cancel=Event()))
        names = {"O1": "壶", "O2": "杯子"}
        task.queues = SimpleNamespace(
            scene=SimpleNamespace(**{"held": {}, "homes": {}, "last_homes": {}, "tilts": {}} | scene),
            done=[], doing=[], away=list, label=names.get,
        )
        return task

    def test_the_model_is_told_what_was_done_and_where_things_came_from(self):
        task = self.task()
        self.assertEqual(task.progress(None, None, None), "做过的动作：无\n手里：left 空，right 空")
        q = task.queues
        q.done += ["T1 · left 抓起 壶", "T2 · left 倒入 杯子，3 秒"]
        q.doing.append(lambda: "T3 · left 移动 (0.000, 0.000, 0.050)")
        q.scene.held["left"], q.scene.homes["O1"] = ("O1",), (0.79, 0.24, 0.22)
        q.scene.last_homes["O1"] = (0.71, 0.18, 0.22)
        self.assertEqual(task.progress(None, None, None).splitlines(), [
            "做过的动作：", "T1 · left 抓起 壶", "T2 · left 倒入 杯子，3 秒", "还在做或排队：", "T3 · left 移动 (0.000, 0.000, 0.050)",
            "最初拿起前的位置（中心）：壶 (0.790, 0.240, 0.220)",
            "最近拿起前的位置（中心）：壶 (0.710, 0.180, 0.220)", "手里：left 壶，right 空",
        ])
        self.assertEqual(task.evaluate()[1]["actions"], q.done)
        state = {"left": SimpleNamespace(holding=True), "right": SimpleNamespace(holding=False)}
        self.assertIn("手里：left 壶，right 空", task.progress(None, state, None))

    def test_unbound_gripper_with_contact_is_not_reported_empty_after_reconnect(self):
        task = self.task()
        state = {"left": SimpleNamespace(holding=True), "right": SimpleNamespace(holding=None)}
        line = task.progress(None, state, None).splitlines()[-1]
        self.assertEqual(line, "手里：left 实测有接触，物体未识别，right 持物情况未确认")

    def test_empty_hand_can_finish_away_from_home(self):
        task = self.task()
        task.queues.away = lambda: ["left"]
        with patch("x1_rua.station.task.confirm_rest") as rest:
            self.assertEqual(task.close("好了"), "")
            rest.assert_called_once()
            rest.side_effect = ValueError("未确认关节停稳")
            self.assertIn("未确认关节停稳", task.close("好了"))

    def test_held_object_finishes_only_after_rest(self):
        task = self.task(held={"right": ("O2",)})
        task.queues.away = lambda: ["right"]
        with patch("x1_rua.station.task.confirm_rest") as rest:
            self.assertEqual(task.close("拿着等待"), "")
            rest.assert_called_once()
            rest.side_effect = ValueError("未确认关节停稳")
            self.assertIn("未确认关节停稳", task.close("拿着等待"))
        self.assertEqual(task.queues.scene.held["right"], ("O2",))


class ProxyTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        class ActivatedProxy(Proxy, SkillMethods):
            pass

        self.robot = ActivatedProxy(self.answer)

    def answer(self, name, args, kwargs):
        self.calls.append((name, args, kwargs))
        if name == "find":
            found = args[0] != "没有"
            return {"id": "O2" if found else None, "label": args[0], "found": found}
        if name == "tracked_object":
            return {"id": "O2", "label": "杯子", "first_pickup_center": (0.8, 0.0, 0.2), "last_pickup_center": (0.7, 0.1, 0.2)}
        if kwargs.get("wait") is False:
            return {"submitted": True, "arm": args[0], "ticket": 4, "dry_run": False}
        return {"status": "completed"}

    def test_station_observations_are_not_robot_tools(self):
        from x1_rua.station.task import StationTask

        for name in ("state", "things", "place", "wait"):
            self.assertFalse(hasattr(self.robot, name))
            self.assertNotIn(name, StationTask.enabled_tools)

    def test_objects_go_by_name_or_as_found(self):
        cup = self.robot.find("杯子")
        for target in (cup, "杯子"):
            self.robot.pour("left", into=target, seconds=2)
            self.assertEqual(self.calls[-1], ("pour", ("left", "O2"), {"seconds": 2, "ml": None, "level": None}))
            self.robot.goto("left", target)
            self.assertEqual((self.calls[-1][1], self.calls[-1][2]["key"]), (("left", None), "O2"))
            self.robot.grasp(target)
            self.assertEqual(self.calls[-1][1], ("O2", None))
        with self.assertRaisesRegex(ValueError, "未找到没有"):
            self.robot.pour("left", "没有")
        with self.assertRaisesRegex(TypeError, "名称或 robot.find 的结果"):
            self.robot.pour("left", [0.5, 0, 0.3])

    def test_home_can_be_calculated_with(self):
        np.testing.assert_allclose(self.robot.find("杯子").first_pickup_center + [0, 0, 0.05], [0.8, 0, 0.25])
        np.testing.assert_allclose(self.robot.find("杯子").last_pickup_center + [0, 0, 0.05], [0.7, 0.1, 0.25])

    def test_replay_without_ask(self):
        self.assertEqual(self.robot.shake("left", "摇酒", wait=False).arm, "left")
        self.assertEqual(self.calls[-1], ("shake", ("left", "摇酒"), {"wait": False}))
        self.assertFalse(hasattr(self.robot, "ask"))
        self.assertFalse(hasattr(self.robot, "bind"))


@unittest.skipUnless(importlib.util.find_spec("x1_rua_interfaces"), "requires native/rua_ros.sh")
class DispatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from x1_rua.ros2.runtime import session

        cls.kin = Planner()
        stack = ExitStack()
        cls.addClassCleanup(stack.close)
        cls.graph = stack.enter_context(session(stack.enter_context(tempfile.TemporaryDirectory())))

    def start(self, layout="default", held=None):
        self.row = ROW.copy()
        scene = station(layout)
        self.frame = SceneFrame(1, 0.0, 0.0, scene.row, None, None, scene.items, scene.world)
        self.frame.world.held.update(held or {})
        for item in self.frame.items.values():
            item["label"] = "瓶子"
        self.scene = Mock(held=dict(held or {}), contact={}, turned={}, frame=self.frame)
        self.scene.current.return_value = self.frame
        self.scene.closing.return_value = False
        self.scene.held_bodies.return_value = {}
        device = SimpleNamespace(state=lambda: self.row.copy(), gripper_frames=lambda arm: ())
        self.robot = SimpleNamespace(
            plan=self.kin, device=device, cancel=Event(), generation=0, initial=ROW.copy(), emit=Mock(), log=Mock(),
            records=SimpleNamespace(turn=3), call_id=None, graph=self.graph, descents={},
            pose=lambda arm, row: self.kin.fk(arm, row[7 * ("left", "right").index(arm) :][:6]),
        )
        self.robot.origin = {arm: self.robot.pose(arm, ROW) for arm in ("left", "right")}

        def advance(paths, grips=None):
            for arm, rows in paths.items():
                self.row[7 * ("left", "right").index(arm) :][:6] = rows[-1]

        self.robot.run_path = Mock(side_effect=advance)
        with patch("x1_rua.station.motion.StationScene", return_value=self.scene):
            motion = Motion(self.robot)
        self.addCleanup(motion.close)
        return motion

    def tcp(self, arm, rows):
        return np.array([self.kin.fk(arm, q) for q in rows])

    def sent(self, arm):
        return np.asarray(self.robot.run_path.call_args.args[0][arm])

    def test_a_trial_sends_nothing_and_a_move_arrives(self):
        motion = self.start()
        goal = [0.52, 0.20, 0.32]
        trial = motion.goto("left", goal, **LEVEL, dry_run=True)
        self.assertTrue(trial["feasible"], trial)
        self.robot.run_path.assert_not_called()
        self.assertTrue(motion.goto("left", goal, **LEVEL)["reached"])
        self.robot.run_path.assert_called_once()
        self.assertTrue(motion.goto("left", initial=True)["reached"])
        np.testing.assert_allclose(self.row, ROW, atol=1e-6)

    def test_initial_returns_only_the_requested_arm_to_x1_home(self):
        motion = self.start()
        self.robot.initial.reshape(2, 7)[:, :6] = X1.home_joints
        for arm in ("left", "right"):
            self.robot.origin[arm] = self.robot.pose(arm, self.robot.initial)
            self.assertTrue(motion.goto(arm, initial=True)["reached"])
            self.assertEqual(list(self.robot.run_path.call_args.args[0]), [arm])
            np.testing.assert_allclose(self.sent(arm)[-1], X1.home_joints, atol=1e-6)
        np.testing.assert_array_equal(self.row[[6, 13]], ROW[[6, 13]])

    def test_return_after_release_plans_one_complete_path_in_both_modes(self):
        motion = self.start()
        motion.goto("left", [0.52, 0.20, 0.32], **LEVEL)
        self.scene.contact["left"] = "O1"
        self.robot.run_path.reset_mock()
        self.assertTrue(motion.goto("left", initial=True, dry_run=True)["feasible"])
        self.robot.run_path.assert_not_called()
        self.assertEqual(self.scene.contact, {"left": "O1"})
        self.assertTrue(motion.goto("left", initial=True)["reached"])
        self.robot.run_path.assert_called_once()
        self.assertEqual(self.scene.contact, {})
        self.assertEqual([event["stage"] for event in motion.stats[-2:]], ["脱离并归位"] * 2)

    def test_a_relative_move_stays_on_its_line(self):
        motion = self.start()
        motion.goto("left", by=[-0.03, 0.0, 0.10])
        at = self.tcp("left", self.sent("left"))[:, :3, 3]
        along = np.array([-0.03, 0, 0.10]) / np.linalg.norm([0.03, 0.10])
        away = at - at[0] - ((at - at[0]) @ along)[:, None] * along
        self.assertLess(np.abs(away).max(), 1e-3)
        motion.goto("left", [0.52, 0.18, 0.24], **LEVEL)
        # Contact is refused and named.
        trial = motion.goto("left", by=[0.12, 0.06, 0], dry_run=True)
        self.assertFalse(trial["feasible"])
        self.assertIn("瓶子", trial["reason"])

    def test_display_tracks_the_real_request_for_each_arm_and_a_blocked_review(self):
        from x1_rua.ros2.planning import voxels

        motion = self.start()
        display = self.robot.perception = StationDisplay(self.kin.kin)
        expected = voxels(self.frame.world)
        motion.goto("left", by=[0, 0, 0.08], wait=False)
        motion.goto("right", [0.52, -0.20, 0.32], **LEVEL, wait=False)
        motion.wait()
        for arm in ("left", "right"):
            plan = display.selection(arm)
            self.assertEqual(plan.arms, (arm,))
            self.assertEqual(plan.frame.seq, self.frame.seq)
            self.assertEqual(plan.voxels, tuple(expected))
            self.assertIn(arm, plan.paths)
        self.assertIsNone(display.selection("auto"))
        motion.goto("left", [0.52, 0.18, 0.24], **LEVEL)
        with self.assertRaisesRegex(CallFailed, "瓶子"):
            motion.goto("left", by=[0.12, 0.06, 0])
        blocked = display.selection("left")
        self.assertIsNotNone(blocked.collision)
        self.assertEqual(blocked.voxels, tuple(expected))
        self.assertIsNone(display.selection("right").collision)

    def test_turning_in_place_keeps_the_point(self):
        motion = self.start()
        motion.goto("left", [0.50, 0.25, 0.35], **LEVEL)
        motion.goto("left", roll=60)
        at = self.tcp("left", self.sent("left"))[:, :3, 3]
        self.assertLess(np.abs(at - at[0]).max(), 1e-3)
        self.assertTrue(motion.goto("left", [0.50, 0.28, 0.33], path="swing")["reached"])

    def test_an_unreachable_goal_names_the_nearest_place(self):
        motion = self.start()
        trial = motion.goto("left", [1.4, 0.2, 0.3], **LEVEL, dry_run=True)
        self.assertFalse(trial["feasible"])
        self.assertIn("手臂够不到终点", trial["reason"])
        self.assertLess(trial["nearest"][0], 1.4)

    def test_what_stands_upright_stays_upright(self):
        # The hand holds the body level, between the pads, in the flange frame.
        local = np.eye(4)
        local[:3, 3] = [0.155, 0, 0.02]
        motion = self.start(held={"left": ("O9", local, (0.068, 0.068, 0.12))})
        self.assertTrue(motion.goto("left", [0.55, 0.10, 0.36], **LEVEL)["reached"])
        up = self.tcp("left", self.sent("left"))[:, 2, 2]
        self.assertGreater(up.min(), 0.995)

    def test_place_plans_to_the_held_center_above_target(self):
        local = np.eye(4)
        local[:3, 3] = [0.17, 0, -0.022]
        size = (0.068, 0.068, 0.16)
        motion = self.start(held={"left": ("O9", local, size)})
        self.row[2:4] += [-0.3, 0.3]  # start with the body lifted clear of the table
        target = np.array([0.56, 0.17, TOP + size[2] / 2])

        def bodies(row):
            flange = self.kin.kin.fk_and_jacobian("left", row[:6], tcp_offset=None)[0]
            return {"O9": {"center": (flange @ local)[:3, 3]}}

        self.scene.held_bodies.side_effect = bodies
        self.robot.state = lambda: {"left": SimpleNamespace(gripper=self.row[6], holding=True, width_m=0.068)}
        with patch("x1_rua.station.place.Descent._feel"):  # no hardware contact feedback
            result = motion.goto("left", target, point="center", contact=True)
        self.assertEqual((result["stop_reason"], result["attached"]), ("行程结束", "O9"))
        self.assertIsNone(result["followed_mm"])
        approach, descent = self.robot.run_path.call_args_list
        center = bodies(approach.args[0]["left"][-1])["O9"]["center"]
        np.testing.assert_allclose(center, target + [0, 0, POSITION_TOLERANCE_MM / 1000], atol=1e-3)
        end = bodies(descent.args[0]["left"][-1])["O9"]["center"]
        np.testing.assert_allclose(end[:2], target[:2], atol=1e-3)
        self.assertLess(end[2], center[2])

    def test_the_arms_move_on_their_own_and_everything_is_noted(self):
        motion = self.start()
        motion.goto("left", by=[0, 0, 0.08], wait=False)
        motion.goto("right", [0.52, -0.20, 0.32], **LEVEL, wait=False)
        motion.wait()
        self.assertEqual(self.robot.run_path.call_count, 2)
        self.assertEqual(sorted(motion.done), [
            "T3 · left 移动 (0.000, 0.000, 0.080)", "T3 · right 移到 (0.520, -0.200, 0.320) pitch 0° yaw 0° roll 0°",
        ])
        self.assertEqual(motion.doing, [])
        motion.goto("left", initial=True)
        self.assertEqual(motion.done[-1], "T3 · left 回到起始位")

    def test_a_move_does_not_wait_for_a_new_picture(self):
        motion = self.start()
        motion.goto("left", by=[0, 0, 0.08])
        self.assertFalse(any(asked.args or asked.kwargs for asked in self.scene.current.call_args_list))

    def test_a_grasp_ends_with_the_target_between_the_pads(self):
        motion = self.start()
        for arm, key in (("left", "O1"), ("right", "O2")):
            trial = motion.goto(arm, key=key, dry_run=True)
            self.assertTrue(trial["feasible"], trial)
            self.assertLess(np.linalg.norm(np.subtract(trial["target_pose"][:2], self.frame.items[key]["center"][:2])), 0.05)
        paths, *_ = motion._plan({"left": MotionRequest(key="O1", angles=(0, 0, None))}, False)
        np.testing.assert_allclose(self.tcp("left", paths["left"][-1:])[0, :3, 0], [1, 0, 0], atol=1e-3)
        self.robot.run_path.assert_not_called()
        self.assertEqual(motion.stats[-1]["reason"], "")

    def test_a_failed_grasp_names_the_fixed_angles(self):
        motion = self.start()
        trial = motion.goto("left", key="O1", dry_run=True)
        self.assertTrue(trial["feasible"])
        with self.assertRaisesRegex(ValueError, "已固定 yaw 180，去掉角度"):
            motion._plan({"left": MotionRequest(key="O1", angles=(None, 180, None))}, True)


if __name__ == "__main__":
    unittest.main()
