"""grasp() sequencing and the look-again rule, with in-memory robots. No ROS, devices or simulator."""

import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import numpy as np
from rua_harness.kernel.host import CallFailed

from x1_rua.l0 import aperture
from x1_rua.l0.device import Paused
from x1_rua.l0.geometry import Check, World
from x1_rua.l0.kinematics import DEFAULT_TCP_OFFSET
from x1_rua.l0.motion import GraspCollision
from x1_rua.l0.motion import Motion as Path
from x1_rua.l0.planner import RouteBlocked
from x1_rua.l1.object_geometry import geometry_from_item
from x1_rua.l1.scene import Scene
from x1_rua.station.motion import (
    FIELDS,
    POSITION_TOLERANCE_MM,
    Motion,
    MotionRequest,
    explain,
)
from x1_rua.station.place import BEYOND_M
from x1_rua.station.planning import Approach, TargetMoved
from x1_rua.station.squeeze import Closing

ITEM = {"label": "瓶子", "visible": True, "shape": "cylinder", "center": (0.7, 0.2, 0.2), "size": (0.068, 0.068, 0.2)}
APPROACH = Approach(ITEM["center"], .068, None)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.row = np.zeros(14)
        self.row[[6, 13]] = 1.0
        items = {"O1": dict(ITEM), "O2": dict(ITEM, center=(0.7, -0.2, 0.2))}
        self.frame = SimpleNamespace(items=items, raw="picture", world=SimpleNamespace(held={}))
        m = self.motion = object.__new__(Motion)
        m.jobs, m.tickets, m.outcomes, m.travelled, m.handled = {}, {}, {}, {}, {}
        m.done, m.doing, m.serial, m.attachment_lock = [], [], 0, Lock()
        m.abort, m.halting, m.halt, m.guarded = Event(), Lock(), "", False
        m.aside = ThreadPoolExecutor(2)
        m.workers = {arm: ThreadPoolExecutor(1) for arm in ("left", "right")}
        for pool in (m.aside, *m.workers.values()):
            self.addCleanup(pool.shutdown)
        m.scene = SimpleNamespace(trackers={}, held={}, contact={}, reached={}, released={}, turned={}, grasp_spouts={}, frame=self.frame,
                                  current=Mock(return_value=self.frame), closing=lambda: False)
        state = SimpleNamespace(holding=True, gripper=0.69, width_m=0.067)
        m.robot = SimpleNamespace(log=Mock(), cancel=Event(), state=lambda: {"left": state, "right": state},
                                  spout_observation=None, pose=lambda a, r: np.eye(4),
                                  records=SimpleNamespace(turn=2))
        m.env = SimpleNamespace(state=lambda: self.row.copy())
        m._execute = Mock(side_effect=lambda cmds, _, **options: {a: {"err_mm": 1.0, "err_deg": 0.1} for a in cmds})
        m._back_out = Mock()


class GraspTests(Fixture):
    def test_narrow_search_waits_for_the_open_hand_and_plans_from_feedback(self):
        m = self.motion
        del m._execute
        self.frame.world.stroke = None
        order = []
        release = Event()
        self.addCleanup(release.set)
        opening = m.aside.submit(lambda: release.wait(2) and order.append("open"))

        def plan(commands, trial, still=()):
            if still:
                release.set()
                raise GraspCollision("进爪会碰", None)
            order.append(self.row[6])
            raise ValueError("end")

        def adjust(paths, goals):
            self.assertEqual(paths, {})
            order.append(round(aperture.width(goals["left"], command=True) * 1000))
            self.row[6] = 0.558

        m._plan, m.robot.run_path = plan, adjust
        with self.assertRaisesRegex(ValueError, "调整开度后抓取规划失败"):
            m._execute({"left": MotionRequest(key="O1")}, False, opening={"left": opening})
        self.assertEqual(order, ["open", 88, 0.558])

    def test_a_goto_or_trial_cannot_change_opening_after_a_collision(self):
        m = self.motion
        del m._execute
        m._plan = Mock(side_effect=GraspCollision("进爪会碰", None))
        m.robot.run_path = Mock()
        for trial in (True, False):
            with self.assertRaises(GraspCollision):
                m._execute({"left": MotionRequest(key="O1")}, trial)
        m.robot.run_path.assert_not_called()

    def test_close_after_a_coordinate_move_uses_contact_feedback_even_without_a_track(self):
        m = self.motion
        m.robot.felt = set()
        m.watch = SimpleNamespace(opening=set())
        m._between_pads = Mock(side_effect=[["O1"], [], ["O1", "O2"], []])

        def run_path(paths, goals):
            close = goals["left"]
            self.assertIsInstance(close, Closing)
            close.plan(lambda _, goal: goal, 1., 0)
            close.feel([SimpleNamespace(received=0, effort=-0.7)], 0.35, 54)
            self.assertTrue(close.felt)
            return 55

        m.robot.run_path = run_path
        m._confirm = Mock(side_effect=lambda goals, *_: {"left": SimpleNamespace(goal=goals["left"])})
        for command, targets in (("close", {"left": "O1"}), (0, {}), ("close", {})):
            result = m.gripper("left", command)
            self.assertGreater(result.goal, 0)
            self.assertEqual(m._confirm.call_args.args[1], targets)
            self.assertEqual(m.robot.felt, {"left"})
        self.assertEqual(result.candidates, ["瓶子", "瓶子"])
        ticket = m.gripper("left", "close", wait=False)
        self.assertNotIn("goal", ticket)
        m.join()
        self.assertGreater(m.motion_status(ticket["ticket"])["goal"], 0)

    def test_partial_adjustment_after_release_does_not_require_a_new_grasp(self):
        m = self.motion
        m.scene.contact["left"] = "O1"
        m.scene.released["O1"] = ("left", ITEM["center"], ITEM["size"], ITEM["shape"])
        m.robot.felt = set()
        m.watch = SimpleNamespace(opening=set())
        m.robot.run_path = Mock(return_value=20)
        m.robot.grip_result = lambda arm, goal, *_: SimpleNamespace(goal=goal, holding=False)
        grip = m.gripper("left", .68)
        self.assertIsNone(grip.attached)
        m.robot.run_path.assert_called_once_with({}, {"left": .68})
        m.scene.released.clear()
        with self.assertRaisesRegex(CallFailed, "未确认目标接触"):
            m.gripper("left", .36)

    def close_on(self, *results):
        """Each closing holds the listed arms. Opening always works."""
        plan, self.opened = iter(results), []

        def grips(commands):
            if all(goal == 1.0 for goal, _ in commands.values()):
                for arm in commands:
                    self.row[6 if arm == "left" else 13] = 1.0
                self.opened.append(sorted(commands))
                return {}
            caught = next(plan)
            for arm, (goal, key) in commands.items():
                self.goal = goal
                if arm in caught:
                    self.motion.scene.held[arm] = (key,)
                self.row[6 if arm == "left" else 13] = 0.69 if arm in caught else 0.25  # closed all the way
            if set(caught) != set(commands):
                raise CallFailed("Blocked", "合爪后未确认目标接触")

        self.motion._grips = Mock(side_effect=grips)

    def test_both_arms_grasp_in_one_batch(self):
        self.close_on(("left", "right"))
        result = self.motion._grasp({"left": MotionRequest(key="O1"), "right": MotionRequest(key="O2")})
        self.motion._execute.assert_called_once()
        self.assertEqual({a: r["attached"] for a, r in result.items()}, {"left": "O1", "right": "O2"})
        self.assertIsNone(self.goal)  # the resistance decides how far they close

    def test_only_the_arm_that_missed_backs_out_and_retries(self):
        self.motion._execute.side_effect = self.approach
        self.close_on(("left",), ("right",))
        result = self.motion._grasp({"left": MotionRequest(key="O1"), "right": MotionRequest(key="O2")})
        self.assertEqual((result["left"]["attempts"], result["right"]["attempts"]), (1, 2))
        self.assertEqual(list(self.motion._execute.call_args.args[0]), ["right"])
        self.assertEqual(list(self.motion._back_out.call_args.args[0]), ["right"])
        self.assertEqual(self.motion._execute.call_args.kwargs["opening"], {})  # it opened before it backed out

    def approach(self, commands, _, **options):
        """The hand has come up to its object, as the real approach leaves it."""
        self.motion.scene.contact.update({arm: cmd.key for arm, cmd in commands.items()})
        return {arm: {"err_mm": 1.0, "err_deg": 0.1} for arm in commands}

    def test_a_hand_in_the_open_opens_while_its_way_is_planned(self):
        self.row[6] = 0.0
        self.close_on(("left",))
        self.motion._grasp({"left": MotionRequest(key="O1")})
        self.motion._back_out.assert_not_called()
        self.assertEqual(self.opened, [["left"]])
        self.assertEqual(list(self.motion._execute.call_args.kwargs["opening"]), ["left"])

    def test_no_arm_moves_before_its_hand_has_opened(self):
        m, order = self.motion, []
        del m._execute
        release = Event()
        m._plan = Mock(side_effect=lambda cmds, trial, opening: order.append(opening) or release.set() or (
            {"left": np.zeros((2, 6))}, {"left": "O1"}, {"left": np.zeros(6)}, {}, {"O1": APPROACH}, {"left": {}},
        ))
        m._opened = Mock(side_effect=lambda *_: order.append("checked"))
        m.check = lambda: None
        m._follower = Mock(side_effect=ValueError("stop"))
        opening = {"left": m.aside.submit(lambda: release.wait(2) and order.append("open"))}
        with self.assertRaisesRegex(ValueError, "夹爪已张开，本次接近轨迹未下发，路径复核失败：stop"):
            m._execute({"left": MotionRequest(key="O1")}, False, opening=opening)
        self.assertEqual(order, [["left"], "open", "checked"])

    def test_grasp_reports_the_failed_stage_on_the_ticket_and_at_join(self):
        m = self.motion
        del m._execute
        collision = "left_arm_gripper_right_link / 环境点云 碰撞"
        m._plan = Mock(return_value=(
            {"left": np.zeros((2, 6))}, {"left": "O1"}, {"left": np.zeros(6)}, {}, {"O1": APPROACH}, {"left": {}},
        ))
        m._follower = Mock(side_effect=ValueError(collision))
        m.robot.run_path = Mock()
        ticket = m.grasp("O1", arm="left", wait=False)["ticket"]
        with self.assertRaises(CallFailed) as caught:
            m.join()
        reason = m.motion_status(ticket)["reason"]
        self.assertEqual(caught.exception.text, reason)
        self.assertIn("夹爪已张开，本次接近轨迹未下发，路径复核失败", reason)
        self.assertIn(collision, reason)
        m.robot.run_path.assert_not_called()

    def test_failed_grasp_plan_does_not_claim_the_gripper_opened(self):
        m = self.motion
        del m._execute
        m._plan = Mock(side_effect=ValueError("固定角度无解"))
        with self.assertRaisesRegex(CallFailed, "抓取规划失败，本次接近轨迹未下发：固定角度无解"):
            m.grasp("O1", arm="left")
        with self.assertRaises(CallFailed) as caught:
            m.goto("left", key="O1")
        self.assertEqual(caught.exception.text, "固定角度无解")

    def test_departure_has_no_extra_translation_even_if_the_complete_path_fails(self):
        m = self.motion
        del m._execute
        m._plan, m.robot.run_path = Mock(side_effect=ValueError("stop")), Mock()
        m.scene.contact["left"] = "O1"
        for cmd in (MotionRequest(initial=True), MotionRequest(key="O2"), MotionRequest(by=np.array([0, 0, .05]))):
            for trial in (True, False):
                with self.assertRaisesRegex(ValueError, "stop"):
                    m._execute({"left": cmd}, trial)
                m._plan.assert_called_with({"left": cmd}, trial, [])
                m.robot.run_path.assert_not_called()
                self.assertEqual(m.scene.contact["left"], "O1")

    def test_trial_models_the_open_hand_and_only_execution_opens_it(self):
        m = self.motion
        del m._execute
        m.scene.contact["left"] = "O1"
        m._plan = Mock(side_effect=ValueError("stop"))
        m._grips = Mock(side_effect=ValueError("opened first"))
        self.row[6] = 0.47
        commands = {"left": MotionRequest(initial=True)}
        with self.assertRaisesRegex(ValueError, "stop"):
            m._execute(commands, True)
        m._plan.assert_called_once_with(commands, True, ["left"])
        m._grips.assert_not_called()
        with self.assertRaisesRegex(ValueError, "opened first"):
            m._execute(commands, False)
        m._grips.assert_called_once_with({"left": (1.0, None)})

    def test_new_evidence_only_invalidates_a_grasp_if_its_geometry_changes(self):
        geometry = geometry_from_item(ITEM)
        approach = replace(APPROACH, geometry=geometry)
        approach.check({"geometry": replace(geometry, revision=5)})
        with self.assertRaises(TargetMoved):
            approach.check({"geometry": replace(geometry, revision=6, grasp_bands=((-.08, .08, .078),))})
        with self.assertRaises(TargetMoved):
            approach.check({"geometry": replace(geometry, parts=(replace(geometry.parts[0], size=(.08, .08, .2)),))})

    def test_no_solution_is_not_reported_as_contact_and_self_contact_keeps_its_links(self):
        from x1_rua.l1.motion_log import planning_failure

        cause, text = planning_failure("RRTConnect failed: no valid solution for left_arm", None)
        self.assertEqual(cause, "no_path")
        self.assertNotIn("碰撞", text)
        pair = ("chassis_base_link", "left_arm_link2")
        cause, text = planning_failure("碰撞", Check(-.001, pair=pair))
        self.assertEqual(cause, "self_collision")
        self.assertIn(" / ".join(pair), text)

    def test_a_hand_that_did_not_open_far_enough_stays_where_it_is(self):
        m = self.motion
        m.robot.plan = SimpleNamespace(fk=lambda arm, q: np.eye(4))
        self.frame.world.stroke = None
        self.row[6] = 0.99
        m._opened("left", .068)
        self.row[6] = 0.45  # 73 mm for a body of 68 mm and the margin
        with self.assertRaisesRegex(ValueError, "张开后净宽"):
            m._opened("left", .068)

    def test_a_body_hidden_by_the_closing_hand_is_bound_where_it_was_last_seen(self):
        self.close_on(("left",))
        hidden = SimpleNamespace(items={"O1": {"label": "杯子", "visible": False}}, world=self.frame.world)
        self.motion.scene.current.side_effect = [self.frame, self.frame, hidden]
        self.motion._grasp({"left": MotionRequest(key="O1")})
        scene = SimpleNamespace(frame=hidden, reached=self.motion.scene.reached)
        self.assertEqual(Scene.taken(scene, "O1", "left")["center"], ITEM["center"])
        self.assertFalse(Scene.taken(scene, "O1", "right")["visible"])
        scene.frame = self.frame
        self.assertIs(Scene.taken(scene, "O1", "left"), self.frame.items["O1"])

    def test_gives_up_after_three_attempts(self):
        self.close_on((), (), ())
        with self.assertRaisesRegex(CallFailed, "3 次仍未夹住"):
            self.motion._grasp({"left": MotionRequest(key="O1")})

    def test_an_unconfirmed_strainer_stops_an_async_grasp_before_opening_or_approach(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "shaker"
        self.row[6] = 0.2
        m.scene.spout_for = Mock(return_value=None)
        m._grips = Mock()
        ticket = m.grasp("O1", "left", wait=False)["ticket"]
        with self.assertRaisesRegex(CallFailed, "出液方向.*未下发") as caught:
            m.join()
        self.assertEqual(m.motion_status(ticket)["reason"], caught.exception.text)
        m.scene.spout_for.assert_called_once_with("O1")
        m._grips.assert_not_called()
        m._execute.assert_not_called()
        self.assertFalse(m.scene.grasp_spouts)

    def test_each_approach_needs_its_own_direction(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "雪克壶"
        m.scene.spout_for = Mock(side_effect=[(0., "strainer"), None])
        self.close_on(())
        with self.assertRaisesRegex(CallFailed, "出液方向"):
            m.grasp("O1", "left")
        m._execute.assert_called_once()
        self.assertEqual(m.scene.spout_for.call_count, 2)
        self.assertFalse(m.scene.grasp_spouts)

    def test_moved_target_loses_its_direction_before_replanning(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "shaker"
        m.scene.spout_for = Mock(side_effect=[(-104., "strainer"), None])
        del m._execute
        m._plan = Mock(side_effect=TargetMoved("移动"))
        m.robot.run_path = Mock()
        with self.assertRaisesRegex(CallFailed, "出液方向"):
            m.grasp("O1", "left")
        m._plan.assert_called_once()
        m.robot.run_path.assert_not_called()
        self.assertFalse(m.scene.grasp_spouts)

    def test_short_name_cannot_reuse_a_match_after_the_target_moves(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "s"
        m.robot.spout_observation = (np.ones((2, 2), bool), -85, "strainer")
        m.scene.spout_for = Mock(side_effect=[(-85, "strainer"), None])
        self.close_on(())
        with self.assertRaisesRegex(CallFailed, "出液方向"):
            m.grasp("O1", "left")
        m._execute.assert_called_once()
        self.assertFalse(m.scene.grasp_spouts)

    def test_only_the_matching_grasp_binds_an_explicit_direction(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "s"
        m.robot.spout_observation = (np.ones((2, 2), bool), -85, "strainer")
        m.scene.spout_for = Mock(side_effect=[None, (-85, "strainer")])
        m._ask_spout("O1", "left")
        self.assertFalse(m.scene.grasp_spouts)
        self.assertIsNone(m.spout("O1"))
        m._ask_spout("O1", "left")
        self.assertEqual(m.scene.grasp_spouts["left"], ("O1", -85, "strainer"))

    def test_cancelling_a_measurement_does_not_start_the_approach(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "shaker"
        m.scene.spout_for = lambda key: m.interrupt("用户插话") or (42., "strainer")
        with self.assertRaisesRegex(CallFailed, "用户插话"):
            m.grasp("O1", "left")
        m._execute.assert_not_called()
        self.assertFalse(m.scene.grasp_spouts)

    def test_actual_target_goto_and_manual_closure_require_separate_confirmations(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "shaker"
        m.scene.spout_for = Mock(side_effect=[None, (-104., "strainer"), None, (42., "strainer")])
        m.goto("left", key="O1", dry_run=True)
        m.scene.spout_for.assert_not_called()
        with self.assertRaisesRegex(CallFailed, "出液方向"):
            m.goto("left", key="O1")
        m._execute.assert_called_once()  # trial only
        m.goto("left", key="O1")
        self.assertFalse(m.scene.grasp_spouts)

        m.scene.contact["left"] = "O1"
        m.robot.felt = {"left"}
        m.robot.run_path = Mock()
        m.watch = SimpleNamespace(opening=set())
        with self.assertRaisesRegex(CallFailed, "出液方向"):
            m.gripper("left", "close")
        m.robot.run_path.assert_not_called()
        self.assertEqual(m.robot.felt, {"left"})
        m.scene.contact.clear()
        m._between_pads = Mock(return_value=["O1"])
        def prepare(paths, goals):
            if isinstance(goals["left"], Closing):
                goals["left"].plan(lambda _, goal: goal, 1., 0)
            return 1
        m.robot.run_path.side_effect = prepare
        m._confirm = lambda *_: {"left": m.scene.grasp_spouts.get("left")}
        self.assertEqual(m.gripper("left", "close"), ("O1", 42., "strainer"))
        self.assertFalse(m.scene.grasp_spouts)
        m.scene.held["left"] = ("O1",)
        m.gripper("left", "open")
        m.scene.held.clear()
        m._between_pads.return_value = []
        m.gripper("left", "close")
        self.assertEqual(m.scene.spout_for.call_count, 4)

    def test_failed_approach_does_not_pass_a_direction_to_the_next_target(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "shaker"
        m.scene.spout_for = Mock(return_value=(-104., "strainer"))
        m._execute.side_effect = ValueError("无逆解")
        with self.assertRaisesRegex(CallFailed, "无逆解"):
            m.grasp("O1", "left")
        self.assertFalse(m.scene.grasp_spouts)
        self.close_on(("left",))
        m._execute.side_effect = self.approach
        self.assertEqual(m.grasp("O2", "left")["attached"], "O2")
        m.scene.spout_for.assert_called_once_with("O1")

    def test_free_hand_on_the_near_side(self):
        self.motion._submit = Mock()
        self.motion.grasp("O2")
        self.assertEqual(self.motion._submit.call_args.args[1], "right")
        self.assertEqual(self.motion._submit.call_args.args[2].angles, (None, None, None))
        self.frame.world.held["right"] = ("O9",)
        self.motion.grasp("O2")
        self.assertEqual(self.motion._submit.call_args.args[1], "left")
        del self.motion._submit
        with self.assertRaisesRegex(CallFailed, "已持物"):
            self.motion.grasp("O2", "right")

    def test_asked_angles_reach_the_planner_and_are_bounded(self):
        self.motion._submit = Mock()
        self.motion.grasp("O1", pitch=90)
        self.assertEqual(self.motion._submit.call_args.args[2].angles, (90, None, None))
        with self.assertRaisesRegex(ValueError, "pitch"):
            self.motion.grasp("O1", pitch=120)

    def test_goto_follows_a_moved_target_and_gives_up_eventually(self):
        m = self.motion
        del m._execute  # use the real loop
        m.planner = SimpleNamespace(variants={})
        m.scene.held_bodies = lambda row: {}
        goal = np.zeros(6)
        m.check = lambda: None
        m._plan = Mock(side_effect=lambda *a, **k: ({"left": np.zeros((3, 6))}, {"left": "O1"}, {"left": goal},
                                                    {}, {"O1": APPROACH}, {"left": {}}))
        follower = MagicMock()
        follower.path = np.zeros((3, 6)).view(Rows)
        follower.__enter__.return_value = follower.path
        follower.goal.return_value = np.eye(4)
        m._follower = Mock(return_value=follower)
        m.robot.run_path = Mock()
        plan = m._plan.side_effect
        m._plan.side_effect = [TargetMoved("移动"), TargetMoved("移动"), plan()]
        cmd = MotionRequest(key="O1")
        with patch("x1_rua.station.motion.pose_errors", return_value=(0.0, 0.0)):
            self.assertTrue(m._execute({"left": cmd}, False)["left"]["reached"])
        m.robot.run_path.assert_called_once()
        m._plan = Mock(side_effect=TargetMoved("移动"))
        with self.assertRaises(TargetMoved):
            m._execute({"left": cmd}, False)
        self.assertEqual(m._plan.call_count, 6)
        m.robot.run_path.assert_called_once()

    def test_closing_binds_only_an_unambiguous_object_between_the_pads(self):
        m = self.motion
        at = np.eye(4)
        at[:3, 3] = ITEM["center"]
        m.robot.pose = lambda a, r: at
        self.assertEqual(m._between_pads("left"), ["O1"])
        self.frame.items["O2"]["center"] = (0.71, 0.2, 0.2)
        self.assertEqual(m._between_pads("left"), ["O1", "O2"])
        at[0, 3] = 0.3
        self.assertEqual(m._between_pads("left"), [])

    def test_collision_message_names_objects_and_suggests_another_grasp(self):
        items = {"O1": {"label": "瓶子"}, "O2": {"label": "杯子"}}
        held = {"left": ("O1",), "right": ("O2",)}
        self.assertIn("或抓法", explain("碰撞 O1 / right.palm", items, held))
        self.assertIn("瓶子 / 杯子", explain("碰撞 O1 / O2", items, held))
        self.assertNotIn("抓法", explain("碰撞 left.J4 / table", items, held))

    def test_blocked_open_explains_external_obstruction(self):
        m = self.motion
        m.scene.rpc = Mock()
        m.robot.grip_result = lambda arm, goal, steps, st: SimpleNamespace(
            goal=goal, opening=st.gripper, holding=st.holding, attached=None
        )
        jammed = SimpleNamespace(holding=None, gripper=0.77, width_m=0.075)
        m.robot.state = lambda: {"left": jammed, "right": jammed}
        with self.assertRaisesRegex(CallFailed, r"left 未确认松爪.*0\.77.*外物"):
            m._confirm({"left": 1.0}, {}, {"left": jammed}, 38)
        m.scene.held["left"] = ("O1",)
        opened = SimpleNamespace(holding=None, gripper=0.98, width_m=0.095)
        m.robot.state = lambda: {"left": opened, "right": opened}
        with self.assertRaises(CallFailed) as exc:
            m._confirm({"left": 1.0}, {}, {"left": opened}, 38)
        self.assertEqual(exc.exception.text, "left 未确认松爪")


class PlaceTests(Fixture):
    def setUp(self):
        super().setUp()
        m = self.motion
        local = np.eye(4)
        local[:3, 3] = DEFAULT_TCP_OFFSET + [0.6, 0.2, 0.3]
        m.scene.held = {"left": ("O1", local, ITEM["size"])}
        table = SimpleNamespace(center=np.zeros((1, 3)), half=np.array([1, 1, 0.1]))
        self.frame.world = World(table, (), None, m.scene.held)
        self.frame.seq, self.frame.stamp, self.frame.row = 3, 0., self.row
        m.stats, m.robot.emit, m.robot.call_id = [], Mock(), "T2.A1"
        m.scene.held_bodies = Mock(return_value={})
        m.coordinator = SimpleNamespace(sent={})
        m._fixed = Mock()
        m._grips = Mock()
        self.trace = self.enterContext(patch("x1_rua.station.place.trace"))
        self.trace.return_value = Path({"left": np.ones((2, 6))}, clearance=.01)
        self.descend = self.enterContext(patch("x1_rua.station.place.descend"))
        self.descend.return_value = SimpleNamespace(
            contact=SimpleNamespace(stop_reason="J2 负载减轻", unloaded=3.08, followed_mm=4.3))

    def positioning(self, *, dz=0, pitch=0):
        from x1_rua.l1.robot import angles

        m = self.motion
        del m._execute  # use the real arrival check with a known pose error
        goal = np.r_[0, 0, dz, angles(np.eye(4))]
        goal[3] += pitch
        m._plan = Mock(return_value=({"left": []}, {}, {"left": goal}, {}, {}, {"left": {}}))
        m.robot.run_path = Mock()
        return goal

    def test_held_center_height_offset_allows_descent_without_opening(self):
        self.positioning(dz=0.0233, pitch=5.1)
        m = self.motion
        ticket = m.goto("left", [0.6, 0.2, 0.31], point="center", wait=False)["ticket"]
        m.join()
        moved = m.motion_status(ticket)
        self.assertTrue(moved["reached"])
        self.assertIsNone(moved["err_mm"])
        self.assertIsNone(moved["err_deg"])
        placed = m.goto("left", [0.6, 0.2, 0.2], point="center", contact=True)
        self.descend.assert_called_once()
        m._grips.assert_not_called()
        self.assertEqual((placed["stop_reason"], placed["attached"]), ("J2 负载减轻", "O1"))

    def test_height_allowance_only_applies_to_held_center_targets(self):
        self.positioning(dz=0.0224)
        for move in ({"by": [0, 0, 0.08], "point": "center"}, {"target": [0.6, 0.2, 0.3]}):
            with self.assertRaisesRegex(CallFailed, "未确认到位"):
                self.motion.goto("left", **move)

    def test_positioning_limits_still_block_before_descent(self):
        goal = self.positioning()
        for dx, dz, pitch in ((0, 0.026, 0), (0.016, 0.022, 0), (0, 0.022, 11)):
            goal[[0, 2, 3]] = dx, dz, pitch
            with self.assertRaisesRegex(CallFailed, "未确认到位"):
                self.motion.goto("left", [0.6, 0.2, 0.2], point="center", contact=True)
        self.descend.assert_not_called()
        self.motion._grips.assert_not_called()

    def test_contact_trial_checks_approach_and_descent_without_motion(self):
        m = self.motion
        m._plan = Mock(return_value=({"left": np.ones((2, 6))},))
        result = m.goto("left", [.6, .2, .2], contact=True, point="center", dry_run=True)
        self.assertTrue(result["feasible"])
        self.assertIsNone(result["reached"])
        np.testing.assert_array_equal(self.trace.call_args.args[2][:6], np.ones(6))
        self.descend.assert_not_called()
        m._execute.assert_not_called()
        self.assertFalse(m.jobs)

    def test_tilted_profile_uses_its_lowest_point_and_logs_one_descent_witness(self):
        from scipy.spatial.transform import Rotation

        geometry = geometry_from_item(dict(ITEM, wall_profile=(.018, .034)))
        self.frame.world.models["O1"] = SimpleNamespace(geometry=geometry)
        self.motion.scene.held["left"][1][:3, :3] = Rotation.from_euler("x", 30, degrees=True).as_matrix()
        pair = ("left_arm_gripper_claw_link", "table")
        hit = Check(-.001, " / ".join(pair) + " 碰撞", "left", 8, pair, (.6, .2, .1))
        self.trace.side_effect = RouteBlocked(hit.reason, hit)
        result = self.motion.goto("left", contact=True, dry_run=True)
        self.assertFalse(result["feasible"])
        self.assertIn("接触下放", result["reason"])
        log, = self.motion.stats
        self.assertEqual(log["cause"], "collision")
        self.assertEqual(log["collision"]["sample"], 8)
        self.assertEqual(log["geometry_revisions"], {"O1": geometry.revision})
        expected = .3 - .1 * np.cos(np.pi / 6) - .018 * .5
        self.assertAlmostEqual(log["foot_z_m"], expected)
        self.assertAlmostEqual(log["descent_m"], expected - .1 + BEYOND_M)
        self.descend.assert_not_called()

    def test_unknown_bottom_never_uses_the_visible_patch_for_positioning_or_descent(self):
        geometry = replace(geometry_from_item(ITEM), missing=("bottom",))
        self.frame.world.models["O1"] = SimpleNamespace(geometry=geometry)
        for target in (None, [.6, .2, .2]):
            trial = self.motion.goto("left", target, point="center", contact=True, dry_run=True)
            self.assertFalse(trial["feasible"])
            self.assertIn("最低点未知", trial["reason"])
            with self.assertRaisesRegex(CallFailed, "最低点未知"):
                self.motion.goto("left", target, point="center", contact=True)
        self.motion._execute.assert_not_called()
        self.trace.assert_not_called()
        self.descend.assert_not_called()

    def test_in_place_only_lowers_and_reports_still_bound(self):
        result = self.motion.goto("left", contact=True)
        self.motion._execute.assert_not_called()
        self.descend.assert_called_once()
        self.motion._grips.assert_not_called()
        self.assertEqual(result["status"], "completed")
        self.assertEqual((result["stop_reason"], result["j2_drop"], result["followed_mm"]), ("J2 负载减轻", 3.08, 4.3))
        self.assertEqual((result["attached"], result["opening"], result["holding"]), ("O1", 0.69, True))

    def test_target_positions_the_object_then_descends_from_feedback_on_one_ticket(self):
        m = self.motion
        target = np.array([0.58, 0.18, 0.2])

        def position(commands, trial):
            self.assertFalse(trial)
            cmd = commands["left"]
            self.assertEqual(cmd.point, "center")
            np.testing.assert_allclose(cmd.at, target + [0, 0, POSITION_TOLERANCE_MM / 1000])
            self.descend.assert_not_called()
            m.scene.held["left"][1][:3, 3] = DEFAULT_TCP_OFFSET + [0.58, 0.18, 0.212]

        m._execute.side_effect = position
        ticket = m.goto("left", target, contact=True, wait=False)["ticket"]
        m.join()
        self.assertEqual(m.motion_status(ticket)["status"], "completed")
        self.assertEqual(len(m.done), 1)
        m._execute.assert_called_once()
        np.testing.assert_allclose(m._fixed.call_args.args[1].by, [0, 0, -(0.012 + BEYOND_M)])
        self.assertEqual(m.motion_status(ticket)["stop_reason"], "J2 负载减轻")
        m._grips.assert_not_called()

    def test_failed_positioning_does_not_lower_or_open(self):
        self.motion._execute.side_effect = ValueError("终点无逆解")
        with self.assertRaisesRegex(CallFailed, "无逆解"):
            self.motion.goto("left", [0.8, 0.1, 0.2], contact=True)
        self.descend.assert_not_called()
        self.motion._grips.assert_not_called()

    def test_no_contact_after_positioning_keeps_grip(self):
        self.descend.return_value.contact = SimpleNamespace(stop_reason="行程结束", unloaded=0.64, followed_mm=13.9)
        result = self.motion.goto("left", [0.6, 0.2, 0.2], point="center", contact=True)
        self.assertEqual((result["status"], result["stop_reason"], result["attached"]), ("completed", "行程结束", "O1"))
        self.motion._grips.assert_not_called()


class QueueTests(Fixture):
    """What is remembered, reported and stopped."""

    def job(self, arm="left", run=None, wait=False):
        run = run or (lambda: {arm: {"status": "completed", "lowered_mm": 40}})
        return self.motion.submit(arm, "goto", run, wait, lambda: "下放 瓶子")

    def test_a_ticket_has_every_field_from_the_start(self):
        go = Event()
        ticket = self.job(run=lambda: go.wait(2) and {"left": {"status": "completed", "lowered_mm": 40}})["ticket"]
        running = self.motion.motion_status(ticket)
        self.assertEqual(running["status"], "running")
        self.assertLessEqual(set(FIELDS["goto"]), set(running))
        self.assertIsNone(running["lowered_mm"])
        go.set()
        self.motion.join()
        done = self.motion.motion_status(ticket)
        self.assertEqual((done["status"], done["lowered_mm"]), ("completed", 40))
        self.assertLessEqual(set(FIELDS["goto"]), set(done))
        for kind in ("pour", "shake"):
            self.assertIn("message", FIELDS[kind])

    def test_what_was_done_and_what_failed_is_kept(self):
        def fail():
            raise ValueError("没有看到桌面")

        self.job(wait=True)
        with self.assertRaisesRegex(CallFailed, "没有看到桌面"):
            self.job(run=fail, wait=True)
        self.assertEqual(self.motion.done, ["T2 · left 下放 瓶子", "T2 · left 下放 瓶子，未完成：没有看到桌面"])
        self.assertEqual(self.motion.doing, [])

    def test_an_interruption_stops_both_arms_until_resume(self):
        m = self.motion
        started = Event()

        def run():
            started.set()
            m.abort.wait(2)
            raise Paused()  # as the executor does

        self.job(run=run)
        self.job("right")
        self.job()  # waits behind the running one
        started.wait(2)
        m.interrupt("用户插话")
        m.interrupt("别的原因")
        with self.assertRaisesRegex(CallFailed, "用户插话"):
            m.join()
        self.assertTrue(m.abort.is_set())
        self.assertIn("T2 · left 下放 瓶子，未完成：用户插话", m.done)
        with self.assertRaisesRegex(CallFailed, "用户插话"):
            self.job(wait=True)
        m.resume()
        self.assertEqual(self.job(wait=True)["lowered_mm"], 40)

    def test_what_may_not_stop_half_way_ends_first(self):
        m = self.motion
        with m.uninterrupted():
            m.interrupt("没夹牢")
            self.assertEqual((m.halt, m.abort.is_set()), ("没夹牢", False))
        self.assertTrue(m.abort.is_set())
        with self.assertRaisesRegex(CallFailed, "没夹牢"), m.uninterrupted():
            self.fail("began after the request")

    def test_a_wait_ends_with_the_interruption(self):
        m = self.motion
        m.robot.wait = Mock(side_effect=lambda n: m.interrupt("停"))
        with self.assertRaisesRegex(CallFailed, "停"):
            m.wait(100)
        m.robot.wait.assert_called_once()

    def test_a_lost_hold_names_the_object(self):
        m = self.motion
        m.on_slip = Mock()
        self.frame.items["O1"]["label"] = "瓶子"
        m.scene.held = {"left": ("O1",)}
        m._slipped("left", 0.05)
        self.assertIn("left 没夹牢瓶子", m.on_slip.call_args.args[0])

    def test_calibrated_direction_tracks_the_turn_of_the_vessel(self):
        m = self.motion
        with patch("x1_rua.station.motion.skills.vessel", return_value={"spout_deg": -130}):
            self.assertAlmostEqual(m.spout("O2"), np.radians(-130))
            m.scene.turned["O2"] = 0.1
            self.assertAlmostEqual(m.spout("O2"), np.radians(-130) + 0.1)

    def test_strainer_is_measured_at_each_pickup_in_the_current_grasp_axes(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "shaker"
        m.scene.turned["O1"] = np.radians(35)
        m.scene.spout_for = Mock(side_effect=[(-104, "strainer"), (42, "strainer")])
        for arm, expected in (("left", -104), ("right", 42)):
            m._ask_spout("O1", arm)
            key, degrees, feature = m.scene.grasp_spouts.pop(arm)
            m.scene.held = {arm: (key,)}
            m.scene.pickup_items = {arm: {"spout": (degrees, ""), "spout_feature": feature}}
            self.assertAlmostEqual(np.degrees(m.spout(key)), expected)

    def test_an_interruption_during_a_trial_ends_the_turn_and_esc_the_session(self):
        m = self.motion
        m._aim = Mock(return_value=SimpleNamespace(load={}, pose=np.zeros(6)))

        def search(*_, **__):
            m.interrupt("用户插话")
            raise Paused()

        m._execute = Mock(side_effect=search)
        with self.assertRaisesRegex(CallFailed, "用户插话"):
            m.goto("left", [0.7, 0.2, 0.3], dry_run=True)
        m.resume()
        m._execute = Mock(side_effect=Paused)
        with self.assertRaises(Paused):
            m.goto("left", [0.7, 0.2, 0.3], dry_run=True)

    def test_unconfigured_vessel_ignores_old_mouth_estimates(self):
        m = self.motion
        m.scene.held["right"] = ("O1",)
        m.scene.pickup_items = {"right": {"spout": (90.0, "")}}
        self.assertIsNone(m.spout("O1"))

    def test_directional_vessel_still_requires_a_measurement(self):
        m = self.motion
        self.frame.items["O1"]["label"] = "雪克壶"
        m.scene.held["right"] = ("O1",)
        m.scene.pickup_items = {"right": {}}
        with self.assertRaisesRegex(ValueError, "抓取前未确认"):
            m.spout("O1")


class Rows(np.ndarray):
    track = SimpleNamespace(moving=False, center=np.array(ITEM["center"]))


if __name__ == "__main__":
    unittest.main()
