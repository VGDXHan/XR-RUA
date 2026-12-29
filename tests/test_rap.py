"""Offline request and recovery contracts. No driver, executor, simulator or remote model."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from threading import Condition, Lock
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from x1_rua import rap, skills
from x1_rua.action import finding
from x1_rua.l0.geometry import World
from x1_rua.l0.kinematics import X1BimanualKinematics
from x1_rua.l1.object_geometry import geometry_from_item
from x1_rua.l1.object_model import model_of
from x1_rua.l1.scene import Attachment, Relations
from x1_rua.l1.tracking import WorldSnapshot
from x1_rua.prompts import Prompts
from x1_rua.recovery import DeviceRecord, basis
from x1_rua.station.motion import Motion
from x1_rua.station.scene import StationScene


class PromptContracts(unittest.TestCase):
    def test_catalog_reads_only_header_and_editor_validates_body(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(skills, "DIRECTORY", root))
        book = root / "inspect" / "SKILL.md"
        book.parent.mkdir()
        header = "---\nname: 检查\ndescription: 复查外观\n---\n"
        book.write_text(header)
        catalog = skills.catalog()
        self.assertEqual(catalog["inspect"].description, "复查外观")
        with self.assertRaisesRegex(ValueError, "正文"):
            skills.parse(header, book.parent)
        book.write_text(header + "工具说明")
        self.assertEqual(catalog["inspect"].body, "工具说明")
        with self.assertRaisesRegex(ValueError, "description"):
            skills.parse(header.replace("description", "when") + "工具说明", book.parent)

    def test_python_view_schema(self):
        tools = {t["function"]["name"]: t["function"]["parameters"]["properties"]
                 for t in Prompts(station=True).tools}
        self.assertEqual(tools["python"]["views"]["items"]["enum"], ["head", "left_wrist", "right_wrist"])

    def test_independent_availability_and_hidden_skill_methods(self):
        from x1_rua.agent.tools import Effect, ToolRegistry

        api = ToolRegistry(Mock())
        api.register("place", Mock(), Effect.MOTION)
        api.register("shake", Mock(), Effect.MOTION, skill="shake")
        api.freeze()
        task = SimpleNamespace(prompts=Prompts(station=True), robot=SimpleNamespace(api=api))
        left = SimpleNamespace(at=(0.5, 0.2, 0.2), angles=(0, 0, 0), gripper=0.5, goal=0.5, effort=-1.0,
                               holding=True, width_m=0.075)
        right = SimpleNamespace(at=(0.5, -0.2, 0.2), angles=(0, 0, 0), gripper=0.0, goal=0.0, effort=0.0,
                                holding=False, width_m=None)
        state = {"left": left, "right": right}
        robot = SimpleNamespace(live_scene=None, device=SimpleNamespace())
        decl = rap.declarations(task)
        self.assertIn("X1/left | 左臂 left / 夹爪 / 腕相机 left_wrist | 6-DoF 运动、夹持、RGB", decl)
        self.assertNotIn("state", decl)
        self.assertNotIn("goto", decl)
        self.assertNotIn("bind", decl)
        self.assertNotIn("等待每步", decl)
        self.assertNotIn("当前空手", decl)
        self.assertNotIn("缺少同步图像", decl)
        self.assertNotIn("摇酒", decl)
        obs = rap.observations(
            robot, state, None, {}, "", task=task,
            frames={"head": SimpleNamespace(depth=None)}, missing=["right_wrist"],
        )
        self.assertIn("- X1/head：深度测量（缺少当前深度）", obs)
        self.assertIn("- X1/right/right_wrist：RGB（缺少同步图像）", obs)
        self.assertNotIn("当前空手", obs)
        self.assertNotIn("bind", obs)
        obs2 = rap.observations(
            robot, state, None, {}, "", task=task,
            frames={"head": SimpleNamespace(depth=np.ones((2, 2)))}, missing=[],
        )
        self.assertNotIn("### 当前受限", obs2)

    def test_reference_images_by_skill_alias(self):
        from x1_rua.skills import references
        self.assertEqual(len(references("shaker")), 0)
        self.assertEqual(len(references("带冰杯")), 4)
        self.assertEqual(references("靠垫"), [])

    def test_trace_reads_visible_objects_and_ignores_prior_or_held_geometry(self):
        from x1_rua.trace_perception import _objects
        text = ("[Observations]\nO3 白色盒子 可见 中心=[0.5,0.1,0.2] 尺寸=[0.1,0.1,0.2]\n"
                "O4 水瓶 left 中心=[0.5,0.2,0.2] 尺寸=[0.1,0.1,0.2]")
        self.assertEqual(_objects(text), {"白色盒子": dict(num=3, center=[.5, .1, .2], size=[.1, .1, .2])})

    def test_refresh_result_preserves_identity_and_the_reason_when_unchanged(self):
        found = dict(id="O4", label="容器", found=True)
        self.assertEqual(rap.evidence({"finding": finding(found)}), "命中 O4 容器")
        for refreshed, reason in ((True, ""), (False, "轮廓未确认")):
            result = finding(dict(found, refreshed=refreshed, refresh_reason=reason, geometry_missing=("bottom",)))
            text = rap.evidence({"finding": result})
            self.assertIn(f"refreshed={refreshed}", text)
            self.assertIn("bottom", text)
            if not refreshed:
                self.assertIn(reason, text)

    def test_rap_shows_only_confirmed_endpoints_and_belongs_to_one_exposure(self):
        item = dict(label="容器", shape="cylinder", center=(.56, .29, .22), size=(.06, .06, .08), visible=True)
        item["geometry"] = replace(geometry_from_item(item), missing=("bottom",), revision=3)
        model = model_of("O1", None, item, 13, 20., np.eye(3), np.empty((0, 3)))
        relations = Relations(2, {}, {}, {}, {}, {})
        frame = WorldSnapshot(13, 11., 20., np.zeros(14), None, None, {"O1": item},
                              World(None, (), None, {}), models={"O1": model}, relations=relations)
        robot = SimpleNamespace(live_scene=SimpleNamespace(homes={"O2": (0., 0., 0.)}), device=SimpleNamespace())
        arm = SimpleNamespace(at=(.5, .1, .3), angles=(0., 0., 0.), gripper=.9, goal=.9,
                              holding=False, width_m=.08, effort=0.)
        obs = rap.observations(robot, {"left": arm, "right": arm}, frame, {"left": ("O2",)}, "")
        self.assertNotIn("O2", obs)
        self.assertIn("中心=null 尺寸=null", obs)
        self.assertIn("t=20.000000s 几何v3 未确认=bottom", obs)
        self.assertIn("顶部=[0.56,0.29,0.26]", obs)
        self.assertNotIn("底部=", obs)

    def test_failed_move_is_separate_from_submit_wait_and_skipped_lines(self):
        reason = "未确认到位 18.5 mm / 3.0°"
        data = dict(actions=[
            dict(id="T1.A1", statement_id="T1.S1", name="goto", status="FAILED", ticket=1,
                 result=str(dict(reason=reason, reached=False))),
            dict(id="T1.A2", statement_id="T1.S2", name="wait", status="INTERRUPTED", reason=reason)],
            statements=[dict(id="T1.S3", status="SKIPPED")],
            feedback="[异常后双臂实测]\nleft: old\nBlocked: " + reason,
            error="Blocked: " + reason)
        text = rap.execution(data)
        self.assertEqual(text.count(reason), 1)
        self.assertIn("- goto 失败（运动票据 #1）：Blocked: " + reason, text)
        self.assertIn("- wait 中断：未完成 goto", text)
        self.assertIn("未执行（跳过）：T1.S3", text)
        self.assertNotIn("old", text)

    def test_place_end_reports_an_unknown_window_without_claiming_release(self):
        result = dict(stop_reason="行程结束", lowered_mm=6.5, followed_mm=None, j2_drop=0.6, attached="O1")
        text = rap.execution(dict(actions=[dict(id="T1.A1", name="place", status="COMPLETED", result=str(result))]))
        self.assertIn("下放 6.5 mm，停止原因 行程结束，未松爪", text)
        self.assertIn("跟随位移未知，绑定 O1", text)

    def test_empty_tracking_is_explicit_in_observations_and_execution_events(self):
        from x1_rua.duplex import Ledger

        frame = SimpleNamespace(seq=1, received=0.0, items={}, world=SimpleNamespace(table=True, body_joints={}))
        arm = SimpleNamespace(at=(0.5, 0.0, 0.3), angles=(0, 0, 0), gripper=0.5, goal=0.5, effort=-1.0,
                              holding=True, width_m=0.075)
        empty = SimpleNamespace(at=(0.5, -0.2, 0.2), angles=(0, 0, 0), gripper=0.0, goal=0.0, effort=0.0,
                                holding=False, width_m=None)
        robot = SimpleNamespace(live_scene=None, device=SimpleNamespace())
        obs = rap.observations(robot, {"left": arm, "right": empty}, frame, {}, "")
        self.assertIn("### 跟踪对象\n无", obs)
        self.assertIn("left 有接触，身份、抓握关系及原位未确认", obs)

        results = {"things": []}
        ledger_robot = SimpleNamespace(api=results, emit=Mock(), dispatch=lambda name, *_: results[name], call_id=None)
        ledger = Ledger(ledger_robot, 1)
        ledger.rows.append({"id": "T1.S1", "line": 1, "code": "list(robot.things)", "status": "RUNNING", "early": False})
        ledger.index = 0
        ledger.dispatch("things", (), {})
        results["things"] = [{"id": "O1", "label": "雪克壶"}, {"id": "O2", "label": "带冰杯"}]
        ledger.dispatch("things", (), {})
        self.assertEqual(ledger.calls[0]["result"], "0 个跟踪对象")
        self.assertEqual(ledger.calls[1]["result"], "2 个跟踪对象：O1 雪克壶、O2 带冰杯")
        events = rap.execution({"actions": ledger.calls, "statements": ledger.rows})
        self.assertIn("- L1 things 成功：0 个跟踪对象", events)
        self.assertIn("- L1 things 成功：2 个跟踪对象：O1 雪克壶、O2 带冰杯", events)
        # Empty property lookups (no result/reason) are filtered out of model-facing execution events.
        empty_read = [{"id": "T1.A3", "statement_id": "T1.S1", "name": "things", "status": "COMPLETED"}]
        self.assertEqual(rap.execution({"actions": empty_read, "statements": []}), "")

        station = Prompts(station=True)
        self.assertNotIn("robot.bind(", station.system)
        self.assertIn("调用与输出：", station.system)
        self.assertIn("实测为准：", station.system)
        self.assertIn("异常处理：", station.system)
        self.assertIn("收尾：", station.system)
        self.assertIn("不能只传 prompt", station.system)
        self.assertIn("通用的英文类别词", station.system)
        self.assertIn("头部相机原图像素", station.system)
        self.assertNotIn("用 print() 查看结果", station.no_output)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.kin = X1BimanualKinematics()
        self.frame = SimpleNamespace(world=SimpleNamespace(
            body_joints=dict(lift_joint=0.3, left_wheel_joint=0, right_wheel_joint=0)))
        self.origin = basis(self.frame, self.kin, "bench")
        self.initial = np.arange(14, dtype=float) * 0.01

    def station(self, arm):
        s = object.__new__(StationScene)
        s.cv = Condition()
        s.revision = 0
        s.relation_version, s.release_events = 0, {}
        s.held, s.homes, s.last_homes, s.home_bases, s.turned = {}, {}, {}, {}, {}
        s.pickups, s.pickup_items, s.reached = {}, {}, {}
        s.grasp_spouts, s.contact = {}, {}
        joints = self.initial[:6]
        at = self.kin.fk_and_jacobian(arm, joints)[0][:3, 3]
        state = SimpleNamespace(at=at, angles=(0, 0, 0), holding=True, effort=-1, width_m=.07, joints=joints)
        s.robot = SimpleNamespace(plan=SimpleNamespace(kin=self.kin), state=lambda: {arm: state},
                                  identify=Mock(), run_path=Mock())
        s.trackers = {"O1": SimpleNamespace(label="水瓶", query="water bottle")}
        s.frame = self.frame
        self.frame.items = {"O1": dict(label="水瓶", shape="cylinder", size=(.07, .07, .2),
                                       center=at.copy(), visible=True, depth_source="lingbot")}
        s.fresh = s.current = lambda: self.frame
        s.find = Mock(return_value={"found": True, "id": "O1"})
        return s

    def binding(self, arm):
        scene = self.station(arm)
        scene.tilts = {}
        scene.robot.device = SimpleNamespace(physical=SimpleNamespace(record=None, save=Mock()))
        scene.current = Mock(return_value=scene.frame)
        q = object.__new__(Motion)
        q.scene, q.robot, q.attachment_lock = scene, scene.robot, Lock()
        q.submit = lambda side, kind, run, wait, text: run()[side]
        return q

    def test_bind_without_prior_record_or_actuation(self):
        for arm in ("left", "right"):
            q = self.binding(arm)
            scene = q.scene
            state = q.robot.state()[arm]
            flange = self.kin.fk_and_jacobian(arm, state.joints, tcp_offset=None)[0]
            # The cylinder stands beyond the pad centre, clear of the palm.
            center = state.at + flange[:3, 0] * .033
            scene.frame.items["O1"]["center"] = center
            result = q.bind(arm, "O1")
            self.assertEqual(result, {"attached": "O1", "holding": True, "width_m": .07})
            key, local, size = scene.held[arm]
            self.assertEqual((key, size), ("O1", (.07, .07, .2)))
            np.testing.assert_allclose((flange @ local)[:3, 3], center, atol=1e-6)
            self.assertIsNone(scene.homes[key])
            self.assertIsNone(scene.last_homes[key])
            self.assertIsNone(scene.pickup_items[arm]["center"])
            self.assertEqual(scene.revision, 1)
            q.robot.device.physical.save.assert_called_once_with(arm)
            q.robot.run_path.assert_not_called()

    def test_partial_pickup_recovers_the_home_only_from_the_same_grasp(self):
        scene = self.binding("left").scene
        item = self.frame.items["O1"]
        partial = replace(geometry_from_item(item), missing=("bottom",))
        item.update(geometry=partial, center_offset=(0., 0., .005))
        scene.attachment("attach", "O1", "left")
        self.assertIsNone(scene.homes["O1"])
        self.assertIsNone(scene.last_homes["O1"])
        binding = scene.held["left"]
        pose = self.kin.fk_and_jacobian("left", self.initial[:6], tcp_offset=None)[0] @ binding.local
        row = self.initial.copy()
        row[0] += .15  # update seen after the object has moved
        flange = self.kin.fk_and_jacobian("left", row[:6], tcp_offset=None)[0]
        now = flange @ binding.local
        offset = (0., 0., -.025)
        center = now[:3, 3] + now[:3, :3] @ np.subtract(offset, binding.center_offset)
        complete = replace(geometry_from_item(dict(item, size=(.07, .07, .26))), revision=2)
        seen = dict(item, geometry=complete, center_offset=offset, size=complete.size, center=center)
        model = model_of("O1", None, seen, 3, 10., now[:3, :3], np.empty((0, 3)))
        relations = scene.relation_snapshot().refined({"O1": model}, self.kin, row)
        scene._accept_refinements(SimpleNamespace(relations=relations, items={"O1": seen}))
        expected = pose[:3, 3] - [0., 0., .03]
        np.testing.assert_allclose(scene.homes["O1"], expected)
        np.testing.assert_allclose(scene.last_homes["O1"], expected)
        np.testing.assert_allclose(scene.pickup_items["left"]["center"], expected)
        np.testing.assert_allclose((flange @ scene.held["left"].local)[:3, 3], center)
        self.assertIsNone(scene.held["left"].pickup_origin)

    def test_later_pickup_never_overwrites_an_unknown_first_pickup(self):
        scene = self.binding("left").scene
        item = self.frame.items["O1"]
        complete = geometry_from_item(item)
        item["geometry"] = replace(complete, missing=("bottom",))
        scene.attachment("attach", "O1", "left")
        hand = scene.robot.state()["left"]
        hand.holding, hand.gripper = False, 1.
        scene.attachment("detach", "O1", "left")
        hand.holding = True
        item["geometry"] = complete
        scene.attachment("attach", "O1", "left")
        self.assertIsNone(scene.homes["O1"])
        self.assertIsNotNone(scene.last_homes["O1"])
        self.assertNotIn("O1", scene.release_events)

    def test_bind_needs_contact_current_depth_and_one_matching_body(self):
        for case in ("empty", "unknown", "effort", "width", "outside", "ambiguous", "occluded", "raw", "lost", "held"):
            with self.subTest(case=case):
                q = self.binding("left")
                s = q.scene
                item = s.frame.items["O1"]
                state = q.robot.state()["left"]
                if case in ("empty", "unknown"):
                    state.holding = False if case == "empty" else None
                elif case == "effort":
                    state.effort = None
                elif case == "width":
                    state.width_m = .04
                elif case == "outside":
                    item["center"][0] += .2
                elif case == "ambiguous":
                    s.frame.items["O2"] = item.copy()
                elif case == "occluded":
                    item["source"] = "occluded"
                elif case == "raw":
                    item["depth_source"] = "raw"
                elif case == "lost":
                    item["visible"] = False
                else:
                    s.held["right"] = ("O1", None, item["size"])
                with self.assertRaises(ValueError):
                    q.bind("left", "O1")
                self.assertNotIn("left", s.held)
                self.assertEqual(s.revision, 0)
                q.robot.device.physical.save.assert_not_called()
                q.robot.run_path.assert_not_called()

    def prior(self, arm="left"):
        scene = self.station(arm)
        state = scene.robot.state()[arm]
        flange = self.kin.fk_and_jacobian(arm, state.joints, tcp_offset=None)[0]
        pose = np.eye(4)
        pose[:3, 3] = state.at
        geometry = geometry_from_item(self.frame.items["O1"])
        scene.held[arm] = Attachment("O1", np.linalg.inv(flange) @ pose, geometry, 1, 0.)
        scene.pickup_items[arm] = {"size": [.07, .07, .2], "spout": (-85, ""), "spout_feature": "strainer"}
        scene.homes["O1"], scene.last_homes["O1"] = [.6, .1, .2], [.7, .2, .2]
        scene.home_bases["O1"] = self.origin, self.origin
        doc = DeviceRecord("device-a", "bench", self.folder)
        doc.write(self.initial, scene)
        self.assertNotIn("goal", doc.path.read_text())
        return DeviceRecord("device-a", "bench", self.folder)

    def test_each_hand_rebased_and_verified_without_actuation(self):
        for arm in ("left", "right"):
            doc = self.prior(arm)
            self.frame.world.body_joints["lift_joint"] = .4
            scene = self.station(arm)
            doc.recover(scene)
            scene.robot.run_path.assert_not_called()
            self.assertEqual(scene.held[arm][0], "O1")
            self.assertEqual(scene.pickup_items[arm]["spout"], [-85, ""])
            self.assertEqual(scene.pickup_items[arm]["spout_feature"], "strainer")
            self.assertFalse(doc.pending)
            np.testing.assert_allclose(scene.homes["O1"], [.6, .1, .1])
            np.testing.assert_allclose(scene.last_homes["O1"], [.7, .2, .1])
            np.testing.assert_allclose(doc.initial, self.initial.reshape(2, 7)[:, :6])
            scene.held.clear()
            doc.write(self.initial, scene)
            self.assertFalse(DeviceRecord("device-a", "bench", self.folder).pending)

    def test_changed_base_never_invents_a_location(self):
        doc = self.prior()
        scene = self.station("left")
        self.frame.world.body_joints["left_wheel_joint"] = 1
        doc.recover(scene)
        self.assertTrue(scene.held)
        self.assertIsNone(scene.homes["O1"])
        self.assertIsNone(scene.last_homes["O1"])

    def test_reconnect_verifies_live_envelope_and_preserves_fresh_geometry(self):
        for dims, missing, expected in (((.072, .072, .202), (), True), ((.11, .11, .2), (), False),
                                        ((.07, .07, .2), ("bottom",), False)):
            with self.subTest(dims=dims, missing=missing):
                record = self.prior()
                scene = self.station("left")
                item = self.frame.items["O1"]
                geometry = replace(geometry_from_item(dict(item, payload_size=dims)), revision=8, missing=missing)
                item["geometry"] = geometry
                model = model_of("O1", scene.trackers["O1"], item, 1, 10., np.eye(3), np.empty((0, 3)))
                frame = WorldSnapshot(1, 10., 10., self.initial, None, None, self.frame.items,
                                      World(None, (), None, {}, body_joints=self.frame.world.body_joints),
                                      models={"O1": model})
                scene.frame = frame
                scene.fresh = scene.current = lambda: frame
                record.recover(scene)
                self.assertEqual(bool(scene.held), expected)
                if expected:
                    self.assertIs(scene.held["left"].geometry, geometry)
                    self.assertEqual(scene.held["left"].size, dims)
                scene.robot.run_path.assert_not_called()

    def test_separate_devices_and_calibrations(self):
        doc = self.prior()
        self.assertFalse(DeviceRecord("device-b", "bench", self.folder).pending)
        data = json.loads(doc.path.read_text())
        data["urdf"] = "old"
        doc.path.write_text(json.dumps(data))
        other = DeviceRecord("device-a", "bench", self.folder)
        self.assertFalse(other.pending)
        self.assertIsNone(other.initial)

    def test_uncertain_missing_or_changed_load_never_binds(self):
        for change in (dict(visible=False), dict(remembered=True), dict(label="另一个"),
                       dict(source="occluded"), dict(depth_source="sensor"), dict(center=[0, 0, 0]),
                       dict(size=(.14, .14, .18))):
            doc = self.prior()
            scene = self.station("left")
            scene.frame.items["O1"].update(change)
            doc.recover(scene)
            self.assertFalse(scene.held, change)
            self.assertIn("复核未通过", doc.notes["left"])
            scene.robot.run_path.assert_not_called()

    def test_empty_or_unconfirmed_no_identification(self):
        for holding in (False, None):
            doc = self.prior()
            scene = self.station("left")
            scene.robot.state()["left"].holding = holding
            doc.recover(scene)
            self.assertFalse(scene.held)
            self.assertEqual(bool(doc.pending), holding is None)
            scene.find.assert_not_called()
