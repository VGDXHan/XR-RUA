"""When the next block is written early, and when it can be used. A fake station, no network, no hardware."""

import unittest
from threading import Condition, Event
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from tests.test_inbox import Model, SessionCase, finish, until
from x1_rua.agent.lookahead import disturbed, foreseeable
from x1_rua.l0.camera import Frame
from x1_rua.l0.geometry import World
from x1_rua.l1.tracking import SceneFrame

MOTIONS = {"goto", "grasp", "place", "gripper", "pour", "shake", "execute"}
EMPTY = np.empty((0, 3))


def thing(x, **fields):
    known = {"label": "物", "visible": True, "center": (x, 0.0, 0.2), "size": (0.07, 0.07, 0.1), "shape": "cylinder"}
    return known | fields


def frame(held=None, received=0.0, **items):
    bodies = {arm: (key, np.eye(4), (0.07, 0.07, 0.1)) for arm, key in (held or {}).items()}
    world = World(None, (), cKDTree(EMPTY), bodies)
    return SceneFrame(1, 0.0, received, np.zeros(14), EMPTY, EMPTY, items, world)


class CodeTests(unittest.TestCase):
    def test_what_can_be_written_ahead(self):
        for code in (
            "robot.goto('left', by=[0, 0, 0.1])",
            "robot.grasp(a, 'left', wait=False)\nrobot.grasp(b, 'right', wait=False)\nrobot.wait()",
            "print(robot.state())\nrobot.goto('left', initial=True)",
            "r = robot.goto('left', by=[0, 0, 0.1])\nassert r.reached, '没到'",
            "for arm in ('left', 'right'):\n    robot.goto(arm, initial=True, wait=False)\nrobot.wait()",
            "robot.shake('left', '摇酒', wait=False)\nrobot.wait()\nhome = shaker.first_pickup_center",
        ):
            with self.subTest(code):
                self.assertTrue(foreseeable(code, MOTIONS))

    def test_what_needs_the_result(self):
        for code in (
            "x = 1",
            "robot.wait()",
            "for arm in ('left', 'right'):\n    print(arm)\n    robot.goto(arm, contact=True, wait=False)",
            "if robot.state().left.holding:\n    robot.goto('left', contact=True)\nelse:\n    robot.gripper('left', 1)",
            "try:\n    robot.goto('left', contact=True)\nfinally:\n    robot.wait()",
            "robot.goto('left', by=[0, 0, 0.1], dry_run=True)",
            "robot.pour('left', into=cup)\nrobot.look('head')",
            "robot.look('head')\nrobot.goto('left', initial=True)",
            "robot.goto('left', initial=True)\nprint(robot.state())",
            "print(robot.goto('left', initial=True))",
            "robot.goto('left', initial=True).reached",
            "robot.goto('left', initial=True)\nrobot.state()",
            "robot.goto('left', initial=True)\nprint('已回')",
            "robot.goto('left', initial=True)\nrobot.goto('left', by=[0, 0, 0.1], dry_run=True)",
            "for arm in arms:\n    robot.goto(arm, contact=True)\n    print(arm)",
        ):
            with self.subTest(code):
                self.assertFalse(foreseeable(code, MOTIONS))


class DisturbedTests(unittest.TestCase):
    def test_only_a_seen_and_untouched_object_counts(self):
        before = frame(O1=thing(0.5), O2=thing(0.7))
        for after, touched, expected in (
            (frame(O1=thing(0.5), O2=thing(0.715)), set(), False),
            (frame(O1=thing(0.5), O2=thing(0.725)), set(), True),
            (frame(O1=thing(0.5), O2=thing(0.725)), {"O2"}, False),
            (frame({"left": "O2"}, O1=thing(0.5), O2=thing(0.9, visible=False, attached="left")), set(), False),
            (frame(O1=thing(0.5), O2=thing(0.9, visible=False)), set(), False),
            (frame(O1=thing(0.5)), set(), False),
            (frame(O1=thing(0.5), O2=thing(0.7), O3=thing(0.6)), set(), False),
        ):
            with self.subTest(after=after.items, touched=touched):
                self.assertEqual(disturbed(before, after, touched), expected)

    def test_what_was_held_before_may_have_moved(self):
        held = thing(0.5, visible=False, attached="left")
        self.assertFalse(disturbed(frame({"left": "O1"}, O1=held), frame(O1=thing(0.9)), set()))


class DraftTests(SessionCase):
    CODE = "task.grasp('left', 'O1', wait=False)\ntask.grasp('right', 'O2', wait=False)\ntask.wait()"

    def setUp(self):
        super().setUp()
        self.frame = frame(O1=thing(0.5), O2=thing(0.7), O3=thing(0.9))
        self.setup = self.station

    def station(self, task):
        task.queues.hold.clear()
        head = Frame(np.zeros((48, 64, 3), np.uint8), 0.0)
        self.scene = SimpleNamespace(
            cv=Condition(), frame=self.frame, camera_frames={"head": head}, held={}, preview=None,
            summary=lambda: "[Scene State]", fresh=lambda: self.scene.frame, close=lambda: None,
        )
        task.robot.live_scene = self.scene
        self.device.cameras.after_motion = 1.0  # every picture in this test is from before the motion

    def ahead(self, *answers, meanwhile=lambda: None):
        """Let the arms move until the second request is there."""
        model = Model(self.CODE, *answers)
        model.lookahead = True
        result = self.start(model, 2)
        until(lambda: len(model.requests) == 2)
        self.assertEqual(self.task.queues.done, [])  # asked while the arms still move
        meanwhile()
        self.task.queues.hold.set()
        return result(), model

    def test_the_usual_shape_is_written_ahead_and_used(self):
        def grasped():
            self.scene.held = {"left": ("O1", np.eye(4), (0.07, 0.07, 0.1))}
            self.scene.frame = frame(
                {"left": "O1"}, O1=thing(0.6, visible=False, attached="left"), O2=thing(0.8), O3=thing(0.9)
            )

        _, model = self.ahead("task.grasp('left', 'O1')\nprint('第二段')", meanwhile=grasped)
        self.assertEqual(len(model.requests), 2)
        self.assertEqual(self.record(2)["source"], "round_001/lookahead")
        self.assertIn("第二段", self.record(2)["output"])
        self.assertEqual([a["name"] for a in self.record(2)["actions"]], ["task.grasp"])
        self.assertIn("[In flight] T1.S", model.requests[1])
        self.assertIn("运动中]", model.requests[1])

    def discarded(self, meanwhile, **options):
        _, model = self.ahead("print('旧')", "print('新')", meanwhile=meanwhile, **options)
        self.assertEqual(len(model.requests), 3)
        self.assertEqual(self.record(2)["output"].strip(), "新")
        self.assertEqual(len(self.events("lookahead_discarded")), 1)
        return model.requests[2]

    def test_another_object_that_moved_makes_it_useless(self):
        def pushed():
            self.scene.frame = frame(O1=thing(0.5), O2=thing(0.7), O3=thing(0.93))

        self.discarded(pushed)

    def test_an_interruption_makes_it_useless(self):
        self.assertIn("没夹牢", self.discarded(lambda: self.task.queues.on_slip("left 没夹牢")))

    def test_a_remark_between_the_turns_makes_it_useless(self):
        def later():
            self.task.between = [lambda: self.inbox.send("换一个")]

        self.assertIn("换一个", self.discarded(later))

    def test_discarded_batch_cannot_activate_skills(self):
        from tests.test_session_flow import READ, batch
        from x1_rua.conversation import Conversation

        def later():
            self.task.between = [lambda: self.inbox.send("换一个")]

        _, model = self.ahead(batch(READ, ("skill", {"names": ["pour"]})), "pass", meanwhile=later)
        saved, = Conversation.list_sessions(self.root)
        chat = Conversation(self.root, saved["id"])
        self.addCleanup(chat.close)
        self.assertEqual(chat.next_turn, 3)
        self.assertEqual(chat.skills, ())
        self.assertNotIn("已读 Skill", chat.context())
        self.assertIn("换一个", model.requests[-1])
        self.assertNotIn("source", self.record(2))

    def test_a_failure_makes_it_useless(self):
        def fail():
            self.task.queues.trouble = "撞到东西"

        self.assertIn("撞到东西", self.discarded(fail))

    def test_done_can_be_written_ahead(self):
        result, model = self.ahead(finish(summary="放好了"))
        self.assertEqual((result.stop_reason, result.summary), ("task", "放好了"))
        self.assertEqual(len(model.requests), 2)

    def test_giving_up_is_asked_again_with_the_result(self):
        _, model = self.ahead(finish("stuck", "够不到"), "print('新')")
        self.assertEqual(len(model.requests), 3)

    def test_a_block_that_looks_at_its_result_is_waited_for(self):
        model = Model(self.CODE + "\nprint('看结果')", "pass")
        model.lookahead = True
        result = self.start(model)
        until(self.task.queues.begun.is_set)
        self.assertFalse(Event().wait(0.2))
        self.assertEqual(len(model.requests), 1)
        self.task.queues.hold.set()
        result()
        self.assertFalse(self.events("lookahead_used") or self.events("lookahead_discarded"))

    def test_async_only_turn_goes_directly_to_the_next_decision(self):
        self.CODE = "for arm, key in (('left', 'O1'), ('right', 'O2')):\n    task.grasp(arm, key, wait=False)"
        self.ahead("print('第二段')")
        self.assertNotIn("source", self.record(2))
        self.assertIn("第二段", self.record(2)["output"])

    def test_an_interruption_while_the_draft_is_used(self):
        """The draft becomes the current turn. Stopping it stops the generation and what it moves."""
        def slow(cancel):
            until(cancel.is_set)

        model = Model(self.CODE, slow, "print('新')")
        model.lookahead = True
        result = self.start(model, 3)
        until(lambda: len(model.requests) == 2)
        self.task.queues.hold.set()
        until(lambda: list(self.root.glob("*/round_001/execution.json")))
        self.task.queues.on_slip("left 没夹牢")
        result()
        self.assertIn("left 没夹牢", model.requests[2])
        self.assertIn("task.grasp('left', 'O1', wait=False)", model.requests[2])  # the last observation stands
