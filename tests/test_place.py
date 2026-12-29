"""Setting a held body down by the effort of the arm. Recorded efforts, no ROS, devices or simulator."""

import unittest
from pathlib import Path
from threading import Event
from time import sleep
from types import SimpleNamespace

import numpy as np

from x1_rua.station.place import Contact, Descent

RECORDED = np.loadtxt(Path(__file__).parent / "data/place_effort.csv", delimiter=",")


class ContactTests(unittest.TestCase):
    def felt(self, turn):
        contact = Contact()
        part = RECORDED[RECORDED[:, 0] == turn]
        return next((at for _, at, effort, command, hand in part if contact(at, effort, command / 1000, hand / 1000)), None), contact

    def test_a_shaker_is_felt_soon_after_it_touches_and_not_before(self):
        for turn in range(3):
            with self.subTest(turn):
                self.assertGreater(self.felt(turn)[0], 0.65)  # it touched at 0.63 s
                self.assertLess(self.felt(turn)[0], 1.8)

    def test_load_drop_alone_stops_even_in_air(self):
        at, contact = self.felt(3)
        self.assertIsNotNone(at)
        self.assertEqual(contact.stop_reason, "J2 负载减轻")
        self.assertGreater(contact.unloaded, 3)
        self.assertGreater(contact.followed, 0.003)

    def test_lag_alone_stops_after_the_hand_has_started(self):
        contact = Contact()
        self.assertFalse(contact(0, -10, 0, 0))
        self.assertFalse(contact(0.5, -10, 0.010, 0.003))
        self.assertTrue(contact(1.0, -10, 0.020, 0.004))
        self.assertEqual(contact.stop_reason, "下降受阻")
        self.assertEqual(contact.followed_mm, 1)

    def test_initial_delay_does_not_trigger_lag(self):
        contact = Contact()
        at = np.arange(0, 1, 0.01)
        self.assertFalse(any(contact(t, -12, 0.02 * t, 0.0) for t in at))
        self.assertIsNone(contact.followed_mm)


class DescentTests(unittest.TestCase):
    def descent(self, effort, stop=500):
        """A hand that follows the command 5 ticks late until it is held up at tick `stop`."""
        clock = iter(range(1, 10**6))
        rows = np.linspace(0, 0.2, 500)

        def feedback(arm):
            joints = np.full(6, rows[min(max(path.sent - 5, 0), stop)])
            return SimpleNamespace(source_timestamp_ns=next(clock), effort=effort(), joints=joints)

        def fk(arm, q):
            pose = np.eye(4)
            pose[2, 3] = -q[0]
            return pose

        robot = SimpleNamespace(device=SimpleNamespace(joint_feedback=feedback), cancel=Event(), plan=SimpleNamespace(fk=fk))
        path = Descent(robot, "left", rows[:, None].repeat(6, 1), rows)
        return path

    def run_ticks(self, path, ticks):
        with path:
            for tick in range(ticks):
                if tick >= len(path):
                    break
                path.mark_sent(tick)
                sleep(0.005)
        return path

    def test_the_path_ends_at_the_tick_that_was_sent_last(self):
        load = [10.7]
        path = self.descent(lambda: np.array([0, -load[0], 0, 0, 0, 0]), stop=90)
        with path:
            for tick in range(200):
                if tick >= len(path):
                    break
                path.mark_sent(tick)
                load[0] = 10.7 if tick < 90 else 5.0
                sleep(0.005)
        self.assertNotEqual(path.contact.stop_reason, "行程结束")
        self.assertLess(len(path), 200)
        self.assertGreater(len(path), 90)
        self.assertEqual(len(path), path.sent + 1)

    def test_without_contact_the_path_stays_whole(self):
        path = self.run_ticks(self.descent(lambda: np.array([0, -10.7, 0, 0, 0, 0])), 120)
        self.assertEqual(path.contact.stop_reason, "行程结束")
        self.assertEqual(len(path), 500)


if __name__ == "__main__":
    unittest.main()
