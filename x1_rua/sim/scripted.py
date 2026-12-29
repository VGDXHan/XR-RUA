"""Deterministic native replies for regression through the real agent and kernel."""

import json

from ..model import wire_messages
from ..trace import current, readable

# Fixed answers for regression without a model. None of this is shown to the model.
STATION_CELLS = [
    ("skill", {"names": ["shake", "pour"]}),
    """shaker = robot.find("雪克壶", prompt="metal cylinder")
assert shaker.found, "未找到雪克壶"
cup = robot.find("透明塑料杯", prompt="transparent plastic cup")
assert cup.found, "未找到透明塑料杯"
print(shaker, cup)""",
    """a = robot.grasp(shaker, "left", wait=False)
b = robot.grasp(cup, "right", wait=False)
robot.goto("left", by=[0, 0, 0.10])
robot.goto("right", by=[0, 0, 0.10])""",
    'print(robot.shake("left", "摇酒"))',
    """print(robot.pour("left", into=cup, seconds=3))""",
    """above = {}
for arm, item in (("left", shaker), ("right", cup)):
    above[arm] = robot.goto(arm, item.last_pickup_center + [0, 0, .05], point="center", wait=False)
for arm in ("left", "right"):
    robot.goto(arm, contact=True)""",
    """released = {}
for arm in ("left", "right"):
    released[arm] = robot.gripper(arm, "open", wait=False)
for arm in ("left", "right"):
    pitch, yaw = np.radians(above[arm].actual_pose[3:5])
    back = -0.12 * np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), -np.sin(pitch)])
    robot.goto(arm, by=back.tolist(), wait=False)
robot.goto("left", initial=True)
robot.goto("right", initial=True)""",
]


class ScriptedPolicy:
    def __init__(self, profile="station", *, delay_ms=0):
        self.index = 0
        self.delay = delay_ms / 1000
        self.cells, self.poured = STATION_CELLS.copy(), 5
        self.end = {"status": "done", "summary": "脚本已做完"}

    def generate(self, request, cancel, *, tools, on_prefix=None):
        trace = current.get()
        if trace:
            payload = {
                "model": "scripted",
                "messages": wire_messages(request),
                "tools": tools,
            }
            trace.save(trace.request, payload, "")
        # Simulate inference after the tilt cell while physics keeps running.
        if self.index == self.poured and self.delay and cancel.wait(self.delay):
            return None
        self.index += 1
        if self.index <= len(self.cells):
            cell = self.cells[self.index - 1]
            name, args = ("python", {"code": cell}) if isinstance(cell, str) else cell
        else:
            name, args = "finish", self.end
        reply = {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "id": f"script-{self.index}",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            ],
        }
        if trace:
            response = {"choices": [{"message": reply}]}
            trace.save(trace.write, "response.json", json.dumps(response))
            trace.save(trace.write, "output.txt", readable(response))
        return reply
