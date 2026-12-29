"""Task execution and handoff."""

from ..agent.types import RunResult, Verdict
from ..constraints.manager import ConstraintManager
from ..l0.device import checkpoint
from ..prompts import Prompts


class Task:
    proxy = ""
    targets = ()
    skilled = False  # the policy can read station skills on demand

    def __init__(self, instruction, robot, constraints=()):
        self.instruction = instruction
        self.robot = robot
        self.prompts = Prompts(robot.device.live)
        self.constraints = ConstraintManager(constraints)
        robot.task_name = self.spec.name

    def context(self, robot):
        return self.prompts.system, self.instruction

    def setup(self, kernel, robot):
        init = kernel.run(
            "class Task:\n    pass\n"
            + self.proxy
            + "\ntask = Task()"
        )
        checkpoint(robot.cancel)
        if init.error or init.stopped or init.restarted:
            raise RuntimeError(init.error or "任务工具初始化失败")

    def evaluate(self):
        return Verdict.UNKNOWN, {}

    def close(self, summary):
        """Asked when the model says it is done. Empty when the task may end, else what is still open."""
        return ""

    def handoff(self, output, robot):
        """A task that knows its own end returns the summary and True."""
        return "", False

    def assess(self, output, robot, turn):
        feedback, done = self.handoff(output, robot)
        if not done:
            return feedback, None
        verdict, evidence = self.evaluate()
        return "", RunResult("task", feedback, verdict, evidence, turn)
