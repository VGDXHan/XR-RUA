"""Run low-level kernel contracts on local recording doubles without registering a workbench task."""

from x1_rua import runtime
from x1_rua.l0.device import Recording
from x1_rua.tasks.cocktail import Cocktail


class KernelFixture(Cocktail):
    def setup(self, kernel, robot):
        super().setup(kernel, robot)
        self.enabled_tools = frozenset(robot.api)


def run_session(device, *args, **kwargs):
    assert device is None or isinstance(device, Recording)
    return runtime.run_session(device, *args, **kwargs, task_factory=KernelFixture)


def run(*args, **kwargs):
    return run_session(*args, **kwargs).summary
