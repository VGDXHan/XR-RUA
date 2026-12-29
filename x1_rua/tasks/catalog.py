"""Only the station contract is exposed to agent sessions."""
from dataclasses import dataclass

from ..config import DEFAULT_INSTRUCTION


@dataclass(frozen=True)
class TaskSpec:
    name: str = "cocktail"
    title: str = "机器人工位"
    instruction: str = DEFAULT_INSTRUCTION
    control: bool = True

    @staticmethod
    def factory(instruction, robot):
        from ..station.task import StationTask
        return StationTask(instruction, robot)


COCKTAIL = TaskSpec()
TASKS = {COCKTAIL.name: COCKTAIL}
