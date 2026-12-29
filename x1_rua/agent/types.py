"""Results distinguish the reason for stopping from evidence of task success."""

from dataclasses import dataclass, field
from enum import StrEnum


class Verdict(StrEnum):
    PASS = "passed"
    FAIL = "failed"
    UNKNOWN = "unconfirmed"


@dataclass(frozen=True)
class RunResult:
    stop_reason: str
    summary: str
    verdict: Verdict = Verdict.UNKNOWN
    evidence: dict = field(default_factory=dict)
    turns: int = 0
