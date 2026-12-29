"""Run one owner at a time, whether the owner supplies frames or complete transactions."""

from enum import Enum, auto
from itertools import count
from dataclasses import dataclass


class TargetChanged(RuntimeError):
    """A re-read withdrew a secondary target before posting any Maa job."""


class Effect(Enum):
    WAIT = auto()
    APPLIED = auto()
    MISSED = auto()
    REREAD = auto()


class ExamOutcome(Enum):
    PROGRESS = auto()
    REOBSERVE = auto()
    RESULT = auto()


@dataclass(frozen=True, slots=True)
class ExamCycle:
    outcome: ExamOutcome
    evidence: object


def advance(cycle, *, commit, recover):
    """A recovered observation never also commits. Zero is a valid result."""
    if cycle.outcome is ExamOutcome.REOBSERVE:
        return not recover(cycle.evidence), None
    if cycle.outcome is ExamOutcome.RESULT:
        return True, commit(cycle.evidence)
    if cycle.outcome is not ExamOutcome.PROGRESS:
        raise ValueError('unrecognized exam cycle')
    commit(cycle.evidence)
    return False, None


def run_exam_session(*, execute, observe, commit, recover, limit=None, expired=None, on_limit=None):
    """One loop for frame observations and pre-existing, receipt-bound HIF transactions.

    Only a caller with an explicit finite diagnostic budget supplies a limit.
    Never start a second executor to recover a partially committed action.
    """
    for index in count(1) if limit is None else range(1, limit + 1):
        try:
            cycle = observe(execute(index))
            done, result = advance(cycle, commit=commit, recover=recover)
        except TargetChanged:
            # Only an explicitly withdrawn pre-dispatch intent is eligible.
            # A lost/failed job or a controller error must travel to the owner.
            continue
        if done:
            return result
        if cycle.outcome is ExamOutcome.PROGRESS and expired is not None and expired():
            return None
    if on_limit is not None:
        on_limit()
    return None
