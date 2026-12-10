"""The data flywheel: every failure the pilot finds becomes tasks of the suite.

A failure in the pilot is worth more than a failure in the suite, because it is drawn from the
customer's real tickets. The flywheel turns each one into work for the lab:

1. Group the pilot's agent errors and uncovered cases by workflow and case.
2. A case the suite already holds gets more weight in the next test. A case the suite does not
   hold becomes a new case of the generator (``lab.handover.traffic.make_case``), with tasks of
   its own. A case the rules do not cover goes to the customer first; the decision becomes a rule
   and the case a task with the decided answer.
3. Measure the new tasks before and after the change of the rules, on the same tasks: a paired
   comparison (lesson 05.1). Only then do they join the suite of the next handover test.

The same rows are the material of chapter 10: every task with a verifier is an environment task,
and every recorded failure is a trace that a trained model must not repeat.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from lab.evals.env import CASES
from lab.handover.pilot import Comparison
from lab.handover.traffic import NEW_CASES, UNDECIDED

TASKS_PER_CASE = 24


@dataclass(frozen=True)
class Item:
    workflow: str
    case: str
    errors: int  # agent errors in the pilot
    uncovered: int  # disagreements the rules could not settle
    in_suite: bool

    @property
    def action(self) -> str:
        if self.case in UNDECIDED:
            return "customer decides, then new case"
        return "more weight in the suite" if self.in_suite else "new case in the suite"


def items(comparisons: Sequence[Comparison]) -> list[Item]:
    """The flywheel's work list from the pilot's comparisons, most frequent first."""
    errors = Counter(
        (c.workflow, c.case) for c in comparisons if c.verdict in ("agent wrong", "both wrong")
    )
    uncovered = Counter((c.workflow, c.case) for c in comparisons if c.verdict == "not covered")
    keys = sorted(set(errors) | set(uncovered), key=lambda k: (-(errors[k] + uncovered[k]), k))
    return [Item(w, c, errors[(w, c)], uncovered[(w, c)], c in CASES.get(w, ())) for w, c in keys]


def new_cases(work: Sequence[Item]) -> list[str]:
    """The cases that become new tasks: those the suite does not hold yet."""
    return [i.case for i in work if not i.in_suite and i.case in NEW_CASES]
