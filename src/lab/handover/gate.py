"""The gate: Go or No-Go per workflow, from a test that stops as soon as the answer is known.

The plan is fixed before the first run, so that the decision cannot be fitted to the data:

* fresh tasks of one workflow, one ticket each, drawn from the customer's mix, each run once
  (k = 1: for a bound on pass^1, distinct tasks are worth more than repeated trials);
* batches of ``BATCH`` runs; after every batch the gate looks at the failures so far;
* **Go** after ``runs_needed()`` runs (2,995 for 99.9 percent) without a single failure;
* **No-Go** after the first batch that contains a failure: the zero-failure plan cannot be met
  any more, and the next attempt needs a changed system and fresh tasks.

Looking after every batch does not inflate the chance of a wrong Go, because the gate stops early
only to say No-Go. It makes a No-Go cheap (an agent that fails one ticket in a hundred is stopped
after the first batch) and a Go exactly as expensive as the plan.

A workflow with a Go writes alone. A workflow with a No-Go goes to a person, who sees the agent's
proposal and approves or corrects it (decision D4); ``assist_value`` says how often that proposal
is right. Requests with several tickets are split into tickets, and a workflow the agent does not
know goes to a person directly (``route``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lab.core.stats import wilson
from lab.handover.requirement import CONFIDENCE, TARGET, runs_needed, upper_bound

BATCH = 250
MODES = (
    "live",
    "assist",
    "person",
)  # who writes: the agent alone, a person after the agent, a person


@dataclass(frozen=True)
class Plan:
    target: float = TARGET
    confidence: float = CONFIDENCE
    batch: int = BATCH

    @property
    def runs(self) -> int:
        """Runs without a failure needed for a Go, rounded up to whole batches."""
        n = runs_needed(self.target, 0, self.confidence)
        return -(-n // self.batch) * self.batch

    def batches(self) -> int:
        return self.runs // self.batch


@dataclass(frozen=True)
class GateResult:
    workflow: str
    provider: str
    runs: int
    failures: int
    decision: str  # "go" | "no-go" | "open"
    first_failure: int | None  # index of the first failed run
    cost_usd: float
    failed: tuple[str, ...]  # task ids of the failed runs

    @property
    def bound(self) -> float:
        """Upper bound of the failure rate after these runs."""
        return upper_bound(self.failures, self.runs)

    @property
    def failure_interval(self) -> tuple[float, float]:
        return wilson(self.failures, self.runs)

    @property
    def cost_per_run(self) -> float:
        return self.cost_usd / self.runs if self.runs else 0.0


def decide(rows: Sequence[dict[str, Any]], plan: Plan | None = None) -> tuple[str, int]:
    """The decision after the rows seen so far, and how many rows the plan has used."""
    plan = plan or Plan()
    for b in range(plan.batches()):
        seen = rows[: (b + 1) * plan.batch]
        if len(seen) < (b + 1) * plan.batch:
            return "open", len(seen)
        if any(not r["passed"] for r in seen):
            return "no-go", len(seen)
    return "go", plan.runs


def gate_result(
    rows: Sequence[dict[str, Any]], workflow: str, provider: str, plan: Plan | None = None
) -> GateResult:
    decision, used = decide(rows, plan)
    rows = rows[:used]
    failed = [i for i, r in enumerate(rows) if not r["passed"]]
    return GateResult(
        workflow,
        provider,
        len(rows),
        len(failed),
        decision,
        failed[0] if failed else None,
        sum(r["cost_usd"] for r in rows),
        tuple(rows[i]["task"] for i in failed),
    )


def modes(results: Sequence[GateResult], provider: str) -> dict[str, str]:
    """Who writes in each workflow, for one model: ``live`` after a Go, ``assist`` otherwise."""
    return {
        r.workflow: "live" if r.decision == "go" else "assist"
        for r in results
        if r.provider == provider
    }


def route(workflows: Sequence[str], modes_: dict[str, str]) -> list[tuple[str, str]]:
    """Split a request into its tickets and send each to the mode of its workflow; a workflow
    without a decision goes to a person."""
    return [(w, modes_.get(w, "person")) for w in workflows]


def assist_value(rows: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """(proposals a person can approve unchanged, proposals): how much of the work the agent
    still does in a workflow with a No-Go."""
    return sum(r["passed"] for r in rows), len(rows)


def automated_share(modes_: dict[str, str], share: dict[str, float]) -> float:
    """The share of the customer's tickets that the agent handles alone."""
    return sum(s for w, s in share.items() if modes_.get(w) == "live")
