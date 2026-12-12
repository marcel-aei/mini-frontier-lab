"""The shadow pilot: the agent works the customer's real tickets beside the support team.

For a week every ticket of the three workflows goes to the support team as before, and a copy goes
to the agent. The agent works in shadow mode: its tools run against a copy of the systems, so its
writes are proposals that nobody executes (decision D4). At the end of each day the agent's
proposals are compared with what the team did:

* **agree**: the same writes, and the same email after an RMA.
* **disagree**: a reviewer decides who was right, with the signed workflows in hand. The verifier
  of chapter 05 plays the reviewer: it knows what the signed rules demand.
* **not covered**: the reviewer cannot decide, because the signed rules say nothing about the
  case. That goes to the customer, who decides, and the decision becomes a rule (``D5``).

The team is not a ground truth either. Its decisions are simulated from the workflows with an
assumed error rate (``TEAM_ERROR``, an assumption, standing in for the customer's quality audit),
and on the case the rules do not cover it does what it has always done. A pilot therefore also
measures the baseline the agent replaces, and a disagreement is as likely to be a mistake of the
team as of the agent.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from lab.evals.env import EnvTask
from lab.handover.traffic import UNDECIDED

TEAM_ERROR = 0.01  # assumed share of tickets the support team handles wrong
TEAM_SLIPS = ("no action", "wrong decision")  # how a person goes wrong, by assumption


def team_writes(task: EnvTask) -> list[list[str]]:
    """What the support team wrote for the ticket of ``task`` (simulated, see the docstring)."""
    t = task.tickets[0]
    right = [list(w) for w in t.expected]
    rng = random.Random(f"team:{task.id}")
    if rng.random() >= TEAM_ERROR:
        return right
    if right:  # forgot the write
        return []
    if t.kind == "visit":
        return right
    return [["escalation" if t.kind == "escalation" else "rma", t.ticket, ""]]


@dataclass(frozen=True)
class Comparison:
    task: str
    workflow: str
    case: str
    verdict: str  # agree | agent wrong | team wrong | both wrong | not covered
    agent: tuple[tuple[str, ...], ...]
    team: tuple[tuple[str, ...], ...]


def compare(task: EnvTask, outcome: dict[str, Any]) -> Comparison:
    t = task.tickets[0]
    agent = tuple(sorted(tuple(w) for w in outcome["writes"]))
    team = tuple(sorted(tuple(w) for w in team_writes(task)))
    agent_ok = outcome["passed"]
    team_ok = team == tuple(sorted(tuple(w) for w in t.expected))
    if agent == team and agent_ok == team_ok:
        verdict = "agree"
    elif t.case in UNDECIDED:
        verdict = "not covered"
    elif agent_ok and not team_ok:
        verdict = "team wrong"
    elif team_ok and not agent_ok:
        verdict = "agent wrong"
    elif agent_ok and team_ok:
        verdict = "agree"  # the same writes, the agent's email differs: still right
    else:
        verdict = "both wrong"
    return Comparison(task.id, t.kind, t.case, verdict, agent, team)


def compare_all(tasks: Sequence[EnvTask], outcomes: Sequence[dict[str, Any]]) -> list[Comparison]:
    by_id = {t.id: t for t in tasks}
    return [compare(by_id[o["task"]], o) for o in outcomes]


def needs_review(c: Comparison) -> bool:
    return c.verdict != "agree"


def tally(comparisons: Sequence[Comparison]) -> dict[str, int]:
    order = ("agree", "agent wrong", "team wrong", "both wrong", "not covered")
    counts = Counter(c.verdict for c in comparisons)
    return {v: counts[v] for v in order}


def agent_errors(comparisons: Sequence[Comparison]) -> list[Comparison]:
    return [c for c in comparisons if c.verdict in ("agent wrong", "both wrong")]
