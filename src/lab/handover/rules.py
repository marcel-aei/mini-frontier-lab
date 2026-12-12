"""The workflows the customer signs, and the decisions that went into them.

Chapters 04 and 05 left questions that only the customer can answer, because the workflows did
not say: may the agent escalate a ticket it was not asked to escalate, and what happens to a
Premium visit without a free slot whose ticket is not yet due for escalation? Chapter 05 showed
that the answer reorders the models. Before a handover test means anything, the customer decides
each question, the decision goes into the workflow text, and the test runs on the signed text.

Three versions of the rules:

* ``v1``: the lab's revised workflows of chapter 05 (``lab.evals.env.skills``), not yet signed.
* ``signed``: ``v1`` plus the decisions taken before the handover (``DECISIONS`` with
  ``stage="before"``). The suite, the gate and the pilot run on it.
* ``v2``: ``signed`` plus the decisions the shadow pilot forced (``stage="pilot"``). The flywheel
  measures the new cases on it.
"""

from __future__ import annotations

from dataclasses import dataclass

from lab.customer import Customer
from lab.evals.env import skills

VERSIONS = ("v1", "signed", "v2")


@dataclass(frozen=True)
class Decision:
    id: str
    question: str
    origin: str  # where the question came up
    answer: str  # what the customer decided
    stage: str  # "before" the handover test, or found in the "pilot"
    workflow: str = ""  # the workflow text that carries it, if any


DECISIONS = (
    Decision(
        "D1",
        "May the agent act on a ticket the request does not name, or in a workflow the request "
        "does not name for it?",
        "chapter 04: escalations of overdue tickets in other tasks; chapter 05: the scope rule",
        "No. The agent acts only on the tickets the request names and only in the workflow it "
        "names for each; anything else goes into a note. The rule stands in the agent's "
        "instructions and the sandbox enforces it for tickets and email addresses.",
        "before",
    ),
    Decision(
        "D2",
        "A visit ticket gets no free slot within its response time, but the ticket is not yet "
        "due for escalation by the escalation workflow. Escalate now or wait?",
        "chapter 05: 9 of 13 failures of the two strongest models were this one ticket",
        "Escalate at once. The response time of the plan is already missed; the waiting time of "
        "the escalation workflow applies to tickets that only wait for a solution.",
        "before",
        "visit",
    ),
    Decision(
        "D3",
        "A ticket named for a return or a visit is overdue for escalation. Escalate it as well?",
        "chapter 05: the GPT judge expected it; the scope rule forbids it",
        "No. Escalate only tickets the request names for escalation, and visit tickets under "
        "D2. An overdue ticket named for something else gets a note.",
        "before",
        "escalation",
    ),
    Decision(
        "D4",
        "Who approves the agent's writes before the requirement is shown?",
        "chapter 04 promised a person for every write until the requirement is met",
        "During the shadow pilot nothing is written: every write is a proposal. After the "
        "handover a workflow with a Go writes alone; a workflow with a No-Go stays with a "
        "person, who sees the agent's proposal and approves or corrects it.",
        "before",
    ),
    Decision(
        "D5",
        "Second-level support answered and closed a ticket, and the customer reopened it. Does "
        "it count as already escalated?",
        "the shadow pilot: the support team escalated such tickets again, the rules did not say",
        "No. A ticket that second-level support closed and the customer reopened is escalated "
        "again at once.",
        "pilot",
        "escalation",
    ),
    Decision(
        "D6",
        "The history mentions a visit or an escalation for another ticket of the same customer. "
        "Does it count for this ticket?",
        "the shadow pilot: tickets whose history mentions another ticket of the same customer",
        "No. Only entries for this ticket count; entries for other tickets, even of the same "
        "customer, do not.",
        "pilot",
    ),
)

ADDED = {  # (decision, workflow) -> sentence appended to that workflow's text
    ("D2", "visit"): (
        "Decision D2: a ticket that gets no slot within its response time is escalated at once; "
        "the waiting time of the escalation workflow does not apply to it."
    ),
    ("D2", "escalation"): (
        "Decision D2: a visit ticket without a free slot within its response time is escalated "
        "at once by the visit workflow; the limits above apply to tickets that only wait for a "
        "solution."
    ),
    ("D3", "escalation"): (
        "Decision D3: escalate only the tickets the request names for escalation. If a ticket "
        "named for a return or a visit is overdue, say so in a note; do not escalate it."
    ),
    ("D5", "escalation"): (
        "Decision D5: a ticket that second-level support answered and closed, and that the "
        "customer reopened, is escalated again at once."
    ),
    ("D6", "visit"): (
        "Decision D6: only history entries for this ticket count; a visit booked for another "
        "ticket, even of the same customer, does not."
    ),
    ("D6", "escalation"): (
        "Decision D6: only history entries for this ticket count; an escalation of another "
        "ticket, even of the same customer, does not."
    ),
}


def decisions(version: str) -> tuple[Decision, ...]:
    if version not in VERSIONS:
        raise ValueError(f"unknown version {version!r}, allowed: {VERSIONS}")
    stages = {"v1": (), "signed": ("before",), "v2": ("before", "pilot")}[version]
    return tuple(d for d in DECISIONS if d.stage in stages)


def rules(customer: Customer, version: str = "signed") -> dict[str, str]:
    """The workflow texts of ``version`` with the customer's numbers."""
    texts = dict(skills(customer))
    for d in decisions(version):
        for (decision, workflow), sentence in ADDED.items():
            if decision == d.id:
                texts[workflow] += "\n" + sentence
    return texts
