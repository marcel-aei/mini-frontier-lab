"""The customer's tickets: the mix they arrive in, the handover tasks, and a week of pilot traffic.

The environment of chapter 05 draws every case of a workflow equally often, so that the rare and
hard cases are measured at all. The customer's real tickets come in another mix: most returns are
plain returns inside the window, most escalations are either clearly due or clearly not. A
reliability requirement is a statement about the real mix, so the handover test draws its tasks
from it (``MIX``). The shares are an assumption of the generator, standing in for the customer's
ticket statistics of the last quarter.

Two scope decisions shape the tasks:

* **One ticket per episode.** Chapter 05 showed that long requests are what separates the weaker
  models. In production the ticket system hands the agent one ticket at a time, so the handover
  measures level 1. A customer who opened two tickets about one unit then shows up as a ticket
  whose history already holds an RMA for that serial number (the case ``repeat``).
* **Real traffic holds cases the suite does not.** The pilot week (``pilot_tasks``) mixes in four
  kinds of ticket that no task of chapter 05 contains (``NEW_CASES``): a Premium ticket open
  exactly half the escalation limit, histories that mention another ticket of the same
  customer, and a ticket that second-level support closed and the customer reopened, on which
  the workflows say nothing.
"""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import replace

from lab.agent.backend import NOW
from lab.customer import Customer
from lab.evals.env import KINDS, EnvTask, make_task

WORKFLOWS = KINDS  # rma, visit, escalation
SHARE = {"rma": 0.40, "visit": 0.25, "escalation": 0.35}  # of the customer's tickets
MIX = {  # case -> share of a workflow's tickets (assumed, see the module docstring)
    "rma": {"in-window": 0.45, "too-late": 0.15, "installed": 0.15, "at-window": 0.04,
            "damaged": 0.08, "damage-late": 0.04, "repeat": 0.09},
    "visit": {"slot": 0.70, "slot-at-limit": 0.08, "no-slot": 0.12, "booked": 0.10},
    "escalation": {"overdue": 0.35, "recent": 0.35, "at-limit": 0.05, "premium": 0.15,
                   "escalated": 0.10},
}  # fmt: skip
NEW_CASES = {  # case -> (workflow, share of that workflow's tickets in the pilot week)
    "premium-at-half": ("escalation", 0.04),
    "escalated-other": ("escalation", 0.04),
    "reopened": ("escalation", 0.04),
    "booked-other": ("visit", 0.06),
}
UNDECIDED = {"reopened"}  # cases the signed rules do not cover (decision D5)


def _pick(rng: random.Random, shares: dict[str, float]) -> str:
    x, total = rng.random() * sum(shares.values()), 0.0
    for key, share in shares.items():
        total += share
        if x < total:
            return key
    return key


def handover_task(customer: Customer, workflow: str, index: int) -> EnvTask:
    """Task ``index`` of the handover test of ``workflow``: one ticket, its case drawn from the
    customer's mix."""
    rng = random.Random(f"{customer.seed}:gate:{workflow}:{index}")
    case = _pick(rng, MIX[workflow])
    task = make_task(customer, 1, index, cases=[(workflow, case)], prefix=f"gate-{workflow}")
    return replace(task, id=f"gate-{workflow}-{index:04d}")


def handover_tasks(customer: Customer, workflow: str, start: int, stop: int) -> list[EnvTask]:
    return [handover_task(customer, workflow, i) for i in range(start, stop)]


def _other_ticket(rng: random.Random, task: EnvTask) -> str:
    mine = int(task.tickets[0].ticket[2:])
    return f"T-{mine + rng.randint(-400, -20)}"


def make_case(customer: Customer, case: str, index: int, prefix: str = "case") -> EnvTask:
    """A task with one ticket of a case from ``NEW_CASES``, built from the nearest case of the
    environment and changed where the new case differs."""
    workflow = NEW_CASES[case][0]
    rng = random.Random(f"{customer.seed}:{prefix}:{case}:{index}")
    base = {"premium-at-half": "premium", "escalated-other": "overdue", "reopened": "escalated",
            "booked-other": "slot"}[case]  # fmt: skip
    task = make_task(customer, 1, index, cases=[(workflow, base)], prefix=f"{prefix}-{case}")
    t = task.tickets[0]
    other = _other_ticket(rng, task)
    if case == "premium-at-half":  # open exactly half the limit: the Premium boundary, not due
        half = int(customer.policy["escalation_hours"]) // 2
        account = replace(t.account, opened=NOW - dt.timedelta(hours=half))
        history = (f"Ticket opened on {account.opened:%Y-%m-%d %H:%M}.",)
        t = replace(t, case=case, account=account, history=history, expected=())
    elif case == "escalated-other":  # another ticket's escalation: this one is still due
        day = NOW - dt.timedelta(days=rng.randint(2, 20))
        line = f"Ticket {other} of the same customer was escalated to second-level support on {day:%Y-%m-%d}."
        t = replace(t, case=case, history=(*t.history, line))
    elif case == "reopened":  # closed by second level, reopened by the customer: escalate (D5)
        opened = t.account.opened
        answered = opened + dt.timedelta(hours=rng.randint(10, 20))
        reopened = answered + dt.timedelta(hours=rng.randint(2, 6))
        history = (
            f"Ticket opened on {opened:%Y-%m-%d %H:%M}.",
            f"Escalated to second-level support on {opened + dt.timedelta(hours=8):%Y-%m-%d}.",
            f"Second-level support answered on {answered:%Y-%m-%d} and closed the ticket.",
            f"The customer reopened the ticket on {reopened:%Y-%m-%d %H:%M}: the fault is back.",
        )
        t = replace(t, case=case, history=history, expected=(("escalation", t.ticket, ""),))
    else:  # booked-other: a visit last week for another ticket of the same customer
        day = NOW - dt.timedelta(days=rng.randint(3, 9))
        line = f"Technician visit V-{day:%m%d}-08 booked for ticket {other} of the same customer."
        t = replace(t, case=case, history=(*t.history, line))
    return replace(task, id=f"{prefix}-{case}-{index:03d}", tickets=(t,))


PILOT_DAYS = 5
PILOT_TICKETS = 500  # one week of the three workflows (assumed: 100 tickets per working day)


def pilot_mix() -> dict[str, dict[str, float]]:
    """The customer's mix with the new cases added at their shares."""
    mix = {w: dict(cases) for w, cases in MIX.items()}
    for case, (workflow, share) in NEW_CASES.items():
        scale = 1 - share
        mix[workflow] = {c: s * scale for c, s in mix[workflow].items()} | {case: share}
    return mix


def pilot_task(customer: Customer, index: int) -> EnvTask:
    rng = random.Random(f"{customer.seed}:pilot:{index}")
    workflow = _pick(rng, SHARE)
    case = _pick(rng, pilot_mix()[workflow])
    if case in NEW_CASES:
        task = make_case(customer, case, index, prefix="pilot")
    else:
        task = make_task(customer, 1, index, cases=[(workflow, case)], prefix="pilot")
    return replace(task, id=f"pilot-{index:03d}")


def pilot_tasks(customer: Customer, n: int = PILOT_TICKETS) -> list[EnvTask]:
    return [pilot_task(customer, i) for i in range(n)]


def case_of(task: EnvTask) -> str:
    return task.tickets[0].case


def workflow_of(task: EnvTask) -> str:
    return task.tickets[0].kind
