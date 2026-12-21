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
    raise NotImplementedError


def handover_task(customer: Customer, workflow: str, index: int) -> EnvTask:
    """Task ``index`` of the handover test of ``workflow``: one ticket, its case drawn from the
    customer's mix."""
    raise NotImplementedError


def handover_tasks(customer: Customer, workflow: str, start: int, stop: int) -> list[EnvTask]:
    raise NotImplementedError


def _other_ticket(rng: random.Random, task: EnvTask) -> str:
    raise NotImplementedError


def make_case(customer: Customer, case: str, index: int, prefix: str = "case") -> EnvTask:
    """A task with one ticket of a case from ``NEW_CASES``, built from the nearest case of the
    environment and changed where the new case differs."""
    raise NotImplementedError


PILOT_DAYS = 5
PILOT_TICKETS = 500  # one week of the three workflows (assumed: 100 tickets per working day)


def pilot_mix() -> dict[str, dict[str, float]]:
    """The customer's mix with the new cases added at their shares."""
    raise NotImplementedError


def pilot_task(customer: Customer, index: int) -> EnvTask:
    raise NotImplementedError


def pilot_tasks(customer: Customer, n: int = PILOT_TICKETS) -> list[EnvTask]:
    raise NotImplementedError


def case_of(task: EnvTask) -> str:
    raise NotImplementedError


def workflow_of(task: EnvTask) -> str:
    raise NotImplementedError
