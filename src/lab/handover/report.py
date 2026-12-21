"""The go/no-go report the customer signs, and the deployment settings that follow from it.

The report is generated from the measurements, never written by hand: if a number changes, the
report changes with it, and the checkpoint fails until the committed copy is regenerated. It
states per workflow what was tested, what was found and who writes from now on, lists the
decisions the customer took, and names the conditions under which the decision is reversed.

``agent_env`` turns the same decisions into the settings of the Kubernetes deployment
(``deploy/`` in the chapter): the agent runs ``live`` only in workflows with a Go, ``assist``
otherwise, and ``shadow`` everywhere until the report is signed.

The money figures are calculations from assumptions (``TICKETS_PER_MONTH``, the minutes a person
spends, the cost of an hour), not measurements; the report says so.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from lab.core.stats import share
from lab.handover.gate import GateResult, Plan, modes
from lab.handover.rules import Decision
from lab.handover.traffic import SHARE, WORKFLOWS

TICKETS_PER_MONTH = 2_200  # assumed: 100 tickets per working day in the three workflows
MINUTES_PERSON = 6.0  # assumed: a person handles a ticket alone
MINUTES_ASSIST = 1.5  # assumed: a person checks and approves the agent's proposal
HOURLY_USD = 45.0  # assumed: cost of an hour of the support team
MONITOR_PER_WEEK = 50  # live tickets per workflow that a person re-checks every week


def monthly(results: Sequence[GateResult], provider: str) -> dict[str, float]:
    """Cost per month in USD by mode, a calculation from the measured cost per run."""
    raise NotImplementedError


def _gate_line(r: GateResult) -> str:
    raise NotImplementedError


def report(
    provider: str,
    model: str,
    results: Sequence[GateResult],
    decisions: Sequence[Decision],
    suite_line: str,
    plan: Plan | None = None,
) -> str:
    """The go/no-go report for ``model`` as Markdown."""
    raise NotImplementedError


def agent_env(results: Sequence[GateResult], provider: str, model: str, signed: bool) -> str:
    """The agent's settings in the deployment, one ``NAME=value`` per line as Kustomize reads
    them into a ConfigMap: shadow until the report is signed."""
    raise NotImplementedError


def read_env(text: str) -> dict[str, str]:
    """The settings of an ``agent.env`` by name, as the agent finds them in its environment."""
    raise NotImplementedError
