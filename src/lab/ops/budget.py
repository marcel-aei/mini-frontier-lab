"""An objective as a budget of failures, and the alarms that watch how fast it is spent.

An objective of 99 percent over 28 days allows one request in a hundred to miss it. The *burn rate*
is the share of misses now, divided by the share the objective allows: at 1 the budget lasts
exactly the period, at 14.4 it is gone in two days. An alarm on the burn rate over a long window
says that the loss matters, the same rate over a short window that it is still going on; it
rings when both are above its threshold.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

PERIOD_HOURS = 28 * 24.0


@dataclass(frozen=True)
class Alarm:
    name: str
    long_hours: float
    short_hours: float
    burn: float
    wakes: bool  # somebody at night, or a ticket for the morning


def threshold(share_of_budget: float, long_hours: float, period: float = PERIOD_HOURS) -> float:
    """The burn rate at which ``long_hours`` use up ``share_of_budget`` of the period's budget."""
    return share_of_budget * period / long_hours


ALARMS = (
    Alarm("fast", 1.0, 5 / 60, threshold(0.02, 1.0), True),
    Alarm("medium", 6.0, 0.5, threshold(0.05, 6.0), True),
    Alarm("slow", 72.0, 6.0, threshold(0.10, 72.0), False),
)


def burn(missed: float, total: float, objective: float) -> float:
    """How many times faster than allowed the budget is spent; 0 without requests."""
    return missed / total / (1 - objective) if total else 0.0


def used(missed: Sequence[float], total: Sequence[float], objective: float,
         expected: float) -> float:  # fmt: skip
    """The share of the period's budget these minutes used, if ``expected`` requests arrive in
    the whole period."""
    return float(np.sum(missed)) / ((1 - objective) * expected)


def rings(missed: Sequence[float], total: Sequence[float], objective: float, alarm: Alarm,
          at_least: int = 0) -> int | None:  # fmt: skip
    """The first minute at which ``alarm`` rings, or None. ``missed`` and ``total`` count the
    requests of each minute. With few requests one miss is a large share: ``at_least`` misses must
    lie in the long window."""
    m = np.concatenate([[0.0], np.cumsum(missed, dtype=float)])
    n = np.concatenate([[0.0], np.cumsum(total, dtype=float)])
    long, short = round(alarm.long_hours * 60), round(alarm.short_hours * 60)
    for t in range(1, len(m)):
        a, b = max(0, t - long), max(0, t - short)
        far = burn(m[t] - m[a], n[t] - n[a], objective)
        near = burn(m[t] - m[b], n[t] - n[b], objective)
        if far >= alarm.burn and near >= alarm.burn and m[t] - m[a] >= max(1, at_least):
            return t - 1
    return None
