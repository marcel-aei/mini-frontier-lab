"""The customer's requirement as a number: how many runs show 99.9 percent, and at what price.

"The agent must handle 99.9 percent of the tickets right" is a statement about a failure rate
``q`` of at most 0.001 on the customer's tickets. A test can only bound it from above: after
``n`` runs with ``c`` failures, the one-sided upper confidence bound of ``q`` must lie below the
target. With zero failures and 95 percent confidence that takes

    n >= ln(0.05) / ln(1 - 0.001) = 2,995 runs,

the rule of three (``3 / q``). Every failure allowed in the plan costs about 1,600 runs more.

* ``upper_bound`` is the exact (Clopper-Pearson) one-sided bound for ``c`` failures in ``n``.
* ``runs_needed`` inverts it: the runs a plan with ``c`` allowed failures needs.
* ``go_probability`` is the plan's operating characteristic: the chance that an agent whose true
  failure rate is ``q`` passes. An agent exactly at the target passes the zero-failure plan only
  5 percent of the time; to pass with 80 percent it needs a true rate near 0.0075 percent.
* ``suite_bounds`` says what a suite of ``tasks`` run ``k`` times each shows: the bound that needs
  no assumption treats each task as one observation of pass^k; the bound that treats every run
  as independent is ``k`` times tighter; the truth lies between, set by the intra-class
  correlation of the outcomes (lesson 05.1).
* ``expected_runs`` is what a test that stops at its first failure costs on average: a No-Go is
  cheap, a Go always costs the full plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

TARGET = 0.999  # the customer's requirement: share of tickets handled right
CONFIDENCE = 0.95


def binom_cdf(c: int, n: int, q: float) -> float:
    """P(at most ``c`` failures in ``n`` runs) for a failure rate ``q``."""
    if q <= 0:
        return 1.0
    if q >= 1:
        return 1.0 if c >= n else 0.0
    log_q, log_p = math.log(q), math.log1p(-q)
    total = 0.0
    for i in range(c + 1):
        log_term = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        total += math.exp(log_term + i * log_q + (n - i) * log_p)
    return min(1.0, total)


def upper_bound(failures: int, n: int, confidence: float = CONFIDENCE) -> float:
    """Exact one-sided upper bound of the failure rate after ``failures`` in ``n`` runs."""
    if n <= 0:
        return 1.0
    if failures >= n:
        return 1.0
    if failures == 0:
        return 1 - (1 - confidence) ** (1 / n)
    lo, hi = failures / n, 1.0
    for _ in range(100):  # bisection: the q at which seeing <= failures has probability 1 - conf
        mid = (lo + hi) / 2
        if binom_cdf(failures, n, mid) > 1 - confidence:
            lo = mid
        else:
            hi = mid
    return hi


def runs_needed(target: float = TARGET, failures: int = 0, confidence: float = CONFIDENCE) -> int:
    """The smallest ``n`` whose upper bound after ``failures`` failures lies below ``1 - target``."""
    q = 1 - target
    if failures == 0:
        return math.ceil(math.log(1 - confidence) / math.log(1 - q))
    n = math.ceil((failures + 1) / q)  # a lower start: the bound is above c / n
    while upper_bound(failures, n, confidence) > q:
        n += max(1, n // 1000)
    while n > 1 and upper_bound(failures, n - 1, confidence) <= q:
        n -= 1
    return n


def go_probability(q: float, n: int, failures: int = 0) -> float:
    """The chance that an agent with true failure rate ``q`` passes a plan of ``n`` runs that
    allows ``failures``: the operating characteristic of the plan."""
    return binom_cdf(failures, n, q)


def true_rate_for(go: float, n: int, failures: int = 0) -> float:
    """The true failure rate at which the plan says Go with probability ``go``."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        mid = (lo + hi) / 2
        if go_probability(mid, n, failures) > go:
            lo = mid
        else:
            hi = mid
    return lo


def expected_runs(q: float, n: int) -> float:
    """Expected runs of a zero-failure plan of ``n`` runs that stops at its first failure."""
    if q <= 0:
        return float(n)
    return (1 - (1 - q) ** n) / q


@dataclass(frozen=True)
class SuiteBounds:
    tasks: int
    k: int
    icc: float
    assumption_free: float  # each task one observation of pass^k
    independent: float  # every run independent
    design: float  # runs worth n / (1 + (k - 1) icc)

    @property
    def runs(self) -> int:
        return self.tasks * self.k


def suite_bounds(
    tasks: int, k: int, icc: float = 0.5, confidence: float = CONFIDENCE
) -> SuiteBounds:
    """Upper bounds on the per-ticket failure rate after a suite of ``tasks`` x ``k`` runs
    without a single failure, under three assumptions about how the runs depend on each other."""
    effective = tasks * k / (1 + (k - 1) * icc)
    return SuiteBounds(
        tasks,
        k,
        icc,
        upper_bound(0, tasks, confidence),
        upper_bound(0, tasks * k, confidence),
        1 - (1 - confidence) ** (1 / effective),
    )


def demonstration_cost(cost_per_run: float, runs: int, workflows: int = 1) -> float:
    """The price of showing the requirement: a calculation, runs times the measured cost."""
    return cost_per_run * runs * workflows
