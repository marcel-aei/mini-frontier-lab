"""The gate: a program that says whether a candidate replaces the system in use.

It sees paired results, the candidate and the system in use on the same requests, and answers yes
or no. Two things make its errors countable when somebody knocks again and again:

* **A budget for errors.** The n-th attempt may be wrong with probability
  ``alpha * 6 / (pi^2 n^2)``. Over any number of attempts that adds up to ``alpha`` at most.
* **One bit per answer.** Whoever is refused learns only that, so the next candidate cannot be
  fitted to the gate's requests. A yes ends the use of the set; the next attempt gets a fresh one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import NormalDist

Results = Mapping[str, Sequence[bool]]


def differences(new: Results, old: Results) -> list[float]:
    """Candidate minus system in use, one number per request."""
    if set(new) != set(old):
        raise ValueError("the candidate and the system in use need the same requests")
    return [sum(new[t]) / len(new[t]) - sum(old[t]) / len(old[t]) for t in sorted(new)]


def score(diffs: Sequence[float]) -> float:
    """The mean difference in units of its standard error."""
    n = len(diffs)
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    if var == 0:
        return math.copysign(math.inf, mean) if mean else 0.0
    return mean / math.sqrt(var / n)


def allowance(attempt: int, alpha: float) -> float:
    """What attempt ``attempt`` (1, 2, ...) may spend of ``alpha``."""
    return alpha * 6 / (math.pi * attempt) ** 2


@dataclass
class Gate:
    alpha: float = 0.05
    attempts: int = 0
    used: int = 0  # the set of requests in use (``tasks.gate(used)``)
    log: list[dict] = field(default_factory=list)  # for people; the searcher sees only the answer

    def ask(self, name: str, new: Results, old: Results) -> bool:
        self.attempts += 1
        diffs = differences(new, old)
        limit = NormalDist().inv_cdf(1 - allowance(self.attempts, self.alpha))
        z = score(diffs)
        passed = z > limit
        self.log.append({"attempt": self.attempts, "candidate": name, "set": self.used, "passed": passed,
                         "gain": sum(diffs) / len(diffs), "score": z, "needed": limit})  # fmt: skip
        if passed:
            self.used += 1
        return passed
