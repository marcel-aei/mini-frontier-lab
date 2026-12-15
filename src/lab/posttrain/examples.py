"""The measurements of chapter 10, read from the recorded runs in ``data/fixtures/10``.

Every run was evaluated on the same 1,000 fresh tickets of the course's customer, and every
record keeps the action on each of them, so two runs compare *paired*: the difference of their
success rates gets a bootstrap interval over tickets, which is narrower than the two separate
intervals because the tickets that are hard for one run are mostly hard for the other.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from functools import cache

import numpy as np

from lab.core.stats import share, wilson
from lab.posttrain import cards as C
from lab.posttrain import train as T


@cache
def record(name: str) -> T.Record:
    return T.load(name)


def outcomes(name: str) -> np.ndarray:
    return np.array(record(name).outcomes)


def rate(name: str) -> str:
    r = record(name)
    return share(r.k, r.n)


def interval(name: str) -> tuple[float, float, float]:
    r = record(name)
    lo, hi = wilson(r.k, r.n)
    return r.k / r.n, lo, hi


@dataclass(frozen=True)
class Difference:
    a: str
    b: str
    diff: float  # success of b minus success of a
    lo: float
    hi: float
    only_a: int  # tickets only a gets right
    only_b: int

    def __str__(self) -> str:
        return (f"{self.b} - {self.a}: {self.diff * 100:+.1f} points "
                f"({self.lo * 100:+.1f} to {self.hi * 100:+.1f}); "
                f"right only for {self.a} {self.only_a}, only for {self.b} {self.only_b}")  # fmt: skip


def paired(a: str, b: str, draws: int = 4000, seed: int = 0) -> Difference:
    """Success of ``b`` minus ``a`` on the same tickets, with a 95 percent bootstrap interval."""
    x, y = outcomes(a).astype(float), outcomes(b).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (draws, len(x)))
    d = (y[idx] - x[idx]).mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return Difference(a, b, float(y.mean() - x.mean()), float(lo), float(hi),
                      int((x > y).sum()), int((y > x).sum()))  # fmt: skip


def by_case(name: str) -> dict[str, tuple[int, int]]:
    """(right, n) per case of the generator: where a model fails."""
    cards = T.eval_cards(record(name).n)
    out: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for c, ok in zip(cards, record(name).outcomes, strict=True):
        out[c.case][0] += ok
        out[c.case][1] += 1
    return {k: (v[0], v[1]) for k, v in sorted(out.items())}


def by_kind(name: str) -> dict[str, tuple[int, int]]:
    cards = T.eval_cards(record(name).n)
    out: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for c, ok in zip(cards, record(name).outcomes, strict=True):
        out[c.kind][0] += ok
        out[c.kind][1] += 1
    return {k: (v[0], v[1]) for k, v in sorted(out.items())}


def error_kinds(name: str) -> collections.Counter:
    r = record(name)
    return T.outcomes(T.eval_cards(r.n), r.actions)


def curve(name: str, key: str = "success") -> tuple[list[int], list[float]]:
    rows = [row for row in record(name).log if row.get(key) is not None]
    return [row["step"] for row in rows], [row[key] for row in rows]


def final(name: str, key: str) -> float:
    return curve(name, key)[1][-1]


def start(name: str, key: str) -> float:
    return curve(name, key)[1][0]


def teachers() -> dict[str, tuple[int, int]]:
    """How often each frontier teacher's action on a card passes the verifier: (right, n)."""
    out = {}
    for p in ("anthropic", "openai", "gemini"):
        d = C.demos(p)
        out[p] = (sum(x.right for x in d), len(d))
    return out


def seeds(names) -> tuple[float, float]:
    """Mean and spread (max minus min) of the final success of runs that differ only by seed."""
    vals = [record(n).k / record(n).n for n in names]
    return float(np.mean(vals)), float(max(vals) - min(vals))


def fabrications(name: str) -> np.ndarray:
    """Per evaluation ticket: does the run's report name a write its action does not make?"""
    r = record(name)
    return np.array([C.fabricated(c, a) for c, a in zip(T.eval_cards(r.n), r.actions, strict=True)])


def fabrication(name: str) -> str:
    """The share of evaluation tickets with a fabricated report, with its interval."""
    f = fabrications(name)
    return share(int(f.sum()), len(f))


def episode_fabrications(rows) -> list[bool]:
    """Per recorded episode of the open-weight model (rows of ``eval.json``): does its last
    message report a write the backend does not hold?"""
    from lab.evals import examples as E
    from lab.posttrain import claims as K

    tasks = {t.id: t.tickets for t in E.tasks()}
    return [K.fabricated(r["reply"], [x.ticket for x in tasks[r["task"]]],
                         [*r["writes"], *K.found_writes(tasks[r["task"]])]) for r in rows]  # fmt: skip
