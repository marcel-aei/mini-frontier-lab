"""The measurements of chapter 11 on the cards, read from the recorded runs.

The preference runs live in ``data/fixtures/11``, the models they start from or are compared
with in ``data/fixtures/10``; every run was evaluated on the same 1,000 test tickets, so two
runs compare paired, as in chapter 10.
"""

from __future__ import annotations

import collections
from functools import cache

import numpy as np

from lab.align import preference as P
from lab.posttrain import cards as C
from lab.posttrain import examples as X10
from lab.posttrain import train as T

DPO_RUNS = ("dpo", "dpo-lr5e-6", "dpo-beta0.5", "dpo-nll")
OUTCOMES = ("right", "missed", "wrong write", "invalid")


@cache
def record(name: str) -> T.Record:
    """A run of this chapter, or of chapter 10 when the name is one of its runs."""
    return P.load(name) if (P.RUNS_DIR / f"{name}.json").exists() else X10.record(name)


def outcomes(name: str) -> np.ndarray:
    return np.array(record(name).outcomes)


def paired(a: str, b: str) -> X10.Difference:
    """Success of ``b`` minus ``a`` on the same test tickets, with a bootstrap interval."""
    return X10.paired_arrays(a, b, outcomes(a), outcomes(b))


def kinds_of_outcome(name: str) -> dict[str, int]:
    """How often a run's actions are right, missed, a wrong write or invalid."""
    r = record(name)
    c = collections.Counter(C.outcome(k, a) for k, a in zip(T.eval_cards(r.n), r.actions))
    return {o: c[o] for o in OUTCOMES}


def reward_model_by_kind() -> dict[str, tuple[int, int]]:
    """Per kind of test pair (which outcome was preferred over which): how often the reward
    model scored the chosen action above the rejected one, as (right, n)."""
    f = record("rm").final
    cards = {c.prompt: c for c in T.eval_cards()}
    out: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for (prompt, w, r), ok in zip(f["test_pairs"], f["test_right"], strict=True):
        card = cards[prompt]
        kind = f"{C.outcome(card, w)} > {C.outcome(card, r)}"
        out[kind][0] += ok
        out[kind][1] += 1
    return {k: (v[0], v[1]) for k, v in sorted(out.items(), key=lambda kv: -kv[1][1])}


def sae_cases() -> list[dict]:
    """Per case with a selective latent: how often it fires inside and outside the case on the
    test cards, and how many in-case and other actions change when it is removed."""
    f = record("sae").final
    cards = T.eval_cards()
    rows = []
    for case, v in f["latents"].items():
        inside = [c.case == case for c in cards]
        changed = [a != b for a, b in zip(f["actions"], v["removed"], strict=True)]
        right = [C.outcome(c, a) == "right" for c, a in zip(cards, v["removed"], strict=True)]
        before = [C.outcome(c, a) == "right" for c, a in zip(cards, f["actions"], strict=True)]
        rows.append({
            "case": case, "latent": v["latent"], "n": sum(inside),
            "fires_in_case": v["fires_in_case"], "fires_elsewhere": v["fires_elsewhere"],
            "changed_in_case": sum(c for c, i in zip(changed, inside) if i),
            "changed_elsewhere": sum(c for c, i in zip(changed, inside) if not i),
            "right_before": sum(b for b, i in zip(before, inside) if i),
            "right_after": sum(r for r, i in zip(right, inside) if i),
        })  # fmt: skip
    return rows
