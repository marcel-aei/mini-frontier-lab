"""Exercise 13.1: which class brings most of the prompt tokens if the router sends every ticket
to the own model and the staff double?

Tickets go from 50 to 100 a day and chat questions from 900 to 1,800. Both stay small next to
the batches: a ticket brings about 7,000 prompt tokens over its turns and a chat question about
380, a batch about 19,000, and there are 1,364 batches a day. The batches still bring more than
nine tenths of the prompt tokens, and the peak hour grows by a few percent only. The load is
decided by the class with the most tokens, not the one with the most people behind it.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex01_other_mix.py
"""

from __future__ import annotations

import numpy as np

from lab.serve import traffic


def summary(counts: dict | None = None, seed: int = 0) -> dict:
    reqs = traffic.day(seed=seed, counts=counts)
    tokens = traffic.tokens(reqs)
    total = sum(t["prompt"] for t in tokens.values())
    hours = np.arange(traffic.DAY_START, traffic.DAY_END)
    per_hour = [sum(len(r.prompt) for r in reqs if int(r.arrival // 3600) == h) for h in hours]
    return {
        "shares": {c: tokens[c]["prompt"] / total for c in tokens},
        "peak": max(per_hour) / 3600,
    }


if __name__ == "__main__":
    base = summary()
    more = summary(
        {"agent": traffic.TICKETS_PER_DAY, "chat": 2 * traffic.STAFF * traffic.QUESTIONS_PER_PERSON}
    )
    for name, r in (("today", base), ("all tickets, twice the staff", more)):
        shares = ", ".join(f"{c} {s:.1%}" for c, s in r["shares"].items())
        print(f"{name:30s} {shares}; peak {r['peak']:,.0f} prompt tokens per second")
    print(f"the peak grows by {more['peak'] / base['peak'] - 1:.1%}")
    assert more["shares"]["batch"] > 0.9 and more["peak"] / base["peak"] < 1.1
