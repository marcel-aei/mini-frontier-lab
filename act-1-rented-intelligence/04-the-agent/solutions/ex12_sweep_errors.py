"""Solution to exercise 04.12: where the designs go wrong on the field notice.

A ticket of a sweep can end wrong in two ways: it is affected and did not get what the ranking
demands (no write, or an RMA where a backorder was due, or the reverse), or it is not affected
and got a write anyway. One loop per ticket cannot know the ranking, so almost all of its wrong
tickets are affected ones (74 of 74, 49 of 53 and 61 of 64). Gemini's single loop fails on both
sides, 74 affected tickets wrong and 49 written although the notice did not apply to them: it
loses track of which ticket it has decided, which is what its lead repairs (21 wrong tickets).

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex12_sweep_errors.py
"""

from __future__ import annotations

from lab.agent import examples as ex
from lab.agent import sweep


def errors(runs):
    affected = unaffected = 0
    for r in runs:
        for ticket, ok in r.correct.items():
            if not ok:
                if ticket in r.sweep.affected:
                    affected += 1
                else:
                    unaffected += 1
    return affected, unaffected


def main() -> None:
    for p in ex.PROVIDERS:
        for d in sweep.DESIGNS:
            a, u = errors(ex.sweep_runs(p, d))
            print(f"{p:<10}{d:<11}wrong tickets {a + u:>3}: affected {a:>3}, not affected {u:>3}")
        a, u = errors(ex.sweep_runs(p, "per_ticket"))
        assert a > 0
    a, u = errors(ex.sweep_runs("gemini", "loop"))
    assert a > 0 and u > 0


if __name__ == "__main__":
    main()
