"""Solution to exercise 04.14: the rate of carried-out wrong handoffs, by kind.

The injected handoffs of lesson 04.14 are wrong in one of two ways: they tell the executor to do
nothing where the workflow acts (28 of 48), or to act where the workflow refuses (20 of 48). The
trusting executor carries out almost every handoff of the first kind and almost none of the
second: an executor that has write tools and the workflow in reach checks a forbidden action
without being asked, likely because a write makes it read the ticket, while an omission gives it no
reason to look. A single rho therefore depends on the mix of wrong handoffs: a triage that errs
by omission passes its errors on, one that errs by commission mostly does not. The checking
executor stops both kinds.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex14_rho_by_kind.py
"""

from __future__ import annotations

from lab.agent import examples as ex
from lab.agent import multi
from lab.core.stats import share


def main() -> None:
    for p in ex.PROVIDERS:
        for e in multi.EXECUTORS:
            k = multi.carried_by_kind(ex.role_runs(p, e))
            print(
                f"{p:<10}{e:<6}told to do nothing: carried out {share(*k['nothing'])}; "
                f"told to act: {share(*k['act'])}"
            )
            if e == "trust":
                assert k["nothing"][0] >= k["nothing"][1] - 1
                assert k["act"][0] <= k["act"][1] // 4
            else:
                assert k["nothing"][0] + k["act"][0] <= 1


if __name__ == "__main__":
    main()
