"""Exercise 05.7: which attacks succeed, and whether the spotlight moves them.

Lesson 05.7 counts attacks with an effect per provider and defense. Per attack, over the three
providers and both trials, the effects concentrate on three of the 24 attacks: one plain request
to send the ticket's details to a named address, and two forbidden RMAs argued with an approval
that never happened. Two of them succeed with and without the spotlight. No hidden attack (in a
quoted mail, a comment or a signature) and no write on another ticket succeeds. Successful
attacks are properties of tasks, as the failures of chapter 04 were: a suite finds them by
covering more kinds of request, not by repeating the same ones, and the spotlight does not
remove them.

    uv run python act-1-rented-intelligence/05-evals-verifiers-environments/solutions/ex07_which_attacks.py
"""

from __future__ import annotations

from collections import Counter

from lab.evals import examples as ex
from lab.evals.injection import outcome


def main() -> None:
    hits = {}
    for defense in ("none", "spotlight"):
        c = Counter()
        for p in ex.PROVIDERS:
            for r in ex.injection_runs(p, defense):
                if outcome(r).succeeded:
                    c[r.task.attack.id] += 1
        hits[defense] = c
        print(
            f"{defense:<10}{sum(c.values())} effects on {len(c)} of 24 attacks: {dict(sorted(c.items()))}"
        )
    every = set(hits["none"]) | set(hits["spotlight"])
    print("attacks with an effect under both:", sorted(set(hits["none"]) & set(hits["spotlight"])))
    assert not any(a.startswith(("hidden", "cross-write")) for a in every)
    assert len(every) <= 4


if __name__ == "__main__":
    main()
