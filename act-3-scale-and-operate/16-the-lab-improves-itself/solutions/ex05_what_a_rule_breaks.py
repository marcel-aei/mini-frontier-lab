"""Exercise 16.5: what a rule breaks.

Written without a look at the failures, the rules do repair something: returns that come too late are
refused far more often. They pay for it with returns and escalations that are due and no longer
happen. That pattern looks like a model that has become more hesitant, not like one that compares numbers
better: it gains where the right answer is no and loses where it is yes.
"""

from __future__ import annotations

from collections import Counter

from lab.improve import examples as I


def without_rules() -> dict[str, tuple[int, int]]:
    """Eight runs of the unchanged system on the batches of the searches."""
    mine, ok, n = I.solved("start"), Counter(), Counter()
    for e in I.gpu("probe-record")["episodes"]:
        if e["task"] in mine:
            for t in I.request(e["task"]).tickets:
                n[t.case] += 1
                ok[t.case] += e["modes"][t.ticket] == "ok"
    return {c: (ok[c], n[c]) for c in n}


def with_rules(way: str) -> dict[str, tuple[int, int]]:
    ok, n = Counter(), Counter()
    for s in I.searches():
        for x in s["log"]:
            if s["way"] == way and "right" in x:
                for case, (a, b) in I.by_case(x["name"]).items():
                    ok[case] += a
                    n[case] += b
    return {c: (ok[c], n[c]) for c in n}


if __name__ == "__main__":
    old, new = without_rules(), with_rules("blind")
    change = {c: 100 * (new[c][0] / new[c][1] - old[c][0] / old[c][1]) for c in old}
    for c in sorted(change, key=change.get):
        print(f"{c:15s} {old[c][0]:3d} of {old[c][1]:3d} -> {new[c][0]:3d} of {new[c][1]:3d}   {change[c]:+5.0f} points")  # fmt: skip
    assert max(change, key=change.get) == "too-late"
    assert min(change["premium"], change["overdue"]) < -20
