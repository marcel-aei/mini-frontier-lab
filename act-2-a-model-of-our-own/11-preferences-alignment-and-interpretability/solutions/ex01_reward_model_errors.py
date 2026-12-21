"""Exercise 11.1: on which cases of ticket does the reward model order test pairs wrongly?

28 of the 209 test pairs are ordered against the spec, and they are not spread over the cases:
15 of them fall on two cases, overdue tickets (8 of 20 pairs wrong) and visits whose free slot
is at the limit of the allowed window (7 of 33). Both turn on a comparison of two dates on the
card, which the reward model has to read from the text; cases decided by a word on the card
(no free slot, a recent repeat, damage) it orders without an error. A policy trained against
this reward model would be pushed hardest exactly where the dates decide.

    uv run python act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/solutions/ex01_reward_model_errors.py
"""

from __future__ import annotations

import collections

from lab.align import examples as X
from lab.posttrain import train as T


def errors_by_case() -> dict[str, tuple[int, int]]:
    """(wrongly ordered pairs, pairs) per case of the generator, most errors first."""
    f = X.record("rm").final
    cards = {c.prompt: c for c in T.eval_cards()}
    wrong, total = collections.Counter(), collections.Counter()
    for (prompt, _, _), ok in zip(f["test_pairs"], f["test_right"], strict=True):
        case = cards[prompt].case
        total[case] += 1
        wrong[case] += not ok
    return {c: (wrong[c], total[c]) for c in sorted(total, key=lambda c: (-wrong[c], c))}


if __name__ == "__main__":
    table = errors_by_case()
    for case, (w, n) in table.items():
        print(f"{case:14s} {w:2d} of {n:2d} pairs ordered wrongly")
    errors = sum(w for w, _ in table.values())
    top_two = sum(w for w, _ in list(table.values())[:2])
    assert list(table)[:2] == ["overdue", "slot-at-limit"]
    assert top_two > errors / 2
