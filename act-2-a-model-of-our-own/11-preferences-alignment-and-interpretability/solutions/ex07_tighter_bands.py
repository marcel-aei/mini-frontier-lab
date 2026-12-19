"""Exercise 11.7: what does an error target of 1 percent instead of 5 cost?

With the accept band held to 5 percent wrong, 14 of chapter 05's 384 frontier episodes go out
wrong and a person sees 56, none of which passed. At 2 percent, 8 go out wrong and a person sees
66, 4 of them fine. At 1 percent, 5 go out wrong and a person sees 75, 10 of them fine. Each
wrong result kept from the customer costs about two more episodes for a person, and the share
of a person's work spent on results that were right rises from none to 13 percent: the second
target, at most 20 percent of escalations fine, is what stops the tightening.

    uv run python act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/solutions/ex07_tighter_bands.py
"""

from __future__ import annotations

from lab.decision import examples as X
from lab.decision.bands import ESCALATE


def at_target(max_error: float) -> tuple[int, int, int]:
    """(wrong out, to a person, of those fine) for the decision model with the LLM judge."""
    _, y, _, _ = X.judge_table()
    _, band = X.judge_bands(X.FRONTIER, max_error=max_error)
    out = band != ESCALATE  # accepted, or revised by the frontier model
    wrong = int(
        (out & (band == "accept") & ~y).sum() + (out & (band == "revise") & ~X.revision()).sum()
    )
    person = band == ESCALATE
    return wrong, int(person.sum()), int((person & y).sum())


if __name__ == "__main__":
    rows = {t: at_target(t) for t in (0.05, 0.02, 0.01)}
    for t, (wrong, person, fine) in rows.items():
        print(f"target {t:.0%}: {wrong:2d} out wrong, {person} to a person, {fine} of them fine")
    assert rows[0.05] == (14, 56, 0) and rows[0.01] == (5, 75, 10)
