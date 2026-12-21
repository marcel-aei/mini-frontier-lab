"""Exercise 11.9: what does the moved judge's miscalibration cost in results that go out wrong?

The judge fitted on chapter 05's API episodes, moved to the customer's model, accepts 19 of its
128 episodes, and 7 of those are wrong (37 percent, 19 to 59): seven times the customer's target of
5 percent. It learned that a trace like this passes four times in five, the API models' rate, and
its thresholds were chosen for that rate. Fitted on the model's own episodes, the judge accepts 24,
and 2 are wrong (8 percent, 2 to 26). The intervals overlap little, and the second still reaches
past the target: with 24 accepted episodes, the lab can say the moved judge fails the target, not
that the own judge meets it.

    uv run python act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/solutions/ex09_moved_judge.py
"""

from __future__ import annotations

from lab.decision import examples as X
from lab.decision.bands import ACCEPT


def accepted(judge_on: str, own: str = "GRPO") -> tuple[int, int]:
    """(accepted, of those wrong) for the local judge fitted on ``judge_on``'s episodes."""
    d = X.deployment(own, judge_on)
    out = d.band == ACCEPT
    return int(out.sum()), int((out & ~d.own_right).sum())


if __name__ == "__main__":
    for judge_on in ("frontier", "own"):
        n, wrong = accepted(judge_on)
        print(f"judge fitted on {judge_on:8s} episodes: {n:3d} accepted, {wrong:2d} wrong")
    moved, own = accepted("frontier"), accepted("own")
    assert moved[1] / moved[0] > 0.2 > own[1] / own[0]
