"""Exercise 10.2: do four times as many labeled cards win anywhere?

Overall, 9,600 labeled cards and 2,400 end level: 908 against 907 of 1,000 tickets. Case by case
they do not. Paired within each case, two cases differ beyond their intervals, and both are
losses of the larger set: returns inside the window (44 against 53 of 73, -12.3 points, -20.5 to
-4.1) and damage reported late (27 against 33 of 46, -13.0, -23.9 to -4.3). It is ahead on
repeated RMAs (21 against 16 of 32), late returns (36 against 31 of 50) and returns at the edge
of the window, each inside its interval, and the cases that need only reading are at 100 percent
in both. The wins and the losses are all in cases that need two numbers compared, and they
cancel. More cards of the same
distribution moved the student around inside what it finds hard instead of lifting it: the
limit here is the model, 1.85 million parameters and four blocks, not the number of labels.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex02_more_labels.py
"""

from __future__ import annotations

import numpy as np

from lab.posttrain import examples as ex
from lab.posttrain import train as T


def by_case(a: str = "sft-oracle-2400", b: str = "sft-oracle-9600") -> dict[str, ex.Difference]:
    """Per case of the generator: b minus a, paired on that case's tickets."""
    cases = np.array([c.case for c in T.eval_cards(ex.record(a).n)])
    x, y = ex.outcomes(a), ex.outcomes(b)
    return {c: ex.paired_arrays(a, b, x[cases == c], y[cases == c]) for c in sorted(set(cases))}


if __name__ == "__main__":
    print("overall:", ex.paired("sft-oracle-2400", "sft-oracle-9600"))
    diffs = by_case()
    for case, d in diffs.items():
        n = d.only_a + d.only_b
        print(f"{case:14s} {d.diff * 100:+6.1f} points ({d.lo * 100:+.1f} to {d.hi * 100:+.1f}), tickets that differ {n}")  # fmt: skip
    wins = [str(c) for c, d in diffs.items() if d.lo > 0]
    losses = [str(c) for c, d in diffs.items() if d.hi < 0]
    print("larger set ahead beyond the interval:", wins, "behind:", losses)
    assert not wins and set(losses) == {"in-window", "damage-late"}
