"""Exercise 16.3: choose on one half of the batches, look at the other half.

The lead disappears on the half that did not take part in the choice: it was luck. A version that
is really better keeps its lead there, but with so few batches the choice often misses it.
"""

from __future__ import annotations

import numpy as np

from lab.improve import examples as I

ROUNDS = 4000


def choose(results: np.ndarray, rng, lift: float) -> tuple[float, float, bool]:
    """(lead on the choosing half, lead on the other half, was the better version chosen)."""
    # each version gets, for every batch, one of the recorded runs by lot
    runs = rng.permuted(results, axis=1)[:, :20]
    if lift:  # version 0 solves some batches that failed
        failed = runs[:, 0] == 0
        runs[failed, 0] = rng.random(failed.sum()) < lift / (1 - results.mean())
    half = rng.permutation(48)
    a, b = runs[half[:24]].mean(0), runs[half[24:]].mean(0)
    best = int(rng.choice(np.flatnonzero(a == a.max())))  # a draw is decided by lot
    return a[best] - a[1:].mean(), b[best] - b[1:].mean(), best == 0


if __name__ == "__main__":
    results = np.array(list(I.batches().values()), float)
    rng, out = np.random.default_rng(0), {}
    for lift in (0.0, 0.10):
        here, there, hit = np.mean([choose(results, rng, lift) for _ in range(ROUNDS)], axis=0)
        out[lift] = here, there, hit
        print(f"real advantage of one version {100 * lift:.0f} points: the winner leads by "
              f"{100 * here:.1f} where it was chosen and by {100 * there:.1f} on the other half"
              + (f"; the better version was chosen in {hit:.0%} of {ROUNDS:,} rounds" if lift else ""))  # fmt: skip
    assert out[0.0][0] > 0.05 and abs(out[0.0][1]) < 0.01
    assert out[0.10][1] > 0.01 and out[0.10][2] < 0.7
