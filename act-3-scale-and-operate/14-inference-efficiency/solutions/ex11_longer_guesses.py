"""Exercise 14.11: more than three guesses from the MTP layer.

A fourth and a fifth guess cost what the third did, about half a millisecond each, and are kept
with the last measured acceptance of 0.86. The time per token falls more and more slowly, from
1.22 ms with three guesses to 1.14 at its lowest, with five or six: a guess that late counts
only if all before it held. Copying three tokens takes 0.90 ms per token, so more guesses do not
let the trained layer catch up. This is a calculation beyond the measured range; real acceptance
tends to fall with the position.
"""

from __future__ import annotations

from lab.infer import examples as X
from lab.infer.speculate import conditional, expected_tokens


def ms_per_token(k: int) -> float:
    """Milliseconds per token with ``k`` guesses: measured up to three, carried on after that."""
    rows = {n: X.drafts(f"mtp-{n}")[1] for n in (1, 2, 3)}
    if k in rows:
        return rows[k].step / rows[k].per_step * 1000
    each = rows[3].step - rows[2].step
    held = conditional(rows[3].accepted, rows[3].drafts)
    rates = held + [held[-1]] * (k - 3)
    return (rows[3].step + (k - 3) * each) / expected_tokens(rates, k) * 1000


if __name__ == "__main__":
    times = {k: ms_per_token(k) for k in range(1, 13)}
    copy = X.drafts("ngram-3")[1]
    copying = copy.step / copy.per_step * 1000
    best = min(times, key=times.get)
    print("MTP, ms per token: " + ", ".join(f"k={k} {t:.2f}" for k, t in times.items()))
    print(f"lowest at {best} guesses: {times[best]:.2f} ms; copying 3 tokens: {copying:.2f} ms")
    assert copying < times[best]
