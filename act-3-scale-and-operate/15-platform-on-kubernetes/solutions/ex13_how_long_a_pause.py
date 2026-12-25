"""Exercise 15.13: was a pause of 40 seconds enough, or luck?

The worst case for being found is the gap of the run without a pause: the new replica was ready, and
the gateway still had the old list of addresses. A request that comes ``t`` seconds after the order
to stop breaks off if its answer takes longer than the rest of the pause. Expected per replaced
replica: the rate of requests times the chance of such an answer, summed over the time in which the
replica is still found. A calculation from recorded answer times.
"""

from __future__ import annotations

import numpy as np

from lab.ops import examples


def broken(
    pause: float, found: float, rate: float, seconds: np.ndarray, step: float = 0.1
) -> float:
    """Expected broken answers of one replica. Answers begun before the order count as well."""
    times = np.arange(-seconds.max(), found, step)
    return rate * step * sum(float(np.mean(seconds > pause - t)) for t in times)


if __name__ == "__main__":
    plain, paused = examples.rollout(False), examples.rollout(True)
    turned = sorted(x["at"] - plain["began"] for x in plain["gateway"] if x["status"] == 422)
    cut = max(range(1, len(turned)), key=lambda i: turned[i] - turned[i - 1])
    found = max(turned[cut - 1] - turned[0], turned[-1] - turned[cut])
    seconds = np.array([x["seconds"] for x in paused["gateway"]])
    rate = len(seconds) / paused["window"]  # at worst the replica gets every request
    print(f"found for up to {found:.0f} s, longest answer {seconds.max():.0f} s: "
          f"safe from {found + seconds.max():.0f} s on")  # fmt: skip
    expected = {p: broken(p, found, rate, seconds) for p in (20, 40, 50)}
    for pause, n in expected.items():
        print(f"  pause of {pause} s: {n:.2f} broken answers expected per replaced replica")
    print(f"the four replacements with 40 s: {np.exp(-4 * expected[40]):.0%} chance to see none")
    assert expected[20] > 1 > expected[40] > expected[50] == 0
