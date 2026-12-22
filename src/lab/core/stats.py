"""How sure a measured share is: Wilson intervals for k successes out of n.

Recall of 86 percent means little without its n. With 80 questions one answer is 1.25 points,
and the 95 percent interval of 69/80 runs from 77 to 92 percent. Every share in a lesson
carries its n and this interval; chapter 05 builds the eval statistics on top of it.
"""

from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for ``k`` successes in ``n`` trials (95 percent for ``z=1.96``)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def share(k: int, n: int) -> str:
    """``k/n`` as a percentage with its 95 percent interval, e.g. ``86% (69/80, 77-92%)``.

    An interval too narrow for whole percent keeps the decimals that tell its ends apart, so that
    3,000 of 3,000 reads ``99.9-100.0%`` and not ``100-100%``, which would claim certainty."""
    lo, hi = wilson(k, n)
    for digits in range(4):
        low, high = f"{lo * 100:.{digits}f}", f"{hi * 100:.{digits}f}"
        if low != high:
            break
    return f"{k / n:.0%} ({k}/{n}, {low}-{high}%)"


def error_bars(k: int, n: int) -> tuple[float, float]:
    """Distances from ``k/n`` down and up to the interval's ends, for ``yerr`` in matplotlib."""
    lo, hi = wilson(k, n)
    return max(0.0, k / n - lo), max(0.0, hi - k / n)  # rounding can push 100% a hair below 0
