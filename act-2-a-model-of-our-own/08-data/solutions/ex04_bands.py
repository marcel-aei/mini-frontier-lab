"""Exercise 08.4: 20 bands of 5 rows instead of 14 of 8.

The chance of becoming candidates is one half where (1 - s^5)^20 = 1/2, at s = 0.51; the
rule of thumb (1/b)^(1/r) = 0.55 places the steep part of the curve, not its middle. With 14
bands of 8 rows the middle was at 0.68. At s = 0.5 the formula gives
1 - (1 - 0.5^5)^20 = 0.47: about 94 of 200 near copies, against about 11 with 14 bands of 8. Fewer rows per
band make agreement in a band easier, so the curve moves to the left: more near copies are
found, and more pairs of merely similar pages become candidates that a later exact check has
to reject.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex04_bands.py
"""

from __future__ import annotations

import numpy as np

from lab.core.stats import wilson
from lab.data import dedup
from lab.data import examples as ex


def main() -> None:
    hasher = dedup.MinHasher(bands=20, rows=5)
    s = np.linspace(0, 1, 100_001)
    half = s[np.argmin(abs(dedup.collision_probability(s, 20, 5) - 0.5))]
    print(f"one half at s = {half:.3f}; rule of thumb (1/b)^(1/r) = {(1 / 20) ** (1 / 5):.3f}")
    base = [t for t in ex.web_train_texts() if len(t.split()) > 300][:200]
    caught, js = 0, []
    for j, t in enumerate(base):
        a, b = dedup.shingles(t), dedup.shingles(dedup.mutate(t, 0.5, j))
        js.append(dedup.jaccard(a, b))
        agree = (hasher.signature(a) == hasher.signature(b)).reshape(20, 5)
        caught += bool(agree.all(1).any())
    expected = float(np.mean(dedup.collision_probability(np.array(js), 20, 5)))
    lo, hi = wilson(caught, len(base))
    print(
        f"near copies at Jaccard {np.mean(js):.3f}: {caught} of {len(base)} flagged "
        f"({lo:.0%}-{hi:.0%}); formula {expected:.0%}"
    )
    assert 0.50 < half < 0.52
    assert lo <= expected <= hi


if __name__ == "__main__":
    main()
