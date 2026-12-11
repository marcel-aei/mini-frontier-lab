"""Exercise 08.3: raise the threshold until the filter keeps half as many pages.

Prediction: a stricter filter keeps the pages it is surest about, so precision rises and recall
falls, roughly in proportion to how many pages are dropped. F1 can go either way; it falls if
recall drops faster than precision rises.

Measured on the 2,000 test pages: precision rises and recall falls, as predicted. F1 falls:
at this quality of classifier, the pages it is surest about are not much more often the
judge's than the ones near the boundary. A stricter threshold buys cleaner data at the price of
less of it, which chapter 09 has to pay in tokens.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex03_threshold.py
"""

from __future__ import annotations

import numpy as np

from lab.core.stats import share
from lab.data import examples as ex
from lab.data import quality


def main() -> None:
    _, test = ex.web_split()
    labels = np.array([d.edu for d in test])
    clf = ex.classifier()
    logits = clf.logits(test)
    base = logits >= clf.threshold
    strict_t = np.sort(logits)[::-1][base.sum() // 2 - 1]  # keeps half as many pages
    strict = logits >= strict_t
    for name, pred in (("chosen threshold", base), ("half as many kept", strict)):
        c = quality.counts(labels, pred)
        print(
            f"{name}: kept {int(pred.sum())}, precision {share(c['tp'], c['tp'] + c['fp'])}, "
            f"recall {share(c['tp'], c['tp'] + c['fn'])}, F1 {quality.f1(labels, pred):.2f}"
        )
    cb, cs = quality.counts(labels, base), quality.counts(labels, strict)
    assert abs(int(strict.sum()) - int(base.sum()) / 2) <= 1
    assert cs["tp"] / (cs["tp"] + cs["fp"]) > cb["tp"] / (cb["tp"] + cb["fp"])  # precision up
    assert cs["tp"] < cb["tp"]  # recall down
    assert quality.f1(labels, strict) < quality.f1(labels, base)


if __name__ == "__main__":
    main()
