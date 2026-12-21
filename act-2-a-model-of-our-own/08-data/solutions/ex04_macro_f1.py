"""Exercise 08.4: the lab's classifier scored the way FineWeb-Edu's card scores its own.

The F1 of the kept class is 0.50; the F1 of the rejected class, nine pages in ten, is 0.94,
because a classifier that keeps few pages gets most rejections right. Their average is 0.72, the
kind of number the card reports as 82 percent. The gap between the two ways of reading the same
predictions, 0.22 here and 0.14 for the reference, is larger than the gap between the two
classifiers on the kept class.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex04_macro_f1.py
"""

from __future__ import annotations

import numpy as np

from lab.data import examples as ex
from lab.data import quality


def main() -> None:
    _, test = ex.web_split()
    labels = np.array([d.edu for d in test])
    pred = ex.classifier().keep(test)
    kept = quality.f1(labels, pred)
    rejected = quality.f1(~labels, ~pred)
    ref = quality.reference_binary()
    print(
        f"lab: kept class {kept:.2f}, rejected class {rejected:.2f}, average {(kept + rejected) / 2:.2f}"
    )
    print(f"reference: kept class {ref['f1']:.2f}, average over both classes {ref['f1_macro']:.2f}")
    assert rejected > 0.9 and (kept + rejected) / 2 - kept > ref["f1_macro"] - ref["f1"]


if __name__ == "__main__":
    main()
