"""Exercise 06.14: the model's threshold, between leaked names and lost error codes.

Rules and model together, at the thresholds 0.3 to 0.9. A lower threshold catches more of the
names the model is unsure of, the table form above all, and marks more error codes as serial
numbers; a higher one keeps the codes and lets names through. Even at 0.9 one code is lost, so no
threshold alone is safe. The way out is to use the model only for what the rules cannot see: drop
its serial numbers, which the pattern catches every time, and keep its names, addresses and
numbers. Then no error code is lost at any threshold, and the lowest threshold is the best one.
It still does not reach the 2,995 clean batches in a row, without a single leak, that 99.9 percent
needs.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex14_threshold.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.gateway import examples as gx
from lab.gateway import ner
from lab.gateway.batches import check
from lab.gateway.pii import RULES, Detector

THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
NO_SERIAL = tuple(k for k in ner.KIND_OF.values() if k != "SERIAL")


def measure(threshold: float, kinds: tuple[str, ...] = ()) -> tuple[int, int]:
    """Clean batches and error codes lost, rules and model together."""
    clean = lost = 0
    for i, b in enumerate(gx.batches()):
        spans = Detector(RULES).find(b.text, ner.spans(i, threshold, kinds))
        clean += check(b, spans).clean
        for m in gx.ERROR_CODE.finditer(b.text):
            lost += any(s.start < m.end() and m.start() < s.end for s in spans)
    return clean, lost


def main() -> None:
    n, codes = gx.BATCHES, gx.codes_lost("rules")[1]
    rows = {}
    for kinds, label in (((), "all kinds"), (NO_SERIAL, "no serial numbers from the model")):
        print(label)
        for t in THRESHOLDS:
            clean, lost = rows[(label, t)] = measure(t, kinds)
            print(
                f"  threshold {t:.1f}: clean {share(clean, n)}, error codes lost {share(lost, codes)}"
            )
    full = [rows[("all kinds", t)] for t in THRESHOLDS]
    assert [c for c, _ in full] == sorted((c for c, _ in full), reverse=True), "lower: more clean"
    assert all(lost > 0 for _, lost in full), "every threshold loses error codes"
    best = rows[("no serial numbers from the model", THRESHOLDS[0])]
    assert all(rows[("no serial numbers from the model", t)][1] == 0 for t in THRESHOLDS)
    assert best[0] == max(rows[("no serial numbers from the model", t)][0] for t in THRESHOLDS)
    print(
        f"deploy: threshold {THRESHOLDS[0]} without the model's serial numbers, {best[0]} of {n} clean"
    )
    assert best[0] < 2995, "fewer clean batches than the 2,995 in a row of 99.9 percent"


if __name__ == "__main__":
    main()
