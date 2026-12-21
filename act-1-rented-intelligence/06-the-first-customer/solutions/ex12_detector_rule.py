"""Exercise 06.12: two rules for the places where the partners write names, measured on the same batches.

Every name the detector misses stands in one of two places: at the start of a numbered request in
the table form ("Okonkwo, Rosa - "), or after a label ("Customer: ", "The end customer, "), with a
first name that is not on the list. Two rules for those places, regular expressions whose group 1
is the name, close almost all of them, and the rule ``repeat`` then also finds the first names
alone further on. What is left: surnames of two words that start in lower case ("de Vries,
Joaquim"). Even this detector, fitted to the four styles the partners write today, stays below the
2,995 clean batches in a row, without a single leak, that 99.9 percent needs; a fifth style would
undo the two rules.

From the recall per piece r, a batch with m pieces is clean with probability r^m, so 99.9 percent
allows at most log(0.999) / log(r) pieces per batch.

    uv run python act-1-rented-intelligence/06-the-first-customer/solutions/ex12_detector_rule.py
"""

from __future__ import annotations

import math

from lab.core.stats import share
from lab.gateway import examples as gx
from lab.gateway.batches import check
from lab.gateway.pii import RULES, Detector

TABLE = r"(?m)^\d+\. ([A-Z][\w' ]+?, [A-Z][a-z]+) - "  # "1. Okonkwo, Rosa - "
LABEL = r"(?:Customer: |The end customer, )([A-Z][a-z]+ [A-Za-z][\w' ]+?), "  # "Customer: Goran Szabo, "


def measure(detector: Detector) -> tuple[int, int, float]:
    """Clean batches, batches, recall per piece of personal data."""
    results = [check(b, detector.find(b.text)) for b in gx.batches()]
    pieces = sum(len(r.batch.spans) for r in results)
    missed = sum(len(r.missed) for r in results)
    return sum(r.clean for r in results), len(results), 1 - missed / pieces


def main() -> None:
    before = measure(Detector(RULES))
    after = measure(Detector(RULES, extra=(TABLE, LABEL)))
    for name, (k, n, r) in (("all rules", before), ("+ two rules", after)):
        print(f"{name:<12} clean batches {share(k, n)}, recall per piece {r:.5f}")
    assert after[0] > 3 * before[0], "the two rules should make most batches clean"
    assert after[0] < 2995, "fewer clean batches than the 2,995 in a row of 99.9 percent"
    r, m = after[2], gx.pieces_per_batch()
    most = math.log(0.999) / math.log(r)
    print(f"r^m = {r:.5f}^{m:.1f} = {r**m:.3f} (a calculation); at r = {r:.5f} a batch may carry")
    print(f"at most {most:.1f} pieces for 99.9 percent clean batches")
    assert most < m, "the batches carry more pieces than this recall allows"


if __name__ == "__main__":
    main()
