"""Exercise 08.5: a list that knows every first name.

With all 40 first names known, every "First Last" and "Last, First" is caught by the rule that
redacts a known first name and the capitalized word next to it, and every first name alone is
caught too. What is left are the names written "Mr Last" or "Ms Last", which the title already
caught. So the prediction is close to 100 percent, and the measurement confirms it.

The lesson is not that the list should be longer. The generator draws from 40 first names, so
a list of 40 covers it completely; real customers' names are an open set, and the same
measurement on real batches is what would show how far a list gets.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex05_gazetteer.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.data import pii


def main() -> None:
    batches = [pii.make_batch(s) for s in range(100)]
    before = pii.recall_by_kind(batches)["name"]
    original = pii.GAZETTEER
    pii.GAZETTEER = frozenset(pii.FIRST) | original
    try:
        after = pii.recall_by_kind(batches)["name"]
        forms = pii.name_recall_by_form(batches)
    finally:
        pii.GAZETTEER = original
    print("names, list as shipped:", share(*before))
    print("names, every first name known:", share(*after))
    print({k: share(*v) for k, v in forms.items()})
    assert after[0] / after[1] > 0.99 > before[0] / before[1]


if __name__ == "__main__":
    main()
