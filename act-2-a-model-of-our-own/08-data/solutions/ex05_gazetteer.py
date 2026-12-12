"""Exercise 08.5: a list that knows every name of the generator, on names it does not know.

First prediction: with all 40 first names and all 30 last names in the list, every name the
generator writes is known, so the recall on its batches should be complete. Measured: 754 of
754.

Second prediction: the same list on batches whose names come from other lists
(``pii.OTHER_FIRST``, ``pii.OTHER_LAST``). Only the rule that needs no list still works, the
name after "Mr" or "Ms"; every other form depends on the list. Measured: 148 of 754, exactly
the names written "Mr Last" or "Ms Last", and not one of the others.

A list measured on the names it was built from measures itself. The recall that matters is the
one on names the list has never seen, and it is what the rules without a list can do.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex05_gazetteer.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.data import pii
from lab.gateway import batches  # where the detector and its list live (chapter 06)


def main() -> None:
    known = [pii.make_batch(s) for s in range(100)]
    other = [pii.make_batch(s, names=(pii.OTHER_FIRST, pii.OTHER_LAST)) for s in range(100)]
    original = batches.GAZETTEER
    batches.GAZETTEER = frozenset(pii.FIRST + pii.LAST)
    try:
        on_known = pii.recall_by_kind(known)["name"]
        on_other = pii.recall_by_kind(other)["name"]
        forms = pii.name_recall_by_form(other)
    finally:
        batches.GAZETTEER = original
    print("every generator name in the list, generator's names:", share(*on_known))
    print("the same list, other names:", share(*on_other))
    print({k: share(*v) for k, v in forms.items()})
    assert on_known[0] == on_known[1]
    assert on_other[0] == forms["Mr/Ms Last"][0] == forms["Mr/Ms Last"][1]


if __name__ == "__main__":
    main()
