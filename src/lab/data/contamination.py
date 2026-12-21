"""Contamination: does the training text contain the tests the lab measures with?

A test whose text was in the training data measures memory, not ability. The check is an index
of the word n-grams of every test item; a training document that shares n-grams with an item
is flagged, and an item is contaminated when a large share of its n-grams occur in the training
text. GPT-3 used 13-grams; shorter n-grams catch more but also flag ordinary phrases.

The tests of the course: the customer's held-out documents (the measurement of chapter 07 and
lesson 08.10), the agent suite of chapter 05 (each task's request and the tickets' messages), and
the retrieval questions of chapter 03.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections import defaultdict
from dataclasses import dataclass

from lab.customer import make_customer
from lab.data.dedup import normalize
from lab.data.web import CUSTOMER_SEED


@dataclass(frozen=True)
class TestItem:
    id: str
    suite: str  # documents | agent | questions
    text: str


def test_items(seed: int = CUSTOMER_SEED) -> list[TestItem]:
    """Every test text of the course for the customer with this seed."""
    raise NotImplementedError


def ngrams(text: str, n: int) -> set[int]:
    """The word n-grams as 64-bit hashes: with 32 bits, millions of training n-grams against
    a hundred thousand test n-grams would collide by chance."""
    raise NotImplementedError


class Index:
    """The n-grams of the test items, and which items each belongs to. An item shorter than
    ``n`` words cannot share an n-gram with anything; with ``short=True`` its whole text
    becomes its one gram, and training text is cut into grams of that length too."""

    def __init__(self, items: list[TestItem], n: int = 13, short: bool = True):
        raise NotImplementedError

    def _grams(self, text: str) -> set[int]:
        raise NotImplementedError

    def hits(self, text: str) -> dict[int, int]:
        """Item index -> how many of its grams occur in ``text``."""
        raise NotImplementedError

    def flagged(self, text: str) -> bool:
        """Does the document share at least one gram with any test item?"""
        raise NotImplementedError

    def coverage(self, corpus: list[str]) -> list[float]:
        """For each item, the share of its grams that occur anywhere in the corpus."""
        raise NotImplementedError


# --- planted test data -----------------------------------------------------------------------

SYNONYMS = {
    "unit": "device", "error": "fault", "customer": "client", "check": "verify",
    "replace": "swap", "within": "inside", "days": "day period", "must": "has to",
    "please": "kindly", "shows": "displays", "the": "this", "is": "remains",
    "and": "as well as", "for": "regarding", "if": "when", "with": "using",
}  # fmt: skip


def reword(text: str, seed: int) -> str:
    """A paraphrase by rules: common words swapped for synonyms and the sentences of each
    paragraph shuffled. A model would reword more freely; this is the easy case for a check."""
    raise NotImplementedError


def change_numbers(text: str, seed: int) -> str:
    """The same text with every digit replaced: the template kept, the facts changed."""
    raise NotImplementedError


def fragment(text: str, seed: int, words: int = 30) -> str:
    """A run of ``words`` consecutive words from the text."""
    raise NotImplementedError


PLANTS = {
    "verbatim": lambda t, s: t,
    "fragment": fragment,
    "numbers changed": change_numbers,
    "reworded": reword,
}


def plant(web: list[str], item: TestItem, how: str, seed: int) -> str:
    """A web page with the test item, transformed by ``how``, pasted into its middle."""
    raise NotImplementedError
