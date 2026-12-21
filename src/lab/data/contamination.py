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
    from lab.evals import make_env_tasks

    customer = make_customer(seed)
    items = [TestItem(f"doc:{d.id}", "documents", d.text) for d in customer.documents]
    for task in make_env_tasks(customer):
        text = task.prompt + "\n" + "\n".join(t.message for t in task.tickets)
        items.append(TestItem(f"agent:{task.id}", "agent", text))
    items += [TestItem(f"q:{q.id}", "questions", q.text) for q in customer.questions()]
    return items


def ngrams(text: str, n: int) -> set[int]:
    """The word n-grams as 64-bit hashes: with 32 bits, millions of training n-grams against
    a hundred thousand test n-grams would collide by chance."""
    w = normalize(text)
    return {
        int.from_bytes(hashlib.blake2b(" ".join(w[i : i + n]).encode(), digest_size=8).digest())
        for i in range(len(w) - n + 1)
    }


class Index:
    """The n-grams of the test items, and which items each belongs to. An item shorter than
    ``n`` words cannot share an n-gram with anything; with ``short=True`` its whole text
    becomes its one gram, and training text is cut into grams of that length too."""

    def __init__(self, items: list[TestItem], n: int = 13, short: bool = True):
        self.n = n
        self.items = items
        self.grams = []
        self.lengths = {n}
        for it in items:
            k = len(normalize(it.text))
            if short and 0 < k < n:
                self.lengths.add(k)
                self.grams.append(ngrams(it.text, k))
            else:
                self.grams.append(ngrams(it.text, n))
        self.owner: dict[int, list[int]] = defaultdict(list)
        for i, g in enumerate(self.grams):
            for h in g:
                self.owner[h].append(i)

    def _grams(self, text: str) -> set[int]:
        out: set[int] = set()
        for k in self.lengths:
            out |= ngrams(text, k)
        return out

    def hits(self, text: str) -> dict[int, int]:
        """Item index -> how many of its grams occur in ``text``."""
        out: dict[int, int] = defaultdict(int)
        for h in self._grams(text):
            for i in self.owner.get(h, ()):
                out[i] += 1
        return dict(out)

    def flagged(self, text: str) -> bool:
        """Does the document share at least one gram with any test item?"""
        return any(h in self.owner for h in self._grams(text))

    def coverage(self, corpus: list[str]) -> list[float]:
        """For each item, the share of its grams that occur anywhere in the corpus."""
        seen: set[int] = set()
        for text in corpus:
            seen |= {h for h in self._grams(text) if h in self.owner}
        return [len(g & seen) / max(1, len(g)) for g in self.grams]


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
    rng = random.Random(seed)
    out = []
    for para in text.split("\n"):
        sentences = re.split(r"(?<=[.!?]) ", para)
        rng.shuffle(sentences)
        words = " ".join(sentences).split(" ")
        out.append(" ".join(SYNONYMS.get(w.lower(), w) for w in words))
    return "\n".join(out)


def change_numbers(text: str, seed: int) -> str:
    """The same text with every digit replaced: the template kept, the facts changed."""
    rng = random.Random(seed)
    return re.sub(r"\d", lambda m: str(rng.randrange(10)), text)


def fragment(text: str, seed: int, words: int = 30) -> str:
    """A run of ``words`` consecutive words from the text."""
    w = text.split()
    start = random.Random(seed).randrange(max(1, len(w) - words))
    return " ".join(w[start : start + words])


PLANTS = {
    "verbatim": lambda t, s: t,
    "fragment": fragment,
    "numbers changed": change_numbers,
    "reworded": reword,
}


def plant(web: list[str], item: TestItem, how: str, seed: int) -> str:
    """A web page with the test item, transformed by ``how``, pasted into its middle."""
    page = web[seed % len(web)]
    cut = len(page) // 2
    return page[:cut] + "\n" + PLANTS[how](item.text, seed) + "\n" + page[cut:]
