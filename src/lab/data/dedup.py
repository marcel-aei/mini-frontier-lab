"""Deduplication: exact copies by hash, near copies by MinHash and locality-sensitive hashing.

Two pages are near copies when their sets of word 5-grams overlap strongly: Jaccard similarity
``|A & B| / |A | B|``. Comparing every pair is quadratic. MinHash summarizes each set by the
minimum of ``k`` hash functions; the chance that two sets share one minimum equals their Jaccard
similarity. LSH cuts the ``k`` minima into ``bands`` of ``rows`` and calls two pages candidates
when all rows of at least one band agree, which happens with probability
``1 - (1 - s**rows)**bands``: an S-curve in the similarity ``s``. The defaults are FineWeb's:
5-grams, 14 bands of 8 rows, 112 hash functions.

LSH only proposes candidates. FineWeb removes every candidate cluster without a further check;
here a candidate is removed only if its exact Jaccard similarity to a kept document reaches
``THRESHOLD``, so that every removed document is a near copy of one that stays, not a link in a
chain of candidates.
"""

from __future__ import annotations

import hashlib
import re
import zlib
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

NGRAM = 5
BANDS = 14
ROWS = 8
THRESHOLD = 0.75  # the similarity FineWeb aims at with 14 x 8; verified here, not assumed
WORDS = re.compile(r"\w+")
DIGIT = re.compile(r"\d")


def normalize(text: str, numbers: bool = False) -> list[str]:
    """Lowercase words without punctuation: what the comparison sees. With ``numbers=True``
    every digit becomes 0, as in FineWeb's normalization (datatrove's ``norm_numbers``)."""
    raise NotImplementedError


def exact_key(text: str) -> str:
    """A hash of the normalized text: equal for copies that differ only in case, spacing and
    punctuation."""
    raise NotImplementedError


def shingles(text: str, n: int = NGRAM, numbers: bool = False) -> set[int]:
    """The set of word n-grams, each as a 32-bit hash."""
    raise NotImplementedError


def jaccard(a: set[int], b: set[int]) -> float:
    raise NotImplementedError


def collision_probability(s, bands: int = BANDS, rows: int = ROWS):
    """The chance that LSH makes two pages of Jaccard similarity ``s`` candidates."""
    raise NotImplementedError


@dataclass(frozen=True)
class MinHasher:
    """``bands * rows`` hash functions, from a seed."""

    bands: int = BANDS
    rows: int = ROWS
    seed: int = 1

    @property
    def k(self) -> int:
        raise NotImplementedError

    def signature(self, items: set[int]) -> np.ndarray:
        """The minimum of each hash function over the set. Hash function ``i`` is splitmix64
        of ``x + i * golden``: a well-mixed 64-bit permutation per function. (FineWeb uses
        ``(a x + b) mod p`` with a Mersenne prime, which needs 128-bit products to be exact.)"""
        raise NotImplementedError

    def candidates(self, signatures: list[np.ndarray]) -> set[tuple[int, int]]:
        """Pairs of indices that agree on every row of at least one band."""
        raise NotImplementedError


def clusters(n: int, pairs: set[tuple[int, int]]) -> list[int]:
    """Union-find over the candidate pairs: one cluster id per document."""
    raise NotImplementedError


def keep_one(
    texts: list[str],
    hasher: MinHasher | None = None,
    threshold: float | None = THRESHOLD,
    numbers: bool = False,
) -> list[int]:
    """Indices of the documents to keep, in order. A document is dropped if LSH pairs it with an
    earlier kept one whose exact Jaccard similarity is at least ``threshold``. With
    ``threshold=None`` every candidate cluster keeps only its first document, as FineWeb does."""
    raise NotImplementedError


def mutate(text: str, s: float, seed: int) -> str:
    """A near copy of ``text`` whose 5-gram Jaccard similarity to it is at most ``s`` and as
    close to it as replacing whole words allows: words at random positions are replaced by
    new ones, as many as needed (found by bisection)."""
    raise NotImplementedError
