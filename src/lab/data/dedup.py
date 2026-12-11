"""Deduplication: exact copies by hash, near copies by MinHash and locality-sensitive hashing.

Two pages are near copies when their sets of word 5-grams overlap strongly: Jaccard similarity
``|A & B| / |A | B|``. Comparing every pair is quadratic. MinHash summarizes each set by the
minimum of ``k`` hash functions; the chance that two sets share one minimum equals their Jaccard
similarity. LSH cuts the ``k`` minima into ``bands`` of ``rows`` and calls two pages candidates
when all rows of at least one band agree, which happens with probability
``1 - (1 - s**rows)**bands``: an S-curve in the similarity ``s``. The defaults are FineWeb's:
5-grams, 14 bands of 8 rows, 112 hash functions.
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
WORDS = re.compile(r"\w+")


def normalize(text: str) -> list[str]:
    """Lowercase words without punctuation: what the comparison sees."""
    return WORDS.findall(text.lower())


def exact_key(text: str) -> str:
    """A hash of the normalized text: equal for copies that differ only in case, spacing and
    punctuation."""
    return hashlib.sha1(" ".join(normalize(text)).encode("utf-8")).hexdigest()


def shingles(text: str, n: int = NGRAM) -> set[int]:
    """The set of word n-grams, each as a 32-bit hash."""
    w = normalize(text)
    if len(w) < n:
        return {zlib.crc32(" ".join(w).encode("utf-8"))}
    return {zlib.crc32(" ".join(w[i : i + n]).encode("utf-8")) for i in range(len(w) - n + 1)}


def jaccard(a: set[int], b: set[int]) -> float:
    return len(a & b) / max(1, len(a | b))


def collision_probability(s, bands: int = BANDS, rows: int = ROWS):
    """The chance that LSH makes two pages of Jaccard similarity ``s`` candidates."""
    return 1 - (1 - np.asarray(s, dtype=float) ** rows) ** bands


@dataclass(frozen=True)
class MinHasher:
    """``bands * rows`` hash functions, from a seed."""

    bands: int = BANDS
    rows: int = ROWS
    seed: int = 1

    @property
    def k(self) -> int:
        return self.bands * self.rows

    def signature(self, items: set[int]) -> np.ndarray:
        """The minimum of each hash function over the set. Hash function ``i`` is splitmix64
        of ``x + i * golden``: a well-mixed 64-bit permutation per function. (FineWeb uses
        ``(a x + b) mod p`` with a Mersenne prime, which needs 128-bit products to be exact.)"""
        x = np.fromiter(items, dtype=np.uint64, count=len(items))[:, None]
        i = np.arange(self.seed * self.k, (self.seed + 1) * self.k, dtype=np.uint64)
        with np.errstate(over="ignore"):
            z = x + i * np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            z = z ^ (z >> np.uint64(31))
        return z.min(axis=0)

    def candidates(self, signatures: list[np.ndarray]) -> set[tuple[int, int]]:
        """Pairs of indices that agree on every row of at least one band."""
        pairs: set[tuple[int, int]] = set()
        for band in range(self.bands):
            buckets: dict[bytes, list[int]] = defaultdict(list)
            for i, sig in enumerate(signatures):
                buckets[sig[band * self.rows : (band + 1) * self.rows].tobytes()].append(i)
            for members in buckets.values():
                for x in range(len(members)):
                    for y in range(x + 1, len(members)):
                        pairs.add((members[x], members[y]))
        return pairs


def clusters(n: int, pairs: set[tuple[int, int]]) -> list[int]:
    """Union-find over the candidate pairs: one cluster id per document."""
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    return [find(i) for i in range(n)]


def keep_one(texts: list[str], hasher: MinHasher | None = None) -> list[int]:
    """Indices of the documents to keep: the first of every near-duplicate cluster."""
    hasher = hasher or MinHasher()
    sigs = [hasher.signature(shingles(t)) for t in texts]
    roots = clusters(len(texts), hasher.candidates(sigs))
    return [i for i, r in enumerate(roots) if r == i]


def mutate(text: str, s: float, seed: int) -> str:
    """A near copy of ``text`` whose 5-gram Jaccard similarity to it is at most ``s`` and as
    close to it as replacing whole words allows: words at random positions are replaced by
    new ones, as many as needed (found by bisection)."""
    words = text.split()
    order = np.random.default_rng(seed).permutation(len(words))
    base = shingles(text)

    def replaced(m: int) -> str:
        out = list(words)
        for i in order[:m]:
            out[i] = f"x{seed}r{i}"
        return " ".join(out)

    lo, hi = 0, len(words)
    while lo < hi:
        mid = (lo + hi) // 2
        if jaccard(base, shingles(replaced(mid))) > s:
            lo = mid + 1
        else:
            hi = mid
    return replaced(lo)
