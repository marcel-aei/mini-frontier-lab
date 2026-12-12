"""BM25: the lexical baseline that every search system is measured against.

A document scores for each query term it contains, weighted by how rare the term is in the
collection (``idf``) and damped so that the tenth occurrence adds less than the first (``k1``)
and long documents do not win by length alone (``b``).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np

from lab.search.text import tokenize


class BM25:
    def __init__(self, ids: Sequence[str], texts: Sequence[str], k1: float = 1.2, b: float = 0.75):
        self.ids, self.k1, self.b = list(ids), k1, b
        docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(d.values()) for d in docs], dtype=float)
        self.avg_length = float(self.lengths.mean())
        df = Counter(term for d in docs for term in d)
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, d in enumerate(docs):
            for term, tf in d.items():
                self.postings.setdefault(term, []).append((i, tf))

    def scores(self, query: str) -> np.ndarray:
        """The BM25 score of every document for ``query``."""
        out = np.zeros(len(self.ids))
        norm = self.k1 * (1 - self.b + self.b * self.lengths / self.avg_length)
        for term in tokenize(query):
            for i, tf in self.postings.get(term, ()):
                out[i] += self.idf[term] * tf * (self.k1 + 1) / (tf + norm[i])
        return out

    def rank(self, query: str, k: int = 10) -> list[str]:
        s = self.scores(query)
        order = np.lexsort((np.arange(len(s)), -s))  # ties keep index order
        return [self.ids[i] for i in order[:k]]
