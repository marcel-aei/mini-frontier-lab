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
        raise NotImplementedError("__init__: not written yet")

    def scores(self, query: str) -> np.ndarray:
        """The BM25 score of every document for ``query``."""
        raise NotImplementedError("scores: The BM25 score of every document for ``query``")

    def rank(self, query: str, k: int = 10) -> list[str]:
        raise NotImplementedError("rank: not written yet")
