"""Dense retrieval: nearest neighbours by cosine similarity, computed exactly.

A few hundred chunks need no index structure: one matrix product scores every chunk. At
millions of chunks an approximate index (HNSW, IVF, ScaNN) trades a little recall for speed;
that trade is measured, never assumed (see ``ATLAS.md``).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


class DenseIndex:
    def __init__(self, ids: Sequence[str], vectors: np.ndarray):
        raise NotImplementedError("__init__: not written yet")

    def rank_vectors(self, queries: np.ndarray, k: int = 10) -> list[list[str]]:
        """Top ``k`` chunk ids for each row of ``queries``."""
        raise NotImplementedError("rank_vectors: Top ``k`` chunk ids for each row of ``queries``")
