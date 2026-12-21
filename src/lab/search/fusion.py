"""Reciprocal rank fusion: combine rankings by rank, not by score.

BM25 scores and cosine similarities live on different scales, so adding them needs tuning.
RRF only looks at positions: a chunk gets ``1 / (k + rank)`` from every ranking it appears in.
``k = 60`` is the value of the original paper and rarely needs changing.
"""

from __future__ import annotations

from collections.abc import Sequence


def rrf(rankings: Sequence[Sequence[str]], k: int = 60, top: int | None = None) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    fused = sorted(scores, key=lambda item: -scores[item])  # stable: ties keep first appearance
    return fused[:top] if top else fused
