"""Solution to exercise 03.3: how many dimensions an embedding needs.

Both providers' models are trained so that the first dimensions of a vector carry the most
(Matryoshka representation learning). OpenAI's vectors were recorded with 256 dimensions;
Gemini's came back with all 3,072, although the request asked for 256. Cutting the recorded
vectors and normalizing them again shows how much recall each cut costs, without a new API call.
Recall@10 on the plain chunks, 220 test questions.

    uv run python act-1-rented-intelligence/03-search/solutions/ex03_dimensions.py
"""

from __future__ import annotations

import numpy as np

from lab.core.stats import share, wilson
from lab.search import examples as ex
from lab.search.dense import DenseIndex
from lab.search.metrics import recall_at_k

CUTS = (256, 128, 64, 32)


def cut(vectors: np.ndarray, d: int) -> np.ndarray:
    v = vectors[:, :d]
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main() -> None:
    questions = ex.questions()
    for p in ex.EMBED_PROVIDERS:
        chunks, queries = ex.embeddings(p, "plain").vectors, ex.embeddings(p, "queries").vectors
        full = chunks.shape[1]
        dims = sorted({full, *CUTS}, reverse=True)
        found = {}
        for d in dims:
            index = DenseIndex(ex.chunk_ids(), cut(chunks, d))
            rankings = index.rank_vectors(cut(queries, d), ex.K)
            found[d] = recall_at_k(questions, rankings)
            print(f"{p:<8}{d:>4} dimensions  {share(*found[d])}")
        low_full = wilson(*found[full])[0]
        holding = [d for d in dims if wilson(*found[d])[1] >= low_full]
        print(f"{p:<8}within the interval of all {full} down to {min(holding)} dimensions")
        assert found[32][0] < found[full][0], "32 dimensions should cost recall"
        assert 128 in holding


if __name__ == "__main__":
    main()
