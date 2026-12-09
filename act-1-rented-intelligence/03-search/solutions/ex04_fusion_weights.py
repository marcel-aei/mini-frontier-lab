"""Solution to exercise 03.4: vary the constant of reciprocal rank fusion and the weights.

RRF gives a chunk ``w / (k + rank)`` from every ranking. A small ``k`` makes the first places
dominate: the fusion then follows whichever ranking is most sure. A large ``k`` flattens the
curve, and a chunk that both rankings place in the middle beats one that only one ranking places
first. Counting the dense ranking twice (weight 2) moves the fusion towards the embeddings.

The rankings are those of the lesson (BM25 and OpenAI embeddings, 50 candidates each, plain and
titled chunks). Measurements on the 220 test questions; no new API call.

    uv run python act-1-rented-intelligence/03-search/solutions/ex04_fusion_weights.py
"""

from __future__ import annotations

from collections.abc import Sequence

from lab.core.stats import share, wilson
from lab.search import examples as ex
from lab.search.metrics import by_kind, recall_at_k

KS = (1, 10, 60, 200)
KINDS = ("code", "symptom", "scoped", "paraphrase", "bulletin")


def weighted_rrf(
    rankings: Sequence[Sequence[str]], weights: Sequence[float], k: int = 60
) -> list[str]:
    scores: dict[str, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0.0) + w / (k + rank)
    return sorted(scores, key=lambda item: -scores[item])


def main() -> None:
    questions = ex.questions()
    for variant in ("plain", "titled"):
        lexical, dense = ex.rank_bm25(variant), ex.rank_dense("openai", variant)
        settings = {f"k={k}": (k, (1, 1)) for k in KS} | {"k=60, dense x2": (60, (1, 2))}
        print(f"\n{variant} chunks, recall@10" + "".join(f"{kind:>11}" for kind in KINDS))
        results = {}
        for name, (k, weights) in settings.items():
            fused = [weighted_rrf(pair, weights, k) for pair in zip(lexical, dense, strict=True)]
            total, kinds = recall_at_k(questions, fused), by_kind(questions, fused)
            results[name] = total
            cells = "".join(f"{kinds[kind][0]:>6} of {kinds[kind][1]:<2}" for kind in KINDS)
            print(f"  {name:<15}{share(*total):<22}{cells}")
        lows = {name: wilson(*t)[0] for name, t in results.items()}
        highs = {name: wilson(*t)[1] for name, t in results.items()}
        best = max(results, key=lambda name: results[name][0])
        worst = min(results, key=lambda name: results[name][0])
        separated = lows[best] > highs[worst]
        print(f"  best {best}, worst {worst}; intervals separated: {separated}")
        # weight (1, 1) with k = 60 is exactly the fusion of the lesson
        same = [weighted_rrf(p, (1, 1))[: ex.DEPTH] for p in zip(lexical, dense, strict=True)]
        assert recall_at_k(questions, same) == recall_at_k(questions, ex.rank_hybrid(variant))


if __name__ == "__main__":
    main()
