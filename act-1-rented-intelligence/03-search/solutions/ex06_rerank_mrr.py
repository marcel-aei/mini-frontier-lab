"""Solution to exercise 03.6: mean reciprocal rank before and after reranking.

The reciprocal rank of a question is one over the position of its answering chunk in the list,
or zero if the chunk is not among the candidates. Its mean rewards a chunk in first place most;
recall@10 cannot tell first from tenth. The rankings are those of the lesson: the hybrid search
over contextual chunks and the recorded listwise reranking of its top 20. No new API call.

    uv run python act-1-rented-intelligence/03-search/solutions/ex06_rerank_mrr.py
"""

from __future__ import annotations

from collections import defaultdict

from lab.search import examples as ex


def rank_of(question, ranking) -> int | None:
    for position, chunk in enumerate(ranking[: ex.RERANK_DEPTH], 1):
        if chunk == question.gold[-1]:
            return position
    return None


def main() -> None:
    questions = ex.questions()
    before, (after, _) = ex.rank_hybrid("context"), ex.reranked()
    rr = defaultdict(lambda: [0.0, 0.0, 0])  # kind -> [sum before, sum after, n]
    down = up = 0
    for q, b, a in zip(questions, before, after, strict=True):
        rb, ra = rank_of(q, b), rank_of(q, a)
        for kind in (q.kind, "all"):
            rr[kind][0] += 1 / rb if rb else 0.0
            rr[kind][1] += 1 / ra if ra else 0.0
            rr[kind][2] += 1
        if rb and ra:
            down += ra > rb
            up += ra < rb
    print(f"{'kind':<12}{'MRR before':>11}{'after':>8}   n")
    for kind, (sb, sa, n) in rr.items():
        print(f"{kind:<12}{sb / n:>11.3f}{sa / n:>8.3f}{n:>5}")
    print(f"moved up {up}, moved down {down} of {len(questions)} questions")
    total = rr["all"]
    assert total[1] > total[0], "reranking should raise the mean reciprocal rank"
    assert up > down


if __name__ == "__main__":
    main()
