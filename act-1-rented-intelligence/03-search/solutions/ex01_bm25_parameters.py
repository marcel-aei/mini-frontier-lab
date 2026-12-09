"""Solution to exercise 03.1: sweep the BM25 parameters k1 and b.

``k1`` sets how fast repeated terms saturate: small values count a term once, large values let
the tenth occurrence still add. ``b`` sets how strongly a long chunk is penalized for its length:
0 not at all, 1 fully. The sweep runs over plain and titled chunks and prints recall@10 per kind.

What the sweep shows. On plain chunks the grid moves recall by a few questions, inside the
intervals: a symptom question shares no rare word with its chunk, so no weighting finds it. On
titled chunks ``b`` decides the symptom questions (about 23 of 50 with b = 0.75, about 45 with
b = 0). The reason is the title: the product's name, the rarest words of a symptom question, now
occurs in every section of the product's manual and in its bulletins. Those sections tie on the
name, and what is left to decide between them is length. Error sections are long (about 42 words)
and bulletin and specification sections short (about 24), so length normalization pushes the
answering error section below the short sections of the same product. With b = 0 the few words
the symptom shares with the error text decide again. ``k1`` barely matters, because a term rarely
occurs twice in a section of 20 to 50 words.

The lesson for practice: a document title prepended to every chunk makes length normalization
matter, because it creates many chunks that match equally well on the title.

    uv run python act-1-rented-intelligence/03-search/solutions/ex01_bm25_parameters.py
"""

from __future__ import annotations

import numpy as np

from lab.core.stats import share
from lab.search import examples as ex
from lab.search.bm25 import BM25
from lab.search.metrics import by_kind, recall_at_k

K1 = (0.5, 1.2, 2.0)
B = (0.0, 0.75, 1.0)
KINDS = ("code", "symptom", "scoped", "paraphrase", "bulletin")


def sweep(variant: str) -> dict[tuple[float, float], list]:
    questions = ex.questions()
    out = {}
    for k1 in K1:
        for b in B:
            index = BM25(ex.chunk_ids(), ex.chunk_texts(variant), k1=k1, b=b)
            rankings = [index.rank(q.text, ex.K) for q in questions]
            out[k1, b] = [recall_at_k(questions, rankings), by_kind(questions, rankings)]
    return out


def main() -> None:
    lengths = np.array([len(t.split()) for t in ex.chunk_texts("plain")])
    print(f"chunk length in words: mean {lengths.mean():.0f}, std {lengths.std():.0f}")
    print("relative length, 5th to 95th percentile:", end=" ")
    print(" to ".join(f"{p / lengths.mean():.2f}" for p in np.percentile(lengths, [5, 95])))
    for variant in ("plain", "titled"):
        results = sweep(variant)
        print(f"\n{variant} chunks, recall@10")
        print(f"{'k1':>4} {'b':>5}  {'all':<22}" + "".join(f"{k:>11}" for k in KINDS))
        for (k1, b), (total, kinds) in results.items():
            cells = "".join(f"{kinds[k][0]:>5} of {kinds[k][1]:<3}" for k in KINDS)
            print(f"{k1:>4} {b:>5}  {share(*total):<22}{cells}")
        found = [total[0] for total, _ in results.values()]
        n = next(iter(results.values()))[0][1]
        print(f"range over the grid: {min(found)} to {max(found)} of {n}")
        # Every code question is found with any setting: the code is one rare token.
        assert all(kinds["code"][0] >= 0.9 * kinds["code"][1] for _, kinds in results.values())
        if variant == "titled":
            gap = results[1.2, 0.0][1]["symptom"][0] - results[1.2, 0.75][1]["symptom"][0]
            print(f"symptoms, b = 0 against b = 0.75 at k1 = 1.2: {gap:+d} questions")
            assert gap >= 10


if __name__ == "__main__":
    main()
