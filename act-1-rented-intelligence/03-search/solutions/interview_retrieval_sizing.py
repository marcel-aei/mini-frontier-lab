"""Reference solution to the interview exercise of chapter 03: sizing a retrieval system.

The task: a customer has N = 10 million chunks of about 300 tokens each.

1. How much memory does the vector index take with 1,536 dimensions in float32, and with 256
   dimensions in int8?
2. A brute-force search reads the whole index once per query. At a memory bandwidth of 50 GB/s,
   how long does one query take with each index?
3. What does embedding the corpus cost at 0.02 USD per million tokens?
4. BM25 returns A, B, C, D and the embedding search C, A, E, B. Fuse them with reciprocal rank
   fusion, k = 60. Which three come first?
5. On 50 test questions the answering chunk is found 46 times. Give the 95 percent interval. Can
   the team claim a recall above 85 percent?

The answer by hand. (1) 10^7 x 1,536 x 4 bytes = 61.4 GB; 10^7 x 256 x 1 byte = 2.56 GB, 24 times
less. (2) 61.4 / 50 = 1.23 s and 2.56 / 50 = 0.05 s per query: the large index needs an
approximate index (HNSW, IVF) or many machines, the small one may not. (3) 3 x 10^9 tokens x
0.02 / 10^6 = 60 USD, once; contexts written by a model cost far more. (4) A gets 1/61 + 1/62,
C gets 1/63 + 1/61, B gets 1/62 + 1/64: A, C, B. D and E appear in one ranking only. (5) 92
percent, with a Wilson interval of about 81 to 97 percent. The lower end is below 85 percent, so
the claim needs more questions. All numbers are calculations.

    uv run python act-1-rented-intelligence/03-search/solutions/interview_retrieval_sizing.py
"""

from __future__ import annotations

from lab.core.cost import price_for
from lab.core.stats import share, wilson
from lab.search.fusion import rrf

N, TOKENS = 10_000_000, 300
BANDWIDTH = 50e9  # bytes per second


def main() -> None:
    sizes = {"1536 x float32": N * 1536 * 4, "256 x int8": N * 256 * 1}
    for name, size in sizes.items():
        print(f"{name:<15} index {size / 1e9:6.2f} GB, brute force {size / BANDWIDTH:.3f} s/query")
    assert round(sizes["1536 x float32"] / 1e9, 1) == 61.4
    assert sizes["1536 x float32"] / sizes["256 x int8"] == 24

    price = price_for("text-embedding-3-small").input
    cost = N * TOKENS * price / 1e6
    print(f"embedding the corpus: {cost:.0f} USD at {price} USD per million tokens")
    assert round(cost) == 60

    fused = rrf([list("ABCD"), list("CAEB")], k=60)
    print("fused:", fused)
    assert fused[:3] == ["A", "C", "B"]

    low, high = wilson(46, 50)
    print(f"recall: {share(46, 50)}; above 85 percent for sure: {low > 0.85}")
    assert 0.80 < low < 0.85 and high > 0.96


if __name__ == "__main__":
    main()
