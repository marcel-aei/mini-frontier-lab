"""Interview exercise 08 (without AI): the data of a small model, by hand.

The questions, as in the chapter README:

1. Learn three BPE merges by hand on the string "aaabdaaabac" (one chunk, ties to the smaller
   pair of byte values), and write the string in the resulting tokens.
2. MinHash with 112 hash functions, split as 14 bands of 8 rows: the chance that two pages of
   Jaccard similarity 0.8, and two of 0.5, become candidates. Which split of 112 into bands and
   rows puts the middle of the S-curve closest to 0.8?
3. A model of 560 million parameters is trained on 20 tokens per parameter. The quality filter
   keeps 9 percent of the pages, deduplication removes a further 30 percent of what is left,
   and the tokenizer reads 4.4 bytes per token. How many tokens of raw web text, and how many
   bytes of kept text, does the run need?
4. A redactor is checked on 500 names of real batches and misses none. What recall can be
   claimed with 95 percent confidence? How many names without a miss would 99.9 percent need?
5. A test question has ten words, and the contamination check indexes 13-grams. What does the
   check find if the question is in the training data verbatim, and what is the fix?

Reference solution for comparing afterwards; it checks its own numbers.

    uv run python act-2-a-model-of-our-own/08-data/solutions/interview_data_pipeline.py
"""

from __future__ import annotations

import math

from lab.data import bpe, dedup


def main() -> None:
    # 1. aa occurs four times -> Z; then Za and ab twice each, ab is the smaller pair -> Y;
    #    then ZY twice -> X. "aaabdaaabac" becomes X d X a c: five tokens.
    tok = bpe.train_naive("aaabdaaabac", 259)
    merges = [tok.vocab[256 + i].decode() for i in range(3)]
    pieces = tok.pieces("aaabdaaabac")
    print("1. merges", merges, "->", pieces)
    assert merges == ["aa", "ab", "aaab"] and pieces == ["aaab", "d", "aaab", "a", "c"]

    # 2. 1 - (1 - s^8)^14: 0.92 at 0.8, 0.05 at 0.5. Middle of the curve per split:
    p8, p5 = dedup.collision_probability(0.8), dedup.collision_probability(0.5)
    print(f"2. P(candidate) at 0.8: {p8:.2f}, at 0.5: {p5:.3f}")
    assert round(float(p8), 2) == 0.92 and round(float(p5), 2) == 0.05
    splits = [(b, 112 // b) for b in (2, 4, 7, 8, 14, 16, 28, 56) if 112 % b == 0]
    middle = {}
    for b, r in splits:
        lo, hi = 0.0, 1.0
        for _ in range(50):  # bisection on 1 - (1 - s^r)^b = 1/2
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if dedup.collision_probability(mid, b, r) < 0.5 else (lo, mid)
        middle[(b, r)] = lo
    best = min(middle, key=lambda k: abs(middle[k] - 0.8))
    print("   middle of the S-curve:", {f"{b}x{r}": round(s, 2) for (b, r), s in middle.items()})
    print(f"   closest to 0.8: {best[0]} bands of {best[1]} rows ({middle[best]:.2f})")
    assert best == (8, 14)

    # 3. 560e6 * 20 = 11.2e9 tokens kept; raw = kept / (0.09 * 0.7) = 178e9 tokens;
    #    kept text = 11.2e9 * 4.4 bytes = 49 GB.
    kept = 560e6 * 20
    raw = kept / (0.09 * 0.7)
    print(
        f"3. {kept:.3g} tokens kept, {raw:.3g} raw tokens, {kept * 4.4 / 1e9:.0f} GB of kept text"
    )
    assert round(raw / 1e9) == 178 and round(kept * 4.4 / 1e9) == 49

    # 4. No miss in n at recall R has chance R^n; R^500 = 0.05 gives R = 0.05^(1/500) = 0.994.
    #    99.9 percent needs ln 0.05 / ln 0.999 = 2,995 names.
    r = 0.05 ** (1 / 500)
    n = math.ceil(math.log(0.05) / math.log(0.999))
    print(f"4. recall at least {r:.3f}; 99.9 percent needs {n} names without a miss")
    assert round(r, 3) == 0.994 and n == 2995

    # 5. Ten words have no 13-gram: the check finds nothing. Fix: index short items whole
    #    (all ten words as one gram, and cut training text into 10-grams too), as Index(short=True).
    print("5. nothing; index items shorter than n whole")


if __name__ == "__main__":
    main()
