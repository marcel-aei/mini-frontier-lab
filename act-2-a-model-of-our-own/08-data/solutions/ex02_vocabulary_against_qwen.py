"""Exercise 08.2: from which vocabulary size the lab's tokenizer beats Qwen's, per kind of text.

Qwen's vocabulary is sixty times the lab's 4,096 tokens and was learned on far more text. On the
web pages it wins at every size the lab measures, on the documents too, and narrowly on the
installer batches. On the agent requests the lab's tokenizer, learned on 8,000 web pages, passes
it at 8,192 tokens, a thirtieth of Qwen's vocabulary. Digits do not explain it: they are about 4
percent of the bytes in both the requests and the documents. A larger vocabulary learned on more
text is not automatically the better one for a given text; which is better is measured on that
text.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex02_vocabulary_against_qwen.py
"""

from __future__ import annotations

from lab.data import examples as ex


def main() -> None:
    big, texts = ex.large_tokenizer(), ex.lesson_texts()
    crossover = {}
    for kind, t in texts.items():
        qwen = ex.qwen_compression(kind, t)
        lab = {v: ex.compression(ex.prefix(big, v), t) for v in ex.VOCABS}
        crossover[kind] = next((v for v, bpt in lab.items() if bpt > qwen), None)
        digits = sum(c.isdigit() for s in t for c in s) / ex.n_bytes(t)
        print(
            f"{kind:>9}: Qwen {qwen:.2f} bytes per token, lab at 16,384 {lab[16384]:.2f}; "
            f"lab ahead from {crossover[kind] or 'never up to 16,384'}; digits {digits:.1%} of bytes"
        )
    assert crossover["agent"] == 8192
    assert crossover["web"] is None and crossover["documents"] is None


if __name__ == "__main__":
    main()
