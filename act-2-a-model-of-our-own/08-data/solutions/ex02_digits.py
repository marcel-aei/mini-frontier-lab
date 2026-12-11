"""Exercise 08.2: how many tokens do "4821 and 4812" take?

With the usual split pattern, digits are chunked three at a time: "482", "1", " and", " ",
"481", "2". Within those chunks BPE could merge digits, so the expectation is fewer than ten
tokens, with the two numbers sharing little: "482" and "481" would be different tokens. With
every digit its own chunk, it is ten tokens, and the numbers share three of their four tokens.

The measurement on the lab's 4,096-token tokenizer gives ten tokens either way: learned from
web pages, a vocabulary of this size holds only a few digit pairs ("22" is one), so the chunks
"482" and "481" fall apart into single digits anyway. The split rule decides at larger
vocabularies, or wherever digit pairs are frequent; at 4,096 tokens the data decided first.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex02_digits.py
"""

from __future__ import annotations

from lab.data import bpe, mix
from lab.data import examples as ex


def main() -> None:
    text = "4821 and 4812"
    usual = mix.lab_tokenizer()  # 4,096 tokens, digits chunked up to three at a time
    digits = bpe.train(ex.web_train_texts(), 4096, bpe.SPLIT_DIGITS)
    a, b = usual.pieces(text), digits.pieces(text)
    print(
        "chunks, usual:", bpe.chunks(text), "| single digits:", bpe.chunks(text, bpe.SPLIT_DIGITS)
    )
    print(f"usual: {len(a)} tokens {a}")
    print(f"single digits: {len(b)} tokens {b}")
    assert len(a) == len(b) == 10
    learned = [t.decode() for t in usual.vocab[256:] if t.isdigit()]
    print(f"digit tokens in the vocabulary: {len(learned)}, e.g. {learned[:8]}")
    assert "482" not in learned and "481" not in learned


if __name__ == "__main__":
    main()
