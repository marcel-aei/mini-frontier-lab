"""Exercise 08.1: four merges by hand.

The string "low lower lowest newest widest" is cut into the chunks "low", " lower", " lowest",
" newest" and " widest". Several pairs occur three times: l-o, o-w, w-e, e-s and s-t. With
equal counts the tie rule decides, the smaller pair of byte values first: e-s (101, 115) comes
before l-o (108, 111). After the merge, "es" followed by t occurs three times, as does l-o, and
l-o is the smaller pair; then "es"+t = "est" (256, 116) before "lo"+w (257, 119); then "low".
So the four tokens are "es", "lo", "est", "low", and "lowest" takes two tokens: "low" and
"est". A prediction that starts with "lo" or "low" is natural and wrong only by the tie rule,
which is why two trainers agree only if they break ties the same way.

    uv run python act-2-a-model-of-our-own/08-data/solutions/ex01_four_merges.py
"""

from __future__ import annotations

from lab.data import bpe


def main() -> None:
    text = "low lower lowest newest widest"
    tok = bpe.train_naive(text, 260)
    learned = [tok.vocab[256 + i].decode() for i in range(4)]
    print("chunks:", bpe.chunks(text))
    print("merges:", learned, "| lowest ->", tok.pieces("lowest"))
    assert learned == ["es", "lo", "est", "low"]
    assert tok.pieces("lowest") == ["low", "est"]
    assert tok.merges == bpe.train([text], 260).merges


if __name__ == "__main__":
    main()
