"""Exercise 09.12: what a code should cost a model that knows only its format.

A code of two capital letters and three digits has 26 x 26 x 1,000 = 676,000 values: a model
that knew the format and nothing else would need log2(676,000) = 19.4 bits for it. The CPU models
need 45 to 51 bits, more than twice as many, with the fact in the context and without it alike
(the two differ by less than one bit at every length). They do not expect a code at that point at
all: the test asks for a skill the models lack before it can ask whether they find the fact.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex12_bits_for_a_code.py
"""

from __future__ import annotations

import math

from lab.pretrain import examples as ex


def main() -> None:
    floor = math.log2(26 * 26 * 1000)
    print(f"a model that knows only the format: {floor:.1f} bits")
    gaps = []
    for name, rows in ex.recall_table().items():
        print(
            f"{name:>10}:",
            ", ".join(f"{r['length']}: {r['bits']:.1f} ({r['bits_without']:.1f})" for r in rows),
        )
        gaps += [abs(r["bits"] - r["bits_without"]) for r in rows]
        assert all(r["bits"] > 2 * floor for r in rows)
    print(f"largest difference with and without the fact: {max(gaps):.1f} bits")
    assert max(gaps) < 1


if __name__ == "__main__":
    main()
