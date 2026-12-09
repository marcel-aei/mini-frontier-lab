"""Solution to exercise 01.3: put the model's own answer into the schema.

In the lesson the toy model most often wants to say "mixed", but the grammar only allows "pos" and
"neg", so the mask spreads that opinion over the two allowed values. Here we extend grammar and
schema by "mixed" and measure the sentiment distribution again, with the same model and seed.

    uv run python act-1-rented-intelligence/01-first-contact/solutions/ex03_allow_mixed.py
"""

from __future__ import annotations

import copy
import json

import numpy as np

from lab.clients import constrained as C

# Step 3 of the grammar is the sentiment value. Add "mixed" there and in the schema's enum.
GRAMMAR_MIXED = [set(step) for step in C.GRAMMAR]
GRAMMAR_MIXED[3] = {'"pos"', '"neg"', '"mixed"'}
SCHEMA_MIXED = copy.deepcopy(C.SCHEMA)
SCHEMA_MIXED["properties"]["sentiment"]["enum"] = ["pos", "neg", "mixed"]


def distribution(grammar, schema, n: int = 2000) -> tuple[dict[str, float], float]:
    lm, rng = C.ToyLM(seed=0), np.random.default_rng(0)
    counts = {"pos": 0, "neg": 0, "mixed": 0}
    valid = 0
    for _ in range(n):
        tokens = C.generate(lm, rng, constrained=True, grammar=grammar)
        valid += C.is_valid(tokens, schema)
        counts[json.loads(C.detokenize(tokens))["sentiment"]] += 1
    return {k: v / n for k, v in counts.items()}, valid / n


def main() -> None:
    narrow, valid_narrow = distribution(C.GRAMMAR, C.SCHEMA)
    wide, valid_wide = distribution(GRAMMAR_MIXED, SCHEMA_MIXED)
    for name, dist, valid in [
        ("pos|neg", narrow, valid_narrow),
        ("pos|neg|mixed", wide, valid_wide),
    ]:
        shares = "  ".join(f"{k} {v:>4.0%}" for k, v in dist.items())
        print(f"schema {name:<14} {shares}   valid {valid:.0%}")
    assert valid_narrow == valid_wide == 1.0
    assert narrow["mixed"] == 0 and wide["mixed"] == max(wide.values())
    print(
        "\nWith 'mixed' in the schema the output stays 100 % valid, and the model says what it"
        "\nactually thinks. Under the narrow schema those 'mixed' answers were hidden in pos and neg,"
        "\nand nobody could tell from the output."
    )


if __name__ == "__main__":
    main()
