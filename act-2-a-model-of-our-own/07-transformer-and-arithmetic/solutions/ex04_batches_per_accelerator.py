"""Exercise 07.4: how many installer batches one accelerator holds at once (a calculation).

A batch of ten tickets reached up to the context measured in chapter 06. For both candidates,
how many such requests fit next to the bf16 weights on each accelerator, keeping a tenth of the
memory free? And how many would fit if every layer kept a KV cache, as in a plain transformer?

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex04_batches_per_accelerator.py
"""

from __future__ import annotations

from dataclasses import replace

from lab.model import examples as ex
from lab.model.sizing import ACCELERATORS_GIB, CANDIDATES, max_sequences


def main() -> None:
    context = ex.batch_context()
    print(f"context of a ten-ticket request: up to {context:,} tokens (chapter 06, measured)\n")
    for m in CANDIDATES:
        plain = replace(m, full_attention_layers=m.layers)
        for acc, gib in ACCELERATORS_GIB.items():
            hybrid, full = max_sequences(m, context, gib), max_sequences(plain, context, gib)
            print(
                f"{m.name:<12}{acc:<11}{hybrid:>4} requests, {full:>3} with a cache in every layer"
            )
            assert hybrid >= full
    assert max_sequences(CANDIDATES[1], context, 24) >= 1


if __name__ == "__main__":
    main()
