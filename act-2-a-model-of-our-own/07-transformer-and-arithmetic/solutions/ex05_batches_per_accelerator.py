"""Exercise 07.5: how many installer batches one accelerator holds at once (a calculation).

A batch of ten tickets reached up to the context measured in chapter 06. For both candidates,
how many such requests fit next to the bf16 weights on each accelerator, keeping a tenth of the
memory free? How many would fit if every layer kept a KV cache, as in a plain transformer, and how
many if the runtime kept the linear-attention state in fp32 instead of bf16?

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex05_batches_per_accelerator.py
"""

from __future__ import annotations

from dataclasses import replace

from lab.model import examples as ex
from lab.model.sizing import ACCELERATORS_GIB, BYTES, CANDIDATES, GIB, max_sequences


def main() -> None:
    context = ex.batch_context()
    print(f"context of a ten-ticket request: up to {context:,} tokens (chapter 06, measured)\n")
    for m in CANDIDATES:
        plain = replace(m, full_attention_layers=m.layers)
        for acc, gib in ACCELERATORS_GIB.items():
            hybrid, full = max_sequences(m, context, gib), max_sequences(plain, context, gib)
            free = gib * GIB * 0.9 - m.params * BYTES["bf16"]
            fp32_state = int(
                free // (context * m.kv_bytes_per_token() + 2 * m.state_bytes_per_sequence())
            )
            print(
                f"{m.name:<12}{acc:<11}{hybrid:>4} requests, {full:>3} with a cache in every layer,"
                f" {fp32_state:>3} with the state in fp32"
            )
            assert hybrid >= fp32_state >= full
    assert max_sequences(CANDIDATES[1], context, 24) >= 1


if __name__ == "__main__":
    main()
