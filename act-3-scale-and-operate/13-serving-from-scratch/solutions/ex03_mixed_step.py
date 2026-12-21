"""Exercise 13.3: how long does a decode step of 64 sequences at a context of 1,024 take, and
how long the same step with a prefill of 2,048 tokens in it?

The fitted step-time model of the lab's engine adds the prefill's terms to the decode step's: a
time per prefill token, per prefill and per query-key pair. The difference is what one chat
prompt costs the 64 sequences that are reading along: their next token comes that much later.
The printout gives both times; the prefill makes the step about a third longer, which is why
engines split long prompts into chunks (``Scheduler(chunk=True)``) when the readers' time per
token matters.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex03_mixed_step.py
"""

from __future__ import annotations

from dataclasses import replace

from lab.serve import examples as X
from lab.serve.engine import decode_shape


def mixed_step(batch: int = 64, context: int = 1024, prompt: int = 2048) -> tuple[float, float]:
    model = X.engine_steptime()
    decode = decode_shape([context + 1] * batch)
    mixed = replace(decode, prefill_tokens=prompt, prefill_seqs=1,
                    prefill_pairs=prompt * (prompt + 1) // 2)  # fmt: skip
    return model.seconds(decode), model.seconds(mixed)


if __name__ == "__main__":
    alone, mixed = mixed_step()
    print(f"decode step of 64 at context 1,024: {alone * 1000:.1f} ms")
    print(f"with a prefill of 2,048 tokens:      {mixed * 1000:.1f} ms (x{mixed / alone:.2f})")
    assert mixed > alone
