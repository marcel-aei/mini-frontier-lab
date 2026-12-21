"""Exercise 13.4: at which length does Qwen's cache of keys and values hold as much memory as
its fixed state, and how many sequences of the customer's mean length fit on an L4?

The state is 19.76 MB and the cache 12,288 bytes per token: they are equal at 1,608 tokens.
Shorter sequences are mostly state, longer ones mostly cache. At the customer's mean length of
3,148 tokens a sequence holds 58.4 MB, and the L4's 24 GB, less the weights and a tenth for
activations, hold about 300 of them (a calculation).

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex04_state_and_cache.py
"""

from __future__ import annotations

from lab.hardware import roofline, specs
from lab.serve import kv

MEAN_LENGTH = 3148  # the customer's recorded conversations (lesson 13.6)


def state_and_cache() -> tuple[float, float, int]:
    qwen = roofline.qwen35_2b()
    even = qwen.state_bytes / qwen.kv_bytes_per_token
    per = kv.bytes_per_sequence(qwen, MEAN_LENGTH)
    return even, per, kv.max_sequences(specs.ACCELERATORS["L4"], qwen, MEAN_LENGTH)


if __name__ == "__main__":
    even, per, fit = state_and_cache()
    print(f"cache equals state at {even:,.0f} tokens")
    print(f"a sequence of {MEAN_LENGTH:,} tokens holds {per / 1e6:.1f} MB; {fit} fit on an L4")
    assert 1500 < even < 1700 and 250 < fit < 350
