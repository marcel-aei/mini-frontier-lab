"""Interview exercise 12 (without AI): reference solution, for comparing afterwards.

1. An H100 does 989 dense bf16 TFLOP/s and reads 3.35 TB/s from its memory. A bf16 matrix
   product (m x 4096) @ (4096 x 4096) reads both inputs and writes the output once. For m = 1,
   64 and 4,096: how many FLOPs per byte, and which of them are limited by memory?
2. A model with 7 billion parameters decodes in bf16 at batch 1 on that H100. What is the upper
   bound on tokens per second, and what does it become at batch 32 if the cache is small?
3. Write a ring all-reduce in NumPy: p workers each hold a vector of n numbers; after the call
   every worker holds the sum. Use only sends of one chunk to the right neighbour per round.
   How many numbers does each worker send in total?
4. Full fine-tuning with AdamW in mixed precision keeps 18 bytes per parameter (fp32 weights,
   bf16 copies, fp32 gradients, two fp32 moments). For 7 billion parameters on 8 GPUs, how many
   GB does each GPU hold for these states without ZeRO and with stages 1, 2 and 3?
5. A checkpoint takes 60 seconds and the machines are preempted every 6 hours on average.
   How often do you save, and what share of the time is lost?
"""

from __future__ import annotations

import math

import numpy as np

# 1. FLOPs 2 m n k; bytes 2 (m k + k n + m n). Ridge point 989e12 / 3.35e12 = 295 FLOPs per byte.
ridge = 989e12 / 3.35e12
intensity = {
    m: 2 * m * 4096 * 4096 / (2 * (m * 4096 + 4096 * 4096 + m * 4096)) for m in (1, 64, 4096)
}
memory_bound = {m: x < ridge for m, x in intensity.items()}  # m = 1 and 64; 4096 is compute-bound

# 2. Every step reads 14 GB of weights: at most 3.35e12 / 14e9 = 239 steps per second, one token
# each at batch 1. At batch 32 the same read serves 32 sequences: 32 x 239 tokens per
# second (7,657), still memory-bound (about 32 FLOPs per byte, far below 295).
steps_per_second = 3.35e12 / (7e9 * 2)
tokens_batch_32 = 32 * steps_per_second


# 3. Reduce-scatter (p - 1 rounds), then all-gather (p - 1 rounds); each round sends one chunk of
# n / p numbers. In total 2 (p - 1) / p n numbers per worker, nearly independent of p.
def ring_all_reduce(xs: list[np.ndarray]) -> list[np.ndarray]:
    p = len(xs)
    chunks = [np.array_split(x.astype(float), p) for x in xs]
    for r in range(p - 1):  # reduce-scatter: worker i sends chunk (i - r) to i + 1
        sent = [chunks[i][(i - r) % p].copy() for i in range(p)]
        for i in range(p):
            chunks[(i + 1) % p][(i - r) % p] += sent[i]
    for r in range(p - 1):  # all-gather: worker i owns chunk (i + 1); pass it around
        sent = [chunks[i][(i + 1 - r) % p].copy() for i in range(p)]
        for i in range(p):
            chunks[(i + 1) % p][(i + 1 - r) % p] = sent[i]
    return [np.concatenate(c) for c in chunks]


rng = np.random.default_rng(0)
vectors = [rng.normal(size=10) for _ in range(4)]
assert all(np.allclose(y, sum(vectors)) for y in ring_all_reduce(vectors))
sent_per_worker = 2 * (4 - 1) / 4 * 10

# 4. 18 bytes per parameter: 126 GB without ZeRO. Stage 1 shards the moments (8 B), stage 2 also
# the gradients (4 B), stage 3 also the weights and copies (6 B).
P, G = 7e9, 8
zero_gb = {
    0: 18 * P / 1e9,
    1: (10 + 8 / G) * P / 1e9,
    2: (6 + 12 / G) * P / 1e9,
    3: 18 / G * P / 1e9,
}

# 5. Young and Daly: tau = sqrt(2 C M) = sqrt(2 x 60 x 21,600) = 1,610 s, about half an hour;
# overhead C / tau + tau / (2 M) = 3.7 + 3.7 = 7.5 percent (plus the restarts).
tau = math.sqrt(2 * 60 * 6 * 3600)
lost = 60 / tau + tau / (2 * 6 * 3600)

if __name__ == "__main__":
    print("1.", {m: round(x, 1) for m, x in intensity.items()}, "memory-bound:", memory_bound)
    print(f"2. {steps_per_second:.0f} tokens/s at batch 1, {tokens_batch_32:,.0f} at batch 32")
    print(
        f"3. ring all-reduce correct; for 10 numbers on 4 workers each sends {sent_per_worker:.0f}"
    )
    print("4.", {k: round(v, 1) for k, v in zero_gb.items()}, "GB per GPU")
    print(f"5. save every {tau / 60:.0f} min, {lost:.1%} lost")
    assert memory_bound == {1: True, 64: True, 4096: False}
    assert abs(zero_gb[3] - 15.75) < 1e-9
