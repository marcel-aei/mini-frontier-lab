"""Interview exercise 14 (without AI): reference solution, for comparing afterwards.

1. A layer has 4,096 inputs and 4,096 outputs. In INT4 with one 16-bit scale per group of 128
   weights, how many bytes does it take, and what is that per weight? How much smaller than in
   bf16 is a model in which a quarter of the weights stay in bf16?
2. In NumPy: quantize a matrix to INT4 with symmetric group scales, dequantize it, and compute
   the relative error. Put one weight ten times larger than the largest into each row: what
   happens to the relative error of the other weights with one scale per row, and with groups
   of 32?
3. A draft's guesses are accepted with probability 0.7 each, given that all before were. How many
   tokens does a step write with 3 guesses? A step takes 10 ms, one guess costs 1 ms, and every
   guessed token makes the step 0.2 ms longer: which number of guesses is the fastest, and by
   how much?
4. The same endpoint fills its GPU: at a batch of 256 every token in the step costs time, 10 ms
   plus 0.05 ms per sequence and token. Is speculation still worth it?
"""

from __future__ import annotations

import numpy as np

# 1. 4096 * 4096 * 4 bit = 8.39 MB, and 4096 * 32 scales of 2 bytes = 0.26 MB: 8.65 MB, 4.125 bits
# per weight. With a quarter in 16 bits: (0.25 * 16 + 0.75 * 4.125) / 16 = 0.443, so 2.26 times
# smaller, not four times: what stays in 16 bits soon dominates.
size = 4096 * 4096 * 4 / 8 + 4096 * (4096 // 128) * 2
bits = size * 8 / 4096**2
ratio = 16 / (0.25 * 16 + 0.75 * bits)


# 2. The scale of a group maps its largest magnitude to 7, the integers are clipped to [-8, 7].
# (``lab.infer.quant`` maps it to 7.5, the edge of the last step, which is a little finer.)
def quantize(w: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray]:
    x = w.reshape(w.shape[0], -1, group)
    scale = np.maximum(np.abs(x).max(-1, keepdims=True), 1e-12) / 7
    return np.clip(np.round(x / scale), -8, 7).astype(np.int8), scale


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    return (q * scale).reshape(q.shape[0], -1)


def error(w: np.ndarray, group: int) -> float:
    """Of the ordinary weights: an outlier's own size would hide what it does to the others."""
    w_hat = dequantize(*quantize(w, group))
    ordinary = np.abs(w) < 6
    return float(np.linalg.norm((w - w_hat)[ordinary]) / np.linalg.norm(w[ordinary]))


# 3. 1 + a + a^2 + a^3 tokens; time 10 + k * 1 + k * 0.2 ms.
def tokens(a: float, k: int) -> float:
    return sum(a**i for i in range(k + 1))


def ms_per_token(a: float, k: int, step: float, guess: float, longer: float) -> float:
    return (step + k * (guess + longer)) / tokens(a, k)


# 4. A step with k guesses computes 256 * (k + 1) tokens: 10 + 0.05 * 256 * (k + 1) ms, and each
# of the 256 sequences gets tokens(a, k) of them. One guess still saves 8 percent, three or four
# cost more than they bring: a full GPU has no free multiplications for guesses that fail.
def full_batch(a: float, k: int) -> float:
    return (10 + 0.05 * 256 * (k + 1)) / tokens(a, k)


if __name__ == "__main__":
    print(
        f"1. {size / 1e6:.2f} MB, {bits:.3f} bits per weight; the model {ratio:.2f} times smaller"
    )
    w = np.random.default_rng(0).normal(size=(64, 1024))
    spiked = w.copy()
    spiked[np.arange(64), np.arange(64) * 16] = 10 * np.abs(w).max()
    for name, m in (("normal weights", w), ("one outlier per row", spiked)):
        print(f"2. {name}: relative error of the others {error(m, 1024):.3f} with one scale per row, "
              f"{error(m, 32):.3f} in groups of 32")  # fmt: skip
    assert error(spiked, 1024) > 0.9 and error(spiked, 32) < 0.3
    rows = {k: ms_per_token(0.7, k, 10, 1, 0.2) for k in range(9)}
    best = min(rows, key=rows.get)
    print(f"3. {tokens(0.7, 3):.2f} tokens per step at k = 3; fastest at k = {best}: "
          f"{rows[best]:.2f} ms per token against {rows[0]:.0f}, {rows[0] / rows[best]:.2f} times")  # fmt: skip
    full = {k: full_batch(0.7, k) for k in range(5)}
    print("4. at 256 sequences: " + ", ".join(f"k={k} {v:.1f} ms" for k, v in full.items()))
    assert abs(tokens(0.7, 3) - 2.533) < 1e-9 and rows[best] == min(rows.values())
