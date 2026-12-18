"""Interview exercise 10 (without AI): reference solution, for comparing afterwards.

1. A linear layer maps width 2,048 to 6,144. How many parameters does a LoRA update of rank 16
   train, and what share of the layer is that?
2. Full fine-tuning of a model of 2 billion parameters with AdamW in mixed precision keeps
   bf16 weights and gradients, fp32 master weights and two fp32 moments. How many GB is that
   before any activation, and does it fit on one L4 with 24 GB? How many GB does LoRA need
   instead, with the frozen weights in bf16 and 1 percent of the parameters trained?
3. A group of eight answers to one prompt gets the rewards 1, 1, 1, 0, 0, 0, 0, 0. What are
   GRPO's advantages of a right and of a wrong answer (mean subtracted, divided by the sample
   standard deviation), and what are they without the division?
4. On one card, 2 of 16 samples are right. What are pass@1 and pass@4 by the unbiased estimator
   1 - C(n - c, k) / C(n, k)?
5. PPO's clipped objective with clip 0.2: an answer with advantage +1 whose probability has
   already risen by half since sampling (ratio 1.5). What is its contribution to the objective,
   and its gradient with respect to the ratio? And with advantage -1 at ratio 0.5?
"""

from __future__ import annotations

import math

# 1. LoRA parameters: A is (rank, in), B is (out, rank)
d_in, d_out, r = 2048, 6144, 16
lora = r * (d_in + d_out)
full = d_in * d_out
print(f"1. {lora:,} trainable of {full:,}: {lora / full:.2%}")
assert lora == 131_072 and abs(lora / full - 0.0104) < 1e-4

# 2. memory per parameter: bf16 weight 2 + bf16 grad 2 + fp32 master 4 + two fp32 moments 8
n = 2e9
full_gb = n * (2 + 2 + 4 + 8) / 1e9
lora_gb = n * 2 / 1e9 + 0.01 * n * 16 / 1e9
print(f"2. full fine-tuning {full_gb:.0f} GB (> 24 GB), LoRA {lora_gb:.2f} GB")
assert full_gb == 32 and abs(lora_gb - 4.32) < 1e-9

# 3. group advantages with the sample standard deviation (n - 1), as lab.posttrain.train
rewards = [1, 1, 1, 0, 0, 0, 0, 0]
mean = sum(rewards) / len(rewards)
std = math.sqrt(sum((x - mean) ** 2 for x in rewards) / (len(rewards) - 1))
right, wrong = (1 - mean) / std, (0 - mean) / std
print(f"3. mean {mean}, std {std:.3f}: right {right:+.2f}, wrong {wrong:+.2f}; "
      f"without the division {1 - mean:+.3f} and {-mean:+.3f}")  # fmt: skip
assert round(right, 2) == 1.21 and round(wrong, 2) == -0.72


# 4. pass@k
def pass_at(n: int, c: int, k: int) -> float:
    return 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)


p1, p4 = pass_at(16, 2, 1), pass_at(16, 2, 4)
print(f"4. pass@1 {p1:.3f}, pass@4 {p4:.3f}")
assert p1 == 0.125 and round(p4, 3) == 0.45


# 5. clipped objective min(rho A, clip(rho, 1 - e, 1 + e) A)
def clipped(rho: float, adv: float, eps: float = 0.2) -> tuple[float, float]:
    unclipped, clipped_ = rho * adv, min(max(rho, 1 - eps), 1 + eps) * adv
    value = min(unclipped, clipped_)
    grad = adv if unclipped <= clipped_ else 0.0  # the clipped branch is constant in rho
    return value, grad


v1, g1 = clipped(1.5, 1.0)
v2, g2 = clipped(0.5, -1.0)
print(
    f"5. ratio 1.5, A +1: objective {v1}, gradient {g1}; ratio 0.5, A -1: objective {v2}, gradient {g2}"
)
assert (v1, g1) == (1.2, 0.0) and (v2, g2) == (-0.8, 0.0)
