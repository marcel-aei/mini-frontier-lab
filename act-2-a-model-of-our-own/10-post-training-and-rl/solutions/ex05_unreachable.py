"""Exercise 10.5: the tickets that GRPO cannot learn from directly.

On 36 of the first 300 evaluation tickets, none of 16 samples of the distilled model is right:
a group of such cards has no right answer, every advantage is zero, and GRPO gets no signal
from it. They are spread over the cases, most of them returns inside the window or recently
delivered, and visits with no free slot, the comparisons of numbers the model is weakest at. GRPO
still answers 13 of the 36 right: it never trained on these tickets (the evaluation is held out),
but on cards of the same cases where some samples were right, and what it learned there carries
over. Reinforcement learning sharpens what the model can sometimes do; a ticket type that no
sample ever gets right stays out of reach, which is what distillation or more data is for.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex05_unreachable.py
"""

from __future__ import annotations

import collections

import torch

from lab.posttrain import examples as ex
from lab.posttrain import train as T

torch.set_num_threads(1)
N, K = 300, 16


def unreachable(name: str = "sft-anthropic") -> list[int]:
    """Indices of the first ``N`` evaluation cards on which none of ``K`` samples is right."""
    right = T.samples_right(T.load_model(name), T.eval_cards()[:N], k=K)
    return [i for i in range(N) if not right[i].any()]


if __name__ == "__main__":
    cards = T.eval_cards()[:N]
    hard = unreachable()
    after = ex.outcomes("grpo")[:N]
    solved = [i for i in hard if after[i]]
    print(f"{len(hard)} of {N} tickets: no right answer in {K} samples of the distilled model")
    print(f"GRPO answers {len(solved)} of them right (greedy)")
    print("cases:", collections.Counter(cards[i].case for i in hard).most_common())
    assert 0 < len(hard) < N // 4 and 0 < len(solved) < len(hard)
