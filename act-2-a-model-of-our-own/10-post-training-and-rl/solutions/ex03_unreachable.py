"""Exercise 10.3: the tickets that GRPO cannot learn from directly.

RESULT

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex03_unreachable.py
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
    assert 0 < len(hard) < N // 4
