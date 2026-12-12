"""Exercise 10.2: how low-rank is a full fine-tuning update?

The update of lesson 10.1's full fine-tuning, the difference between the distilled model's
weights and chapter 09's, is not low-rank: every matrix of the blocks needs all its directions
to be reproduced exactly. But its size is concentrated. In the 16 largest of 128 singular
directions lies between about two thirds and nine tenths of the squared size of each update,
against a quarter to two fifths for a random matrix of the same shape (four fifths against a
third on average over the 28 matrices). The query matrix of the first
block is the most concentrated: half of its update lies in a single direction. This is why a
rank of 4 or 16 learns what full fine-tuning learns (lesson 10.2), and why it is not exactly the
same model.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex02_update_rank.py
"""

from __future__ import annotations

import torch

from lab.posttrain import train as T

TOP = 16


def top_share(delta: torch.Tensor, k: int = TOP) -> float:
    s = torch.linalg.svdvals(delta.float())
    return float((s[:k] ** 2).sum() / (s**2).sum())


def main() -> None:
    before = T.load_model(T.BASE).state_dict()
    after = T.load_model("sft-anthropic").state_dict()
    torch.manual_seed(0)
    shares, randoms = [], []
    for name, w in before.items():
        if w.ndim != 2 or not name.startswith("blocks."):
            continue
        delta = after[name] - w
        share = top_share(delta)
        random = top_share(torch.randn_like(delta))
        shares.append(share)
        randoms.append(random)
        print(f"{name:26s} {tuple(delta.shape)!s:11s} update / weight {delta.norm() / w.norm():.2f}"
              f"  top {TOP}: {share:.0%}  random: {random:.0%}")  # fmt: skip
    print(
        f"mean over {len(shares)} matrices: {sum(shares) / len(shares):.0%} "
        f"against {sum(randoms) / len(randoms):.0%} for random updates"
    )
    assert min(shares) > max(randoms)  # every update is more concentrated than noise
    assert min(shares) > 0.6 and max(shares) < 0.99  # concentrated, not exactly low-rank


if __name__ == "__main__":
    main()
