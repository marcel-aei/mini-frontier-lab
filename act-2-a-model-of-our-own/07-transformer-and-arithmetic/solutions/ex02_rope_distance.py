"""Exercise 07.2: the RoPE score of a vector with itself, over the distance.

A query and a key that are the same vector score their squared length at distance 0. RoPE turns
the key's pairs back by the distance times each pair's frequency, so the score at distance
``m - n`` is a sum of cosines, one per pair. It is not constant. Shifting both positions by the
same amount changes no score: that is the invariance lesson 07.2 shows in one picture. Over 1,000
random vectors the mean score falls from 32 to about half within 50 positions and then wobbles
between 12 and 21: the fast pairs average out within a few positions, while the slowest pairs
turn so little in 256 positions that they keep the score above zero.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex02_rope_distance.py
"""

from __future__ import annotations

import torch

from lab.model import examples as ex
from lab.model.gpt import apply_rope, rope_tables

N, MAX = 1000, 256


def main() -> None:
    cfg = ex.docs_model()[0].cfg
    dh = cfg.d_model // cfg.n_heads
    cos, sin = rope_tables(dh, MAX + 64, 10000.0)
    torch.manual_seed(0)
    x = torch.randn(N, 1, 1, dh).expand(N, 1, MAX + 64, dh)
    rot = apply_rope(x, cos.float(), sin.float())[:, 0]  # (N, positions, dh)

    def score(m: int, n: int) -> torch.Tensor:
        return (rot[:, m] * rot[:, n]).sum(-1)

    means = {d: score(d, 0).mean().item() for d in (0, 1, 2, 5, 10, 20, 50, 100, 200)}
    for d, s in means.items():
        print(f"distance {d:>3}: mean score {s:6.2f}")
    shift = max(
        (score(m + 64, n + 64) - score(m, n)).abs().max().item()
        for m, n in ((10, 3), (200, 0), (90, 90))
    )
    print(f"largest change when both positions move by 64: {shift:.1e}")
    assert shift < 1e-3
    assert abs(means[0] - dh) < 2  # squared length of a random vector of dh dimensions
    assert means[50] < means[0] / 2 and min(means.values()) > 0


if __name__ == "__main__":
    main()
