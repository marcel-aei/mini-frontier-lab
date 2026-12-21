"""Exercise 14.6: one fixed scale for all tokens.

A fixed scale has to cover the largest token. For INT8 the tokens ten times smaller then use a
tenth of the marks, and their relative error grows tenfold. FP8 has marks at every size: the small
tokens move down the exponent and keep their relative error, until they reach the smallest numbers
the format has.
"""

from __future__ import annotations

import torch

from lab.infer import quant as Q


def fixed(x: torch.Tensor, kind: str) -> torch.Tensor:
    """``x`` rounded with one scale for the whole batch, as if it were a single token."""
    return Q.input_rounded(x.reshape(1, -1), kind).reshape(x.shape)


def error(x: torch.Tensor, y: torch.Tensor) -> float:
    return float(((y - x).norm(dim=-1) / x.norm(dim=-1)).mean())


if __name__ == "__main__":
    g = torch.Generator().manual_seed(0)
    large = torch.randn(128, 2048, generator=g)
    small = torch.randn(128, 2048, generator=g) / 10
    x = torch.cat([large, small])
    for kind in ("int8", "fp8"):
        own, one = Q.input_rounded(x, kind), fixed(x, kind)
        print(f"{kind}: small tokens' error {error(small, own[128:]):.4f} with their own scale, "
              f"{error(small, one[128:]):.4f} with one for all; large tokens' "
              f"{error(large, own[:128]):.4f} and {error(large, one[:128]):.4f}")  # fmt: skip
