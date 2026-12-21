"""A mixture of experts in place of the MLP: each token goes through ``top_k`` of ``n_experts``.

A router scores every expert for every token; the ``top_k`` best compute the token, and their
outputs are summed with the router's weights. The model holds ``n_experts`` MLPs of parameters
but computes only ``top_k`` per token, so at equal compute it has several times the
parameters of a dense model. The default width of one expert is the dense hidden width divided
by ``top_k``: the active computation per token then equals that of the dense MLP.

Routing as in DeepSeek-V3: a sigmoid score per expert, and a bias per expert that is added only
to choose the experts, not to weight them. The bias is not trained by gradient; after every
step ``balance`` moves it up for experts that received fewer tokens than the mean and down for
the others (auxiliary-loss-free balancing). Without it the router tends to send most tokens to
a few experts, and the others learn nothing.

>>> import torch
>>> from lab.model.gpt import GPT, GPTConfig
>>> cfg = GPTConfig(vocab=64, d_model=32, n_layers=1, n_heads=4, max_seq=16, n_experts=4)
>>> model = GPT(cfg)
>>> _ = model(torch.zeros(2, 8, dtype=torch.long))
>>> int(model.blocks[0].mlp.load.sum())  # 16 tokens, two experts each
32
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from lab.model.gpt import GPTConfig


class MoE(nn.Module):
    def __init__(self, cfg: GPTConfig):
        raise NotImplementedError

    def reset(self, std: float) -> None:
        raise NotImplementedError

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For tokens ``(n, d)``: the chosen experts ``(n, k)`` and their weights, summing to 1."""
        raise NotImplementedError

    def forward(self, x: torch.Tensor, hook: Callable[[str, torch.Tensor], torch.Tensor]):
        raise NotImplementedError

    @torch.no_grad()
    def balance(self, rate: float) -> None:
        """Raise the bias of experts below the mean load, lower it above (DeepSeek-V3)."""
        raise NotImplementedError


def experts(model: nn.Module) -> list[MoE]:
    raise NotImplementedError


def balance(model: nn.Module, rate: float) -> None:
    raise NotImplementedError


def imbalance(model: nn.Module) -> float:
    """Largest load over mean load, averaged over the layers: 1 is perfectly balanced, and
    ``n_experts / top_k`` means one expert gets every token it can."""
    raise NotImplementedError
