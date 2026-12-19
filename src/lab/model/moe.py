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
        super().__init__()
        e, d, h = cfg.n_experts, cfg.d_model, cfg.expert_size
        self.top_k = cfg.top_k
        self.router = nn.Linear(d, e, bias=False)
        # each expert's matrices in nn.Linear's layout (out, in), so that Muon's
        # sqrt(max(1, rows / cols)) treats them like the dense MLP's
        self.gate = nn.Parameter(torch.empty(e, h, d))
        self.up = nn.Parameter(torch.empty(e, h, d))
        self.down = nn.Parameter(torch.empty(e, d, h))
        self.register_buffer("bias", torch.zeros(e))  # chooses, does not weight; no gradient
        self.register_buffer("load", torch.zeros(e))  # tokens per expert in the last forward

    def reset(self, std: float) -> None:
        for p in (self.gate, self.up, self.down):
            nn.init.normal_(p, std=std)

    def route(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """For tokens ``(n, d)``: the chosen experts ``(n, k)`` and their weights, summing to 1."""
        scores = torch.sigmoid(self.router(x))
        chosen = (scores + self.bias).topk(self.top_k, dim=-1).indices
        weights = scores.gather(-1, chosen)
        return chosen, weights / weights.sum(-1, keepdim=True)

    def forward(self, x: torch.Tensor, hook: Callable[[str, torch.Tensor], torch.Tensor]):
        shape = x.shape
        tokens = x.reshape(-1, shape[-1])
        chosen, weights = self.route(tokens)
        self.load = torch.bincount(chosen.flatten(), minlength=len(self.bias)).float()
        out = torch.zeros_like(tokens)
        for e in range(len(self.bias)):
            rows, slot = (chosen == e).nonzero(as_tuple=True)
            if len(rows) == 0:
                continue
            t = tokens[rows]
            hidden = F.silu(t @ self.gate[e].T) * (t @ self.up[e].T)
            out.index_add_(0, rows, (hidden @ self.down[e].T) * weights[rows, slot, None])
        return out.view(shape)

    @torch.no_grad()
    def balance(self, rate: float) -> None:
        """Raise the bias of experts below the mean load, lower it above (DeepSeek-V3)."""
        self.bias += rate * torch.sign(self.load.mean() - self.load)


def experts(model: nn.Module) -> list[MoE]:
    return [m for m in model.modules() if isinstance(m, MoE)]


def balance(model: nn.Module, rate: float) -> None:
    for m in experts(model):
        m.balance(rate)


def imbalance(model: nn.Module) -> float:
    """Largest load over mean load, averaged over the layers: 1 is perfectly balanced, and
    ``n_experts / top_k`` means one expert gets every token it can."""
    ms = experts(model)
    return sum(float(m.load.max() / m.load.mean().clamp_min(1e-9)) for m in ms) / max(1, len(ms))
