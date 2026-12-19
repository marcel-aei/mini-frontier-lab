"""Multi-head latent attention (DeepSeek-V2): every head's keys and values from one shared latent.

Grouped-query attention makes the cache smaller by letting heads share keys and values.
Latent attention keeps a key and a value per head but stores neither: each token writes one
vector ``c`` of width ``kv_latent`` to the cache, and the heads' keys and values are linear
maps of it. RoPE does not commute with such a map, so the position goes into a separate rotary
key of width ``rope_dim``, shared by all heads and cached as it is. Per token and layer the
cache holds ``kv_latent + rope_dim`` numbers instead of ``2 * kv_heads * d_head``.

With ``qk_norm`` the queries and the rotary key are normalized per head as in full attention.
The content keys are not: a key is never computed at inference (absorption), so it cannot be
normalized; the latent it comes from is normalized instead (``kv_norm``, as in DeepSeek-V2).

>>> import torch
>>> from lab.model.gpt import GPT, GPTConfig
>>> cfg = GPTConfig(vocab=64, d_model=32, n_layers=1, n_heads=4, max_seq=16, kv_latent=16)
>>> out = GPT(cfg)(torch.zeros(1, 5, dtype=torch.long))
>>> [tuple(t.shape) for t in out.cache[0]]  # the latent and the rotary key, per position
[(1, 1, 5, 16), (1, 1, 5, 4)]
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import nn

from lab.model.gpt import GPTConfig, RMSNorm, apply_rope, attend


class LatentAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        raise NotImplementedError

    def forward(
        self,
        x: torch.Tensor,
        start: int,
        rope: tuple[torch.Tensor, torch.Tensor] | None,
        cache: tuple[torch.Tensor, torch.Tensor] | None,
        hook: Callable[[str, torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        raise NotImplementedError


def cache_values_per_token(cfg: GPTConfig) -> int:
    """Numbers cached per token over all layers: keys and values, or latent and rotary key."""
    raise NotImplementedError
