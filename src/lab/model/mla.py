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
        super().__init__()
        self.cfg = cfg
        d, h, dh, r, dr = cfg.d_model, cfg.n_heads, cfg.d_head, cfg.kv_latent, cfg.rotary_dim
        self.q = nn.Linear(d, h * dh, bias=cfg.bias)  # the part of the query without position
        self.q_rope = nn.Linear(d, h * dr, bias=cfg.bias)  # the rotary part, one per head
        self.kv_down = nn.Linear(d, r, bias=cfg.bias)  # the latent: the only thing cached
        self.kv_norm = RMSNorm(r)
        self.k_up = nn.Linear(r, h * dh, bias=cfg.bias)
        self.v_up = nn.Linear(r, h * dh, bias=cfg.bias)
        self.k_rope = nn.Linear(d, dr, bias=cfg.bias)  # one rotary key shared by all heads
        self.o = nn.Linear(h * dh, d, bias=cfg.bias)

    def forward(
        self,
        x: torch.Tensor,
        start: int,
        rope: tuple[torch.Tensor, torch.Tensor] | None,
        cache: tuple[torch.Tensor, torch.Tensor] | None,
        hook: Callable[[str, torch.Tensor], torch.Tensor],
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        cfg = self.cfg
        b, s, _ = x.shape
        h, dh, dr = cfg.n_heads, cfg.d_head, cfg.rotary_dim
        latent = self.kv_norm(self.kv_down(x)).unsqueeze(1)  # (b, 1, s, r)
        k_rope = self.k_rope(x).unsqueeze(1)  # (b, 1, s, dr)
        q_rope = self.q_rope(x).view(b, s, h, dr).transpose(1, 2)
        q = self.q(x).view(b, s, h, dh).transpose(1, 2)
        if cfg.qk_norm:  # what absorption allows: the queries and the rotary key, per head
            q, q_rope = F.rms_norm(q, (dh,)), F.rms_norm(q_rope, (dr,))
            k_rope = F.rms_norm(k_rope, (dr,))
        if rope is not None:
            cos, sin = rope[0][start : start + s], rope[1][start : start + s]
            q_rope, k_rope = apply_rope(q_rope, cos, sin), apply_rope(k_rope, cos, sin)
        if cache is not None:
            latent = torch.cat([cache[0], latent], dim=2)
            k_rope = torch.cat([cache[1], k_rope], dim=2)
        new_cache = (latent, k_rope)
        t = latent.shape[2]
        k = self.k_up(latent[:, 0]).view(b, t, h, dh).transpose(1, 2)
        v = self.v_up(latent[:, 0]).view(b, t, h, dh).transpose(1, 2)
        # one dot product over both parts: [q, q_rope] . [k, k_rope], scaled by its width
        q_all = torch.cat([q, q_rope], dim=-1)
        k_all = torch.cat([k, k_rope.expand(b, h, t, dr)], dim=-1)
        heads = hook("attn_heads", attend(q_all, k_all, v, cfg.sdpa, hook))
        out = self.o(heads.transpose(1, 2).reshape(b, s, h * dh))
        return out, new_cache


def cache_values_per_token(cfg: GPTConfig) -> int:
    """Numbers cached per token over all layers: keys and values, or latent and rotary key."""
    if cfg.kv_latent:
        return cfg.n_layers * (cfg.kv_latent + cfg.rotary_dim)
    return cfg.n_layers * 2 * cfg.kv_heads * cfg.d_head
