"""A GPT from scratch: token embedding, RoPE, RMSNorm, attention, SwiGLU, and a KV cache.

Every part is written out so that each multiplication can be counted (``lab.model.count``) and
each intermediate result can be read or replaced (``hooks``), which chapter 07 uses for the
memory forecast and for activation patching. Nothing here is specific to a task: the model of
the customer's documents and the model of modular addition are the same class with two configs.

>>> import torch
>>> from lab.model.gpt import GPT, GPTConfig
>>> model = GPT(GPTConfig(vocab=256, d_model=32, n_layers=2, n_heads=4, max_seq=16))
>>> model(torch.zeros(1, 8, dtype=torch.long)).logits.shape
torch.Size([1, 8, 256])

Hook points, read or replaced through ``hooks={name: fn}`` where ``fn(tensor) -> tensor | None``:
``embed``, ``block{i}.attn_pattern``, ``block{i}.attn_heads`` (each head's output before the
output projection), ``block{i}.attn_out``, ``block{i}.resid_mid``, ``block{i}.mlp_hidden``,
``block{i}.mlp_out``, ``block{i}.resid_post``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import nn

Hooks = dict[str, Callable[[torch.Tensor], torch.Tensor | None]]


@dataclass(frozen=True)
class GPTConfig:
    """The shape of a model. ``d_ff`` 0 means the usual size: 8/3 of ``d_model`` for SwiGLU,
    rounded up to a multiple of 32, and 4 times ``d_model`` for ReLU."""

    vocab: int
    d_model: int
    n_layers: int
    n_heads: int
    max_seq: int
    n_kv_heads: int = 0  # 0: as many as n_heads (multi-head attention); fewer: grouped-query
    d_ff: int = 0
    norm: str = "rms"  # "rms" or "none"
    mlp: str = "swiglu"  # "swiglu" or "relu"
    pos: str = "rope"  # "rope" or "learned"
    rope_base: float = 10_000.0
    tie_embeddings: bool = False
    bias: bool = False
    # "small": std 0.02 as in GPT-2, learned positions start at zero; "scaled": std
    # 1/sqrt(d_model) for every matrix, 1/sqrt(vocab) for the unembedding
    init: str = "small"

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_heads(self) -> int:
        return self.n_kv_heads or self.n_heads

    @property
    def hidden(self) -> int:
        if self.d_ff:
            return self.d_ff
        if self.mlp == "swiglu":
            return 32 * math.ceil(8 * self.d_model / 3 / 32)
        return 4 * self.d_model

    def to_dict(self) -> dict:
        return asdict(self)


class RMSNorm(nn.Module):
    """x / rms(x) * weight: LayerNorm without the mean and without the bias."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def rope_tables(d_head: int, max_seq: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of position times frequency, shape ``(max_seq, d_head / 2)``."""
    freqs = base ** (-torch.arange(0, d_head, 2, dtype=torch.float64) / d_head)
    angles = torch.outer(torch.arange(max_seq, dtype=torch.float64), freqs)
    return angles.cos().float(), angles.sin().float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each pair of dimensions (first half, second half) by its position's angle.

    ``x`` has shape ``(batch, heads, seq, d_head)``; ``cos`` and ``sin`` ``(seq, d_head / 2)``.
    The dot product of a rotated query and a rotated key depends only on their distance.
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        d, h, kv, dh = cfg.d_model, cfg.n_heads, cfg.kv_heads, cfg.d_head
        self.q = nn.Linear(d, h * dh, bias=cfg.bias)
        self.k = nn.Linear(d, kv * dh, bias=cfg.bias)
        self.v = nn.Linear(d, kv * dh, bias=cfg.bias)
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
        q = self.q(x).view(b, s, cfg.n_heads, cfg.d_head).transpose(1, 2)
        k = self.k(x).view(b, s, cfg.kv_heads, cfg.d_head).transpose(1, 2)
        v = self.v(x).view(b, s, cfg.kv_heads, cfg.d_head).transpose(1, 2)
        if rope is not None:
            cos, sin = rope[0][start : start + s], rope[1][start : start + s]
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:  # keys and values of the earlier positions, computed once
            k, v = torch.cat([cache[0], k], dim=2), torch.cat([cache[1], v], dim=2)
        new_cache = (k, v)
        if cfg.kv_heads != cfg.n_heads:  # grouped-query: each key/value head serves a group
            k = k.repeat_interleave(cfg.n_heads // cfg.kv_heads, dim=1)
            v = v.repeat_interleave(cfg.n_heads // cfg.kv_heads, dim=1)
        t = k.shape[2]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(cfg.d_head)
        # causal: query at position start+i sees keys 0 .. start+i
        mask = torch.ones(s, t, dtype=torch.bool, device=x.device).tril(diagonal=t - s)
        scores = scores.masked_fill(~mask, float("-inf"))
        pattern = hook("attn_pattern", scores.softmax(dim=-1))
        heads = hook("attn_heads", pattern @ v)  # (batch, heads, seq, d_head)
        out = self.o(heads.transpose(1, 2).reshape(b, s, cfg.n_heads * cfg.d_head))
        return out, new_cache


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.kind = cfg.mlp
        if cfg.mlp == "swiglu":
            self.gate = nn.Linear(cfg.d_model, cfg.hidden, bias=cfg.bias)
        self.up = nn.Linear(cfg.d_model, cfg.hidden, bias=cfg.bias)
        self.down = nn.Linear(cfg.hidden, cfg.d_model, bias=cfg.bias)

    def forward(self, x: torch.Tensor, hook: Callable[[str, torch.Tensor], torch.Tensor]):
        hidden = F.silu(self.gate(x)) * self.up(x) if self.kind == "swiglu" else F.relu(self.up(x))
        return self.down(hook("mlp_hidden", hidden))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        norm = RMSNorm if cfg.norm == "rms" else (lambda _d: nn.Identity())
        self.norm1, self.attn = norm(cfg.d_model), Attention(cfg)
        self.norm2, self.mlp = norm(cfg.d_model), MLP(cfg)


@dataclass
class Output:
    logits: torch.Tensor
    cache: list[tuple[torch.Tensor, torch.Tensor]]


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads or cfg.n_heads % cfg.kv_heads:
            raise ValueError("d_model must split into n_heads, n_heads into n_kv_heads")
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab, cfg.d_model)
        if cfg.pos == "learned":
            self.pos = nn.Parameter(torch.zeros(cfg.max_seq, cfg.d_model))
        else:
            cos, sin = rope_tables(cfg.d_head, cfg.max_seq, cfg.rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.d_model) if cfg.norm == "rms" else nn.Identity()
        self.unembed = nn.Linear(cfg.d_model, cfg.vocab, bias=False)
        if cfg.tie_embeddings:
            self.unembed.weight = self.embed.weight
        self.apply(self._init)
        if cfg.pos == "learned" and cfg.init == "scaled":
            nn.init.normal_(self.pos, std=cfg.d_model**-0.5)

    def _init(self, m: nn.Module) -> None:
        std = 0.02
        if self.cfg.init == "scaled":
            std = self.cfg.vocab**-0.5 if m is self.unembed else self.cfg.d_model**-0.5
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=std)

    def forward(
        self,
        idx: torch.Tensor,
        cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        hooks: Hooks | None = None,
    ) -> Output:
        """Logits for every position of ``idx`` (batch, seq). With ``cache`` the positions
        continue after the cached ones, and only the new tokens are computed."""
        cfg, hooks = self.cfg, hooks or {}
        start = cache[0][0].shape[2] if cache else 0
        if start + idx.shape[1] > cfg.max_seq:
            raise ValueError(f"sequence of {start + idx.shape[1]} exceeds max_seq {cfg.max_seq}")

        def at(prefix: str) -> Callable[[str, torch.Tensor], torch.Tensor]:
            def hook(name: str, x: torch.Tensor) -> torch.Tensor:
                fn = hooks.get(f"{prefix}{name}")
                if fn is None:
                    return x
                y = fn(x)
                return x if y is None else y

            return hook

        x = self.embed(idx)
        if cfg.pos == "learned":
            x = x + self.pos[start : start + idx.shape[1]]
        x = at("")("embed", x)
        rope = (self.rope_cos, self.rope_sin) if cfg.pos == "rope" else None
        new_cache = []
        for i, block in enumerate(self.blocks):
            hook = at(f"block{i}.")
            a, kv = block.attn(block.norm1(x), start, rope, cache[i] if cache else None, hook)
            new_cache.append(kv)
            x = hook("resid_mid", x + hook("attn_out", a))
            x = hook("resid_post", x + hook("mlp_out", block.mlp(block.norm2(x), hook)))
        return Output(self.unembed(self.norm(x)), new_cache)

    def n_params(self) -> int:
        """Parameters, each shared tensor counted once (a tied unembedding is the embedding)."""
        return sum(p.numel() for p in self.parameters())
