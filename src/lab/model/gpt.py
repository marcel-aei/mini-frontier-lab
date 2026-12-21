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

Chapter 09 adds options that its ablations switch on, each off by default so that the models of
chapters 07 and 08 stay as they were: normalized queries and keys and a soft cap on the logits
(stability), multi-head latent attention (``lab.model.mla``), a mixture of experts in place of
the MLP (``lab.model.moe``), position interpolation for longer contexts, and PyTorch's fused
attention kernel for speed.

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
    # chapter 09: stability, attention, experts, context, speed (all off by default)
    qk_norm: bool = False  # RMS-normalize each head's queries and keys before the scores
    softcap: float = 0.0  # > 0: logits = softcap * tanh(logits / softcap)
    kv_latent: int = 0  # > 0: multi-head latent attention with a latent of this width
    rope_dim: int = 0  # multi-head latent attention: width of the shared rotary key, 0 = d_head/2
    n_experts: int = 0  # > 0: a mixture of this many experts in place of the MLP
    top_k: int = 2  # experts per token
    expert_hidden: int = 0  # width of one expert, 0 = hidden / top_k (active MLP as the dense one)
    rope_interp: float = 1.0  # position interpolation: positions divided by this factor
    sdpa: bool = False  # PyTorch's fused attention when no hook reads the pattern

    @property
    def d_head(self) -> int:
        raise NotImplementedError

    @property
    def kv_heads(self) -> int:
        raise NotImplementedError

    @property
    def hidden(self) -> int:
        raise NotImplementedError

    @property
    def rotary_dim(self) -> int:
        """Width rotated by RoPE: the head, or the shared rotary key of latent attention."""
        if self.kv_latent:
            return self.rope_dim or self.d_head // 2
        return self.d_head

    @property
    def expert_size(self) -> int:
        return self.expert_hidden or max(1, self.hidden // self.top_k)

    def to_dict(self) -> dict:
        raise NotImplementedError


class RMSNorm(nn.Module):
    """x / rms(x) * weight: LayerNorm without the mean and without the bias."""

    def __init__(self, d: int, eps: float = 1e-6):
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def rope_tables(d_head: int, max_seq: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin of position times frequency, shape ``(max_seq, d_head / 2)``."""
    raise NotImplementedError


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate each pair of dimensions (first half, second half) by its position's angle.

    ``x`` has shape ``(batch, heads, seq, d_head)``; ``cos`` and ``sin`` ``(seq, d_head / 2)``.
    The dot product of a rotated query and a rotated key depends only on their distance.
    """
    raise NotImplementedError


class Attention(nn.Module):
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


def attend(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    fused: bool,
    hook: Callable[[str, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Causal softmax attention of queries ``(b, h, s, d)`` over keys ``(b, h, t, d)``.

    Written out, the pattern passes the ``attn_pattern`` hook. ``fused`` hands the same
    computation to PyTorch's kernel, which never stores the ``s x t`` pattern; it is used only
    when no hook asks for the pattern."""
    s, t = q.shape[2], k.shape[2]
    if fused and getattr(hook, "quiet", False):
        if s == t:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        mask = torch.ones(s, t, dtype=torch.bool, device=q.device).tril(diagonal=t - s)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    # causal: query at position start+i sees keys 0 .. start+i
    mask = torch.ones(s, t, dtype=torch.bool, device=q.device).tril(diagonal=t - s)
    scores = scores.masked_fill(~mask, float("-inf"))
    pattern = hook("attn_pattern", scores.softmax(dim=-1))
    return pattern @ v


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        raise NotImplementedError

    def forward(self, x: torch.Tensor, hook: Callable[[str, torch.Tensor], torch.Tensor]):
        raise NotImplementedError


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        raise NotImplementedError


@dataclass
class Output:
    logits: torch.Tensor
    cache: list[tuple[torch.Tensor, torch.Tensor]]


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        raise NotImplementedError

    def _init(self, m: nn.Module) -> None:
        raise NotImplementedError

    def forward(
        self,
        idx: torch.Tensor,
        cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        hooks: Hooks | None = None,
    ) -> Output:
        """Logits for every position of ``idx`` (batch, seq). With ``cache`` the positions
        continue after the cached ones, and only the new tokens are computed."""
        raise NotImplementedError

    def n_params(self) -> int:
        """Parameters, each shared tensor counted once (a tied unembedding is the embedding)."""
        raise NotImplementedError
