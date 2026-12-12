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
        raise NotImplementedError

    @property
    def kv_heads(self) -> int:
        raise NotImplementedError

    @property
    def hidden(self) -> int:
        raise NotImplementedError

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
