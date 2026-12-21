"""FLOPs and memory of a transformer: the forecast from the config, and the measurement.

The forecast is arithmetic on the config. The measurement asks PyTorch: ``FlopCounterMode``
counts every matrix multiplication that runs, and a ``saved_tensors_hooks`` context sees every
tensor that autograd keeps for the backward pass. Chapter 07's checkpoint asks that both agree.

>>> from lab.model.gpt import GPTConfig
>>> cfg = GPTConfig(vocab=256, d_model=128, n_layers=4, n_heads=4, max_seq=256)
>>> param_count(cfg)
869504
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from lab.model.gpt import GPT, GPTConfig

FP32 = 4
INT64 = 8


def matmul_params(cfg: GPTConfig) -> int:
    """Weights that multiply a token's vector: attention, MLP and the unembedding (also when it
    is tied to the embedding, which is a lookup and multiplies nothing)."""
    raise NotImplementedError


def param_count(cfg: GPTConfig) -> int:
    """All parameters, the forecast that ``GPT.n_params`` measures."""
    raise NotImplementedError


def forward_flops(cfg: GPTConfig, batch: int, seq: int) -> int:
    """FLOPs of one forward pass over ``batch`` sequences of ``seq`` tokens.

    Two per weight of every matrix multiplication and token (a multiply and an add), plus
    attention: ``q k^T`` and ``pattern v`` each cost ``2 seq d`` per token and layer. The
    implementation computes the full ``seq x seq`` matrix and masks it, as a plain kernel does.
    Biases, norms and activations are left out: they cost a few FLOPs per element, not per
    weight, and ``FlopCounterMode`` does not count them either.
    """
    raise NotImplementedError


def train_flops(cfg: GPTConfig, batch: int, seq: int) -> int:
    """Forward and backward: the backward pass computes two products for every one of the
    forward pass, the gradient of the input and the gradient of the weight."""
    raise NotImplementedError


def activation_bytes(cfg: GPTConfig, batch: int, seq: int) -> int:
    """Bytes that autograd keeps between the forward and the backward pass, in fp32.

    Counted per op of ``lab.model.gpt``, per token and layer: an RMSNorm keeps its input, the
    inverse rms, the normalized input and its output (``3 d + 1``; without a norm only the
    output, ``d``); attention keeps q, k, v and the concatenated heads (``4 d``, keys and values
    after the grouped-query repeat) and the pattern (``n_heads * seq``); the MLP keeps the gate,
    its SiLU, the up projection and their product (``4 hidden``), ReLU only its output. Per layer
    also the causal mask, one byte per entry. At the end: the token ids and targets (8 bytes
    each), the final norm, the logits after log-softmax, and the loss.
    """
    raise NotImplementedError


def state_bytes(cfg: GPTConfig, optimizer: str = "adamw", bytes_per: int = FP32) -> dict:
    """Weights, gradients and optimizer state: AdamW keeps two moments per parameter."""
    raise NotImplementedError


def kv_cache_bytes(cfg: GPTConfig, batch: int, seq: int, bytes_per: int = FP32) -> int:
    """Keys and values of every layer and position: ``2 * layers * kv_heads * d_head``."""
    raise NotImplementedError


def _loss(model: GPT, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


def measure_flops(model: GPT, x: torch.Tensor, y: torch.Tensor, train: bool = True) -> int:
    """FLOPs counted by PyTorch for a forward pass, with ``train`` also the backward pass."""
    raise NotImplementedError


def measure_activation_bytes(model: GPT, x: torch.Tensor, y: torch.Tensor) -> int:
    """Bytes of every tensor autograd saves during one forward pass, each storage counted once,
    the model's own weights and buffers left out."""
    raise NotImplementedError


def measure_state_bytes(model: GPT, x: torch.Tensor, y: torch.Tensor) -> dict:
    """Weights, gradients and AdamW state after one real optimizer step."""
    raise NotImplementedError


@dataclass(frozen=True)
class Forecast:
    """Forecast and measurement side by side, in bytes or FLOPs."""

    name: str
    forecast: int
    measured: int

    @property
    def error(self) -> float:
        raise NotImplementedError


def compare(cfg: GPTConfig, batch: int, seq: int, seed: int = 0) -> list[Forecast]:
    """Every forecast of this module against its measurement on a fresh model."""
    raise NotImplementedError
