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
    d, kv = cfg.d_model, cfg.kv_heads * cfg.d_head
    attn = 2 * d * d + 2 * d * kv  # q and o, k and v
    mlp = (3 if cfg.mlp == "swiglu" else 2) * d * cfg.hidden
    return cfg.n_layers * (attn + mlp) + d * cfg.vocab


def param_count(cfg: GPTConfig) -> int:
    """All parameters, the forecast that ``GPT.n_params`` measures."""
    d, kv = cfg.d_model, cfg.kv_heads * cfg.d_head
    norms = (2 * cfg.n_layers + 1) * d if cfg.norm == "rms" else 0
    pos = cfg.max_seq * d if cfg.pos == "learned" else 0
    bias = 0
    if cfg.bias:
        bias = cfg.n_layers * (2 * d + 2 * kv + (2 if cfg.mlp == "swiglu" else 1) * cfg.hidden + d)
    embed = 0 if cfg.tie_embeddings else cfg.vocab * d  # tied: the unembedding is this matrix
    return matmul_params(cfg) + norms + pos + bias + embed


def forward_flops(cfg: GPTConfig, batch: int, seq: int) -> int:
    """FLOPs of one forward pass over ``batch`` sequences of ``seq`` tokens.

    Two per weight of every matrix multiplication and token (a multiply and an add), plus
    attention: ``q k^T`` and ``pattern v`` each cost ``2 seq d`` per token and layer. The
    implementation computes the full ``seq x seq`` matrix and masks it, as a plain kernel does.
    Biases, norms and activations are left out: they cost a few FLOPs per element, not per
    weight, and ``FlopCounterMode`` does not count them either.
    """
    tokens = batch * seq
    return 2 * matmul_params(cfg) * tokens + cfg.n_layers * 4 * seq * cfg.d_model * tokens


def train_flops(cfg: GPTConfig, batch: int, seq: int) -> int:
    """Forward and backward: the backward pass computes two products for every one of the
    forward pass, the gradient of the input and the gradient of the weight."""
    return 3 * forward_flops(cfg, batch, seq)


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
    d, s = cfg.d_model, seq
    norm = 3 * d + 1 if cfg.norm == "rms" else d
    mlp = 4 * cfg.hidden if cfg.mlp == "swiglu" else cfg.hidden
    per_layer = 2 * norm + 4 * d + mlp + cfg.n_heads * s
    tokens = batch * seq
    layers = cfg.n_layers * (FP32 * per_layer * tokens + s * s)
    head = (FP32 * (norm + cfg.vocab) + 2 * INT64) * tokens + FP32
    return layers + head


def state_bytes(cfg: GPTConfig, optimizer: str = "adamw", bytes_per: int = FP32) -> dict:
    """Weights, gradients and optimizer state: AdamW keeps two moments per parameter."""
    n = param_count(cfg)
    moments = {"adamw": 2, "sgd": 0}[optimizer]
    return {"weights": n * bytes_per, "grads": n * bytes_per, "optimizer": moments * n * FP32}


def kv_cache_bytes(cfg: GPTConfig, batch: int, seq: int, bytes_per: int = FP32) -> int:
    """Keys and values of every layer and position: ``2 * layers * kv_heads * d_head``."""
    return 2 * cfg.n_layers * cfg.kv_heads * cfg.d_head * batch * seq * bytes_per


def _loss(model: GPT, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = model(x).logits
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))


def measure_flops(model: GPT, x: torch.Tensor, y: torch.Tensor, train: bool = True) -> int:
    """FLOPs counted by PyTorch for a forward pass, with ``train`` also the backward pass."""
    with FlopCounterMode(display=False) as counter:
        loss = _loss(model, x, y)
        if train:
            loss.backward()
    model.zero_grad(set_to_none=True)
    return counter.get_total_flops()


def measure_activation_bytes(model: GPT, x: torch.Tensor, y: torch.Tensor) -> int:
    """Bytes of every tensor autograd saves during one forward pass, each storage counted once,
    the model's own weights and buffers left out."""
    own = {t.untyped_storage().data_ptr() for t in [*model.parameters(), *model.buffers()]}
    saved: dict[int, int] = {}

    def pack(t: torch.Tensor) -> torch.Tensor:
        storage = t.untyped_storage()
        if storage.data_ptr() not in own:
            saved.setdefault(storage.data_ptr(), storage.nbytes())
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = _loss(model, x, y)
    del loss
    return sum(saved.values())


def measure_state_bytes(model: GPT, x: torch.Tensor, y: torch.Tensor) -> dict:
    """Weights, gradients and AdamW state after one real optimizer step."""
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    _loss(model, x, y).backward()
    opt.step()
    params = list(model.parameters())
    weights = sum(p.numel() * p.element_size() for p in params)
    grads = sum(p.grad.numel() * p.grad.element_size() for p in params if p.grad is not None)
    moments = sum(
        v.numel() * v.element_size()
        for state in opt.state.values()
        for k, v in state.items()
        if k in ("exp_avg", "exp_avg_sq")
    )
    model.zero_grad(set_to_none=True)
    return {"weights": weights, "grads": grads, "optimizer": moments}


@dataclass(frozen=True)
class Forecast:
    """Forecast and measurement side by side, in bytes or FLOPs."""

    name: str
    forecast: int
    measured: int

    @property
    def error(self) -> float:
        return (self.measured - self.forecast) / self.forecast


def compare(cfg: GPTConfig, batch: int, seq: int, seed: int = 0) -> list[Forecast]:
    """Every forecast of this module against its measurement on a fresh model."""
    torch.manual_seed(seed)
    model = GPT(cfg)
    x = torch.randint(0, cfg.vocab, (batch, seq))
    y = torch.randint(0, cfg.vocab, (batch, seq))
    state = state_bytes(cfg)
    measured_state = measure_state_bytes(model, x, y)
    rows = [
        Forecast("parameters", param_count(cfg), model.n_params()),
        Forecast(
            "forward FLOPs", forward_flops(cfg, batch, seq), measure_flops(model, x, y, False)
        ),
        Forecast("training FLOPs", train_flops(cfg, batch, seq), measure_flops(model, x, y)),
        *(Forecast(f"{k} bytes", state[k], measured_state[k]) for k in state),
        Forecast(
            "activation bytes",
            activation_bytes(cfg, batch, seq),
            measure_activation_bytes(model, x, y),
        ),
    ]
    return rows
