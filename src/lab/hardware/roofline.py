"""The roofline: how fast a kernel can run at most, from its FLOPs and the bytes it moves.

A kernel that does ``flops`` multiplications-and-adds on ``bytes`` read from and written to main
memory needs at least ``flops / peak`` seconds for the arithmetic and ``bytes / bandwidth`` for the
memory traffic. Both overlap, so the bound is the larger of the two. Divided by the bytes, the
attainable FLOP/s is

    attainable = min(peak, intensity * bandwidth),   intensity = flops / bytes.

Below the ridge point (``Accelerator.ridge``) a kernel is memory-bound, above it compute-bound.
Everything in this module is a calculation; ``lab.hardware.bench`` measures the same kernels.

Decoding one token per sequence is the case that matters most for the customer's model: every
step reads all weights once, whatever the batch, and does two FLOPs per weight per sequence. At a
batch of ``b`` its intensity is about ``b`` FLOPs per byte in bf16, far below every ridge point.
``DecodeShape`` holds what a decode step reads and computes; ``decode_step`` bounds its time.
"""

from __future__ import annotations

from dataclasses import dataclass

from lab.hardware.specs import Accelerator, price_per_chip

BYTES = {"fp32": 4, "bf16": 2, "fp8": 1, "int8": 1, "fp4": 0.5, "int4": 0.5}


def attainable(acc: Accelerator, intensity: float, fmt: str = "bf16") -> float:
    """FLOP/s the roofline allows at ``intensity`` FLOPs per byte."""
    raise NotImplementedError


def bound_seconds(acc: Accelerator, flops: float, nbytes: float, fmt: str = "bf16") -> float:
    """The least time a kernel can take: arithmetic and memory traffic overlap perfectly."""
    raise NotImplementedError


def matmul_flops(m: int, n: int, k: int) -> float:
    """``(m x k) @ (k x n)``: one multiply and one add per term of every output."""
    raise NotImplementedError


def matmul_bytes(m: int, n: int, k: int, fmt: str = "bf16") -> float:
    """Read both inputs once, write the output once (the least traffic any kernel can have)."""
    raise NotImplementedError


def matmul_intensity(m: int, n: int, k: int, fmt: str = "bf16") -> float:
    raise NotImplementedError


@dataclass(frozen=True)
class DecodeShape:
    """What one decode step of a model reads and computes, per the published config.

    ``matmul_params``: weights that multiply each new token's vector (attention, MLP, the
    unembedding; the embedding is a lookup). ``kv_bytes_per_token``: keys and values of one
    token in the layers that keep a cache. ``state_bytes``: the fixed state per sequence of the
    linear-attention layers, read and written every step. ``attn_flops_per_position``: FLOPs of
    the attention scores and weighted sum per cached position, per new token.
    """

    name: str
    matmul_params: float
    weight_bytes: float
    kv_bytes_per_token: float
    state_bytes: float
    attn_flops_per_position: float
    source: str = ""

    def step_flops(self, batch: int, context: int) -> float:
        raise NotImplementedError

    def step_bytes(self, batch: int, context: int) -> float:
        raise NotImplementedError


def qwen35_2b(fmt: str = "bf16") -> DecodeShape:
    """Qwen3.5-2B's text model (``config.json`` of the revision chapter 10 trained): width
    2,048, 24 layers, of which every fourth uses full attention (8 query heads with an output
    gate, 2 key-value heads of width 256) and the rest a Gated DeltaNet (16 heads of 128, a
    state of 128 x 128 per head kept in fp32), an MLP of 6,144, and a vocabulary of 248,320
    whose unembedding is tied to the embedding."""
    raise NotImplementedError


def gpt_shape(cfg, fmt: str = "bf16") -> DecodeShape:
    """The lab's own GPT (``lab.model.gpt``), from its config."""
    raise NotImplementedError


@dataclass(frozen=True)
class DecodeBound:
    batch: int
    context: int
    seconds: float  # per step, the bound
    tokens_per_second: float
    bound: str  # "memory" or "compute"
    intensity: float


def decode_step(
    acc: Accelerator, shape: DecodeShape, batch: int, context: int, fmt: str = "bf16"
) -> DecodeBound:
    """The roofline bound of one decode step of ``batch`` sequences at ``context`` tokens."""
    raise NotImplementedError


def fits(
    acc: Accelerator, shape: DecodeShape, batch: int, context: int, reserve: float = 0.1
) -> bool:
    """Weights, caches and states of ``batch`` sequences fit into ``1 - reserve`` of the memory."""
    raise NotImplementedError


def max_batch(acc: Accelerator, shape: DecodeShape, context: int, reserve: float = 0.1) -> int:
    raise NotImplementedError


def usd_per_million_tokens(
    acc: Accelerator,
    shape: DecodeShape,
    context: int,
    batch: int | None = None,
    fmt: str = "bf16",
) -> float | None:
    """The lower bound of generated tokens' cost: the chip's price over the roofline's tokens per
    second, at the largest batch that fits (or ``batch``), fully used, every hour of the day.
    A calculation that every real system stays above."""
    raise NotImplementedError
