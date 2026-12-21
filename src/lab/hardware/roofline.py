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
    return min(acc.flops[fmt], intensity * acc.bandwidth)


def bound_seconds(acc: Accelerator, flops: float, nbytes: float, fmt: str = "bf16") -> float:
    """The least time a kernel can take: arithmetic and memory traffic overlap perfectly."""
    return max(flops / acc.flops[fmt], nbytes / acc.bandwidth)


def matmul_flops(m: int, n: int, k: int) -> float:
    """``(m x k) @ (k x n)``: one multiply and one add per term of every output."""
    return 2.0 * m * n * k


def matmul_bytes(m: int, n: int, k: int, fmt: str = "bf16") -> float:
    """Read both inputs once, write the output once (the least traffic any kernel can have)."""
    return BYTES[fmt] * (m * k + k * n + m * n)


def matmul_intensity(m: int, n: int, k: int, fmt: str = "bf16") -> float:
    return matmul_flops(m, n, k) / matmul_bytes(m, n, k, fmt)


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
        return batch * (2 * self.matmul_params + context * self.attn_flops_per_position)

    def step_bytes(self, batch: int, context: int) -> float:
        cache = batch * context * self.kv_bytes_per_token
        return self.weight_bytes + cache + 2 * batch * self.state_bytes


def qwen35_2b(fmt: str = "bf16") -> DecodeShape:
    """Qwen3.5-2B's text model (``config.json`` of the revision chapter 10 trained): width
    2,048, 24 layers, of which every fourth uses full attention (8 query heads with an output
    gate, 2 key-value heads of width 256) and the rest a Gated DeltaNet (16 heads of 128, a
    state of 128 x 128 per head kept in fp32), an MLP of 6,144, and a vocabulary of 248,320
    whose unembedding is tied to the embedding."""
    d, ff, layers, full = 2048, 6144, 24, 6
    linear = layers - full
    mlp = 3 * d * ff
    attn = d * (8 * 256 * 2) + 2 * d * (2 * 256) + (8 * 256) * d  # q with gate, k, v, o
    delta = d * (3 * 2048) + d * 2048 + 2 * d * 16 + 2048 * d  # qkv, z, a and b, out
    head = 248_320 * d
    matmul = layers * mlp + full * attn + linear * delta + head
    kv = 2 * full * 2 * 256 * BYTES[fmt]
    state = linear * (16 * 128 * 128 * 4 + 6144 * 4 * BYTES[fmt])  # fp32 state, conv inputs
    return DecodeShape(
        "Qwen3.5-2B",
        matmul_params=matmul,
        weight_bytes=matmul * BYTES[fmt],
        kv_bytes_per_token=kv,
        state_bytes=state,
        attn_flops_per_position=full * 2 * 2 * 8 * 256,
        source="https://huggingface.co/Qwen/Qwen3.5-2B (config.json)",
    )


def gpt_shape(cfg, fmt: str = "bf16") -> DecodeShape:
    """The lab's own GPT (``lab.model.gpt``), from its config."""
    from lab.model.count import matmul_params

    m = matmul_params(cfg)
    return DecodeShape(
        f"GPT d{cfg.n_layers}",
        matmul_params=m,
        weight_bytes=m * BYTES[fmt],
        kv_bytes_per_token=2 * cfg.n_layers * cfg.kv_heads * cfg.d_head * BYTES[fmt],
        state_bytes=0.0,
        attn_flops_per_position=cfg.n_layers * 2 * 2 * cfg.n_heads * cfg.d_head,
    )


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
    flops, nbytes = shape.step_flops(batch, context), shape.step_bytes(batch, context)
    t_compute, t_memory = flops / acc.flops[fmt], nbytes / acc.bandwidth
    seconds = max(t_compute, t_memory)
    return DecodeBound(
        batch,
        context,
        seconds,
        batch / seconds,
        "memory" if t_memory >= t_compute else "compute",
        flops / nbytes,
    )


def fits(
    acc: Accelerator, shape: DecodeShape, batch: int, context: int, reserve: float = 0.1
) -> bool:
    """Weights, caches and states of ``batch`` sequences fit into ``1 - reserve`` of the memory."""
    need = shape.weight_bytes + batch * (context * shape.kv_bytes_per_token + shape.state_bytes)
    return need <= (1 - reserve) * acc.memory_gb * 1e9


def max_batch(acc: Accelerator, shape: DecodeShape, context: int, reserve: float = 0.1) -> int:
    free = (1 - reserve) * acc.memory_gb * 1e9 - shape.weight_bytes
    return max(0, int(free // (context * shape.kv_bytes_per_token + shape.state_bytes)))


def usd_per_million_tokens(
    acc: Accelerator,
    shape: DecodeShape,
    context: int,
    batch: int | None = None,
    spot: bool = False,
    fmt: str = "bf16",
) -> float | None:
    """The lower bound of generated tokens' cost: the chip's price over the roofline's tokens per
    second, at the largest batch that fits (or ``batch``), fully used, every hour of the day.
    A calculation that every real system stays above."""
    price = price_per_chip(acc, spot)
    if price is None:
        return None
    b = batch if batch is not None else max_batch(acc, shape, context)
    if b < 1:
        return None
    rate = decode_step(acc, shape, b, context, fmt).tokens_per_second
    return price / 3600 / rate * 1e6
