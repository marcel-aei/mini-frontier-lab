"""How long a step takes, as a function of what it computes: the simulator's model of the GPU.

The roofline of chapter 12 says what a step has to cost. Every step reads the weights once,
whatever it computes, so a step has a fixed part. Each new token adds its multiplications with
the weights, and each cached token a decoding sequence attends to adds its bytes of keys and
values. A prefill adds its attention's query-key pairs. Written as a sum,

    seconds = fixed + per_prefill_token * prefill_tokens + per_prefill * prefill_seqs
              + per_decode * decode_seqs + per_context * decode_context + per_pair * prefill_pairs
              + per_padded * decode_padded + per_group * decode_groups,

with every coefficient at least zero. ``fit`` finds the coefficients from measured steps by
non-negative least squares; ``roofline`` writes them down from a datasheet instead.

The model is linear on purpose: a decode step on a GPU takes about the same time for one
sequence or a hundred (chapter 12's lesson 12.4), and the fit says so by putting the time into
``fixed``. Where the GPU becomes busy, the per-token terms take over.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np

from lab.serve.engine import StepShape

TERMS = ("fixed", "per_prefill_token", "per_prefill", "per_decode", "per_context", "per_pair",
         "per_padded", "per_group")  # fmt: skip


def features(shape: StepShape) -> list[float]:
    return [1.0, shape.prefill_tokens, shape.prefill_seqs, shape.decode_seqs,
            shape.decode_context, shape.prefill_pairs, shape.decode_padded,
            shape.decode_groups]  # fmt: skip


@dataclass(frozen=True)
class StepTime:
    fixed: float
    per_prefill_token: float
    per_prefill: float
    per_decode: float
    per_context: float
    per_pair: float
    per_padded: float = 0.0  # per slot of the decoders' padded gather (``StepShape.decode_padded``)
    per_group: float = (
        0.0  # per group of decoders, each its own gather (``StepShape.decode_groups``)
    )
    name: str = ""

    def seconds(self, shape: StepShape) -> float:
        return float(np.dot([getattr(self, t) for t in TERMS], features(shape)))

    def to_dict(self) -> dict:
        return asdict(self)


def nnls(a: np.ndarray, b: np.ndarray, iterations: int = 100) -> np.ndarray:
    """Least squares with every coefficient at least zero (active set: drop the most negative
    coefficient and solve again until none is negative)."""
    active = np.ones(a.shape[1], dtype=bool)
    x = np.zeros(a.shape[1])
    for _ in range(iterations):
        x[:] = 0.0
        sol, *_ = np.linalg.lstsq(a[:, active], b, rcond=None)
        x[active] = sol
        if (x >= 0).all():
            return x
        worst = np.argmin(np.where(active, x, np.inf))
        active[worst] = False
    return np.clip(x, 0, None)


def fit(shapes: Sequence[StepShape], seconds: Sequence[float], name: str = "") -> StepTime:
    """The step-time model that fits measured steps best in relative error: each step's equation
    is divided by its measured time, so that a 5 ms step counts as much as a 500 ms one."""
    a = np.array([features(s) for s in shapes], dtype=float)
    b = np.asarray(seconds, dtype=float)
    w = 1.0 / np.maximum(b, 1e-9)
    coef = nnls(a * w[:, None], b * w)
    return StepTime(*coef.tolist(), name=name)


def relative_errors(model: StepTime, shapes: Sequence[StepShape], seconds: Sequence[float]):
    pred = np.array([model.seconds(s) for s in shapes])
    return pred / np.asarray(seconds) - 1


def roofline(acc, shape, fmt: str = "bf16") -> StepTime:
    """The bound from a datasheet (``lab.hardware.specs.Accelerator``) and a model's
    ``lab.hardware.roofline.DecodeShape``: the weights read once per step, two FLOPs per
    parameter and token, the cache's bytes per decoded context token, four FLOPs per query-key
    pair and head width (``attn_flops_per_position``). A calculation, not a measurement: it adds
    the time of the bytes and of the FLOPs where the roofline takes the larger of the two, so it
    is at most twice the roofline's bound."""
    per_token = 2 * shape.matmul_params / acc.flops[fmt]
    return StepTime(
        fixed=shape.weight_bytes / acc.bandwidth,
        per_prefill_token=per_token,
        per_prefill=0.0,
        per_decode=per_token + 2 * shape.state_bytes / acc.bandwidth,
        per_context=shape.kv_bytes_per_token / acc.bandwidth,
        per_pair=shape.attn_flops_per_position / acc.flops[fmt],
        name=f"roofline {shape.name} on {acc.name}",
    )


def transfer(model: StepTime, shape, src, dst, fmt: str = "bf16") -> StepTime:
    """``model``, measured on accelerator ``src``, carried over to ``dst`` (a calculation): the
    part of the fixed time that reads the weights scales with the memory bandwidth, the rest of
    it (launching kernels, the host's work) and the time per prefill stay; the time per prefill
    token and per query-key pair scale with the matrix throughput, the time per decoding
    sequence and per context token with the bandwidth. ``shape`` is the model's
    ``lab.hardware.roofline.DecodeShape``."""
    bw, fl = src.bandwidth / dst.bandwidth, src.flops[fmt] / dst.flops[fmt]
    weights = shape.weight_bytes / src.bandwidth
    host = max(model.fixed - weights, 0.0)
    return StepTime(
        fixed=host + min(weights, model.fixed) * bw,
        per_prefill_token=model.per_prefill_token * fl,
        per_prefill=model.per_prefill,
        per_decode=model.per_decode * bw,
        per_context=model.per_context * bw,
        per_pair=model.per_pair * fl,
        per_padded=model.per_padded * bw,
        per_group=model.per_group,
        name=f"{model.name} carried over to {dst.name}",
    )
