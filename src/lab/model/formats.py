"""Number formats: how many bits a weight needs, and what fewer bits cost in accuracy.

A floating-point format splits its bits into a sign, an exponent (the range) and a mantissa (the
precision). bf16 keeps the exponent of fp32 and gives up precision; fp16 keeps more precision
and gives up range; the two fp8 formats split eight bits either way. Integer formats store one
scale per row (or per group) and a few bits per weight.

>>> fmt = FORMATS["bf16"]
>>> fmt.bits, fmt.mantissa
(16, 7)
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch

from lab.model.gpt import GPT


@dataclass(frozen=True)
class Format:
    name: str
    bits: int
    exponent: int  # bits of the exponent, 0 for integers
    mantissa: int  # bits after the point, the value bits for integers
    dtype: torch.dtype | None  # None: an integer format with a scale per row

    @property
    def max(self) -> float:
        if self.dtype is None:
            return float(2 ** (self.bits - 1) - 1)
        return float(torch.finfo(self.dtype).max)

    @property
    def smallest_normal(self) -> float:
        return float(torch.finfo(self.dtype).tiny) if self.dtype is not None else 1.0

    @property
    def eps(self) -> float:
        """The gap between 1 and the next number: the relative rounding step."""
        return float(torch.finfo(self.dtype).eps) if self.dtype is not None else 1.0


FORMATS = {
    "fp32": Format("fp32", 32, 8, 23, torch.float32),
    "bf16": Format("bf16", 16, 8, 7, torch.bfloat16),
    "fp16": Format("fp16", 16, 5, 10, torch.float16),
    "fp8 e4m3": Format("fp8 e4m3", 8, 4, 3, torch.float8_e4m3fn),
    "fp8 e5m2": Format("fp8 e5m2", 8, 5, 2, torch.float8_e5m2),
    "int8": Format("int8", 8, 0, 7, None),
    "int4": Format("int4", 4, 0, 3, None),
}


def round_trip(x: torch.Tensor, name: str, group: int = 0) -> torch.Tensor:
    """``x`` stored in a format and read back as fp32.

    fp8 gets one scale per tensor that maps its largest value to the format's maximum, as fp8
    training and inference do; without it most weights of a small model would fall below the
    smallest normal number. Integer formats get one scale per row, or per ``group`` consecutive
    values of a row.
    """
    fmt = FORMATS[name]
    if fmt.dtype is not None and fmt.bits >= 16:
        return x.to(fmt.dtype).float()
    if fmt.dtype is not None:  # fp8 with a per-tensor scale
        scale = x.abs().max().clamp_min(1e-12) / fmt.max
        return (x / scale).to(fmt.dtype).float() * scale
    rows = (
        x.reshape(-1, group)
        if group
        else x.reshape(x.shape[0], -1)
        if x.dim() > 1
        else x.reshape(1, -1)
    )
    scale = rows.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / fmt.max
    q = (rows / scale).round().clamp(-fmt.max, fmt.max)
    return (q * scale).reshape(x.shape)


def relative_error(x: torch.Tensor, name: str, group: int = 0) -> float:
    """Norm of the rounding error over the norm of ``x``."""
    return ((round_trip(x, name, group) - x).norm() / x.norm()).item()


def model_error(model: GPT, name: str, group: int = 0) -> float:
    """Relative rounding error over all weight matrices of a model, each rounded as
    ``quantized`` rounds it (a scale per row or group of its own matrix)."""
    err = norm = 0.0
    for p in model.parameters():
        if p.dim() >= 2:
            g = group if p.shape[-1] % max(group, 1) == 0 else 0
            err += (round_trip(p.detach(), name, g) - p.detach()).pow(2).sum().item()
            norm += p.detach().pow(2).sum().item()
    return (err / norm) ** 0.5


def quantized(model: GPT, name: str, group: int = 0) -> GPT:
    """A copy of the model whose weight matrices, the embedding included, went through the
    format; the norm weights, which are vectors, stay in fp32 as they do in practice."""
    out = copy.deepcopy(model)
    with torch.no_grad():
        for p in out.parameters():
            if p.dim() >= 2:
                p.copy_(round_trip(p, name, group if p.shape[-1] % max(group, 1) == 0 else 0))
    return out


def bytes_per_weight(name: str, group: int = 0) -> float:
    """Storage per weight, with one fp16 scale per group for the integer formats."""
    fmt = FORMATS[name]
    if fmt.dtype is not None or not group:
        return fmt.bits / 8
    return fmt.bits / 8 + 2 / group


def running_sum(values: torch.Tensor, dtype: torch.dtype) -> float:
    """Add the values one by one in ``dtype``, as an accumulator of that width would."""
    total = torch.zeros((), dtype=dtype)
    for v in values.to(dtype):
        total = total + v
    return total.item()
