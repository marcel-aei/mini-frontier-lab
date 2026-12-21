"""fp8 in training: eight-bit matrix multiplications with a scale per tensor, emulated on a CPU.

An fp8 number has 4 exponent bits and 3 mantissa bits (e4m3, largest value 448) or 5 and 2
(e5m2, largest 57,344, used for gradients, which span a wider range). Neither can hold the
weights of a small model as they are: a weight of 0.001 is below e4m3's smallest subnormal
(about 0.002) and becomes zero. fp8 training therefore divides each tensor by a *scale* chosen
from its largest absolute value (``amax``) before the cast, so that the tensor fills the format's
range, and multiplies the product by the scales afterwards. The products are accumulated in fp32
inside the matrix unit; the master weights and the optimizer stay in fp32.

``Fp8Linear`` does exactly this with PyTorch's fp8 dtypes on a CPU: inputs and weights rounded to
e4m3, the output's gradient to e5m2, every product summed in fp32. It is slower than a plain
matmul on a CPU (the rounding is the point, not the speed); on an H100 the same arithmetic runs
on fp8 matrix units at twice the bf16 rate (``lab.hardware.bench.matmul_fp8``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2


def quantize(x: torch.Tensor, dtype: torch.dtype, scaled: bool = True) -> torch.Tensor:
    """``x`` rounded to an fp8 format and back to fp32, with one scale per tensor (``scaled``)
    or none."""
    raise NotImplementedError


class _Fp8MatMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, scaled):
        raise NotImplementedError

    @staticmethod
    def backward(ctx, g):
        raise NotImplementedError


class Fp8Linear(nn.Module):
    """A linear layer whose three matrix multiplications (forward, and the two of the backward
    pass) see fp8 operands; holds the original layer's fp32 weight."""

    def __init__(self, linear: nn.Linear, scaled: bool = True):
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def to_fp8(model: nn.Module, scaled: bool = True) -> nn.Module:
    """Replace every linear layer inside the blocks with ``Fp8Linear``; the embedding and the
    unembedding stay in full precision, as fp8 recipes keep them."""
    raise NotImplementedError


def underflow(x: torch.Tensor, dtype: torch.dtype = E4M3, scaled: bool = False) -> float:
    """The share of nonzero values of ``x`` that become zero in the format."""
    raise NotImplementedError
