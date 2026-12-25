"""Weights in fewer bits: integers with a scale per group, FP8, and GPTQ, which lets the
calibration data decide where the rounding error may go.

A step of the decoder reads every weight once (chapter 12), so a weight in 4 bits instead of 16
is a quarter of the bytes. What it costs is rounding: a symmetric integer format with ``bits``
bits replaces ``w`` by ``scale * q`` with ``q`` an integer in ``[-2^(bits-1), 2^(bits-1) - 1]``.
The scale is set by the largest weight it has to cover, so one outlier makes the grid coarse for
all weights that share its scale. ``group`` weights along the input dimension share one: a
smaller group confines an outlier, and stores more scales (``bits_per_weight``).

* ``round_groups``: the integers and their scales (RTN, round to nearest);
* ``fp8``: the float format e4m3 with one scale per tensor, whose grid is fine near zero;
* ``gptq``: the same integer grid, but after rounding a column the not yet rounded columns are
  moved to compensate the error it makes on the layer's recorded inputs (Frantar et al.);
* ``pack``: the integers as the dense 32-bit words a production engine loads.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Scheme:
    """A weight format. ``group`` 0: one scale per row (output channel). ``method``: ``rtn``,
    ``gptq`` or ``fp8`` (which ignores ``bits`` and ``group``)."""

    name: str
    bits: int = 4
    group: int = 128
    method: str = "rtn"

    def bits_per_weight(self, columns: int) -> float:
        """Stored bits per weight, a 16-bit scale per group included."""
        if self.method == "fp8":
            return 8.0
        return self.bits + 16.0 / (self.group or columns)


def _grouped(w: torch.Tensor, group: int) -> torch.Tensor:
    rows, cols = w.shape
    g = group or cols
    if cols % g:
        raise ValueError(f"{cols} columns are not a multiple of the group size {g}")
    return w.reshape(rows, cols // g, g)


def round_groups(w: torch.Tensor, bits: int, group: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``w`` (rows, columns) as integers and scales: q of ``w``'s shape, scale (rows, groups).

    The scale maps the largest magnitude of a group onto the middle of the last step
    (``2^(bits-1) - 0.5``): the positive side then ends half a step above its largest integer."""
    x = _grouped(w.float(), group)
    scale = x.abs().amax(-1).clamp_min(1e-9) / (2 ** (bits - 1) - 0.5)
    q = (x / scale[..., None]).round().clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    return q.reshape(w.shape).to(torch.int8), scale


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    x = q.reshape(q.shape[0], scale.shape[1], -1).float()
    return (x * scale[..., None]).reshape(q.shape)


FP8_MAX = 448.0  # the largest finite e4m3 value


def fp8(w: torch.Tensor) -> torch.Tensor:
    """``w`` rounded to e4m3 with one scale for the tensor, back in fp32."""
    scale = w.abs().max().float().clamp_min(1e-9) / FP8_MAX
    return (w.float() / scale).to(torch.float8_e4m3fn).float() * scale


def input_rounded(x: torch.Tensor, kind: str) -> torch.Tensor:
    """A layer's inputs (..., features) in 8 bits, ``fp8`` or ``int8``, one scale per token: the
    token's largest feature sets the grid of all the others."""
    top = x.abs().amax(-1, keepdim=True).float().clamp_min(1e-9)
    if kind == "fp8":
        scale = top / FP8_MAX
        return (x.float() / scale).to(torch.float8_e4m3fn).float() * scale
    scale = top / 127
    return (x.float() / scale).round() * scale


def rounded(w: torch.Tensor, scheme: Scheme, hessian: torch.Tensor | None = None) -> torch.Tensor:
    """``w`` as the scheme stores it, back in fp32: what the layer computes with."""
    if scheme.method == "fp8":
        return fp8(w)
    if scheme.method == "gptq":
        if hessian is None:
            raise ValueError("gptq needs the layer's recorded inputs (hessian)")
        return dequantize(*gptq(w, hessian, scheme.bits, scheme.group))
    return dequantize(*round_groups(w, scheme.bits, scheme.group))


def relative_error(w: torch.Tensor, w_hat: torch.Tensor) -> float:
    """``||w - w_hat|| / ||w||`` (Frobenius)."""
    w = w.float()
    return float((w - w_hat).norm() / w.norm())


def output_error(w: torch.Tensor, w_hat: torch.Tensor, hessian: torch.Tensor) -> float:
    """The relative error of the layer's output on the recorded inputs ``x``, from their second
    moment ``hessian = E[x x^T]``: ``sqrt(tr(D H D^T) / tr(W H W^T))`` with ``D = W - W_hat``."""
    w, d, h = w.float(), w.float() - w_hat, hessian.float()
    return float((((d @ h) * d).sum() / ((w @ h) * w).sum()).clamp_min(0).sqrt())


def gptq(w: torch.Tensor, hessian: torch.Tensor, bits: int, group: int = 0, damp: float = 0.01,
         block: int = 128) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Integers and scales like ``round_groups``, chosen to keep ``w @ x`` instead of ``w``.

    Rounding column ``i`` by ``e`` changes the output by ``e * x_i``. Where the inputs are
    correlated, later columns can cancel part of that: the least-squares correction is
    ``w_j -= e * U_ij / U_ii`` with ``U`` the upper Cholesky factor of the inverse Hessian. Columns
    are rounded left to right; a group's scale is set when the pass reaches it, from the weights
    as corrected so far. ``damp`` adds a share of the mean diagonal, for inputs seen too rarely."""
    x = w.float().clone()
    h = hessian.float().clone()
    rows, cols = x.shape
    g = group or cols
    if cols % g:
        raise ValueError(f"{cols} columns are not a multiple of the group size {g}")
    dead = h.diagonal() == 0  # an input that is always zero: its weight does not matter
    h[dead, dead] = 1.0
    x[:, dead] = 0.0
    h.diagonal().add_(damp * h.diagonal().mean())
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    u = torch.linalg.cholesky(inverse, upper=True)
    lo, hi = -(2 ** (bits - 1)), 2 ** (bits - 1) - 1
    q = torch.zeros_like(x)
    scales = torch.zeros(rows, cols // g, device=x.device)
    for start in range(0, cols, block):
        end = min(start + block, cols)
        errors = torch.zeros(rows, end - start, device=x.device)
        for i in range(start, end):
            if i % g == 0:
                big = x[:, i : i + g].abs().amax(1).clamp_min(1e-9)
                if i + g > end:  # the group reaches past the block: its tail is not yet corrected
                    ahead = x[:, end : i + g] - errors[:, : i - start] @ u[start:i, end : i + g]
                    big = torch.maximum(big, ahead.abs().amax(1))
                scales[:, i // g] = big / (2 ** (bits - 1) - 0.5)
            s = scales[:, i // g]
            q[:, i] = (x[:, i] / s).round().clamp(lo, hi)
            e = (x[:, i] - q[:, i] * s) / u[i, i]
            x[:, i:end] -= e[:, None] * u[i, i:end][None]
            errors[:, i - start] = e
        x[:, end:] -= errors @ u[start:end, end:]
    return q.to(torch.int8), scales


def pack(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Integers (rows, columns) as 32-bit words, ``bits`` bits each, the first in the lowest
    bits, stored as unsigned (offset ``2^(bits-1)``)."""
    if 32 % bits:
        raise ValueError(f"{bits} bits do not divide a 32-bit word")
    per = 32 // bits
    rows, cols = q.shape
    x = q.to(torch.int64) + 2 ** (bits - 1)
    pad = -cols % per
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    x = x.reshape(rows, -1, per)
    words = (x << (torch.arange(per, device=q.device) * bits)).sum(-1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def unpack(words: torch.Tensor, bits: int, columns: int) -> torch.Tensor:
    per = 32 // bits
    x = words.to(torch.int64) & 0xFFFFFFFF
    x = (x[..., None] >> (torch.arange(per, device=words.device) * bits)) & (2**bits - 1)
    return (x.reshape(words.shape[0], -1)[:, :columns] - 2 ** (bits - 1)).to(torch.int8)
