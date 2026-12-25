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
        raise NotImplementedError


def _grouped(w: torch.Tensor, group: int) -> torch.Tensor:
    raise NotImplementedError


def round_groups(w: torch.Tensor, bits: int, group: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """``w`` (rows, columns) as integers and scales: q of ``w``'s shape, scale (rows, groups).

    The scale maps the largest magnitude of a group onto the middle of the last step
    (``2^(bits-1) - 0.5``): the positive side then ends half a step above its largest integer."""
    raise NotImplementedError


def dequantize(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


FP8_MAX = 448.0  # the largest finite e4m3 value


def fp8(w: torch.Tensor) -> torch.Tensor:
    """``w`` rounded to e4m3 with one scale for the tensor, back in fp32."""
    raise NotImplementedError


def input_rounded(x: torch.Tensor, kind: str) -> torch.Tensor:
    """A layer's inputs (..., features) in 8 bits, ``fp8`` or ``int8``, one scale per token: the
    token's largest feature sets the grid of all the others."""
    raise NotImplementedError


def rounded(w: torch.Tensor, scheme: Scheme, hessian: torch.Tensor | None = None) -> torch.Tensor:
    """``w`` as the scheme stores it, back in fp32: what the layer computes with."""
    raise NotImplementedError


def relative_error(w: torch.Tensor, w_hat: torch.Tensor) -> float:
    """``||w - w_hat|| / ||w||`` (Frobenius)."""
    raise NotImplementedError


def output_error(w: torch.Tensor, w_hat: torch.Tensor, hessian: torch.Tensor) -> float:
    """The relative error of the layer's output on the recorded inputs ``x``, from their second
    moment ``hessian = E[x x^T]``: ``sqrt(tr(D H D^T) / tr(W H W^T))`` with ``D = W - W_hat``."""
    raise NotImplementedError


def gptq(w: torch.Tensor, hessian: torch.Tensor, bits: int, group: int = 0, damp: float = 0.01,
         block: int = 128) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
    """Integers and scales like ``round_groups``, chosen to keep ``w @ x`` instead of ``w``.

    Rounding column ``i`` by ``e`` changes the output by ``e * x_i``. Where the inputs are
    correlated, later columns can cancel part of that: the least-squares correction is
    ``w_j -= e * U_ij / U_ii`` with ``U`` the upper Cholesky factor of the inverse Hessian. Columns
    are rounded left to right; a group's scale is set when the pass reaches it, from the weights
    as corrected so far. ``damp`` adds a share of the mean diagonal, for inputs seen too rarely."""
    raise NotImplementedError


def pack(q: torch.Tensor, bits: int) -> torch.Tensor:
    """Integers (rows, columns) as 32-bit words, ``bits`` bits each, the first in the lowest
    bits, stored as unsigned (offset ``2^(bits-1)``)."""
    raise NotImplementedError


def unpack(words: torch.Tensor, bits: int, columns: int) -> torch.Tensor:
    raise NotImplementedError
