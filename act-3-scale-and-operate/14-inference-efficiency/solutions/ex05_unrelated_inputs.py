"""Exercise 14.5: calibration needs inputs that move together.

With unrelated inputs an error on one weight cannot be repaired on another, so rounding to the
nearest mark is already the best and calibration gains next to nothing. The fewer hidden causes
the inputs follow, the more weights can share the repair, and the more it gains.
"""

from __future__ import annotations

import torch

from lab.infer import quant as Q


def errors(causes: int, noise: float = 0.5) -> tuple[float, float]:
    """Output error of a 64 x 256 matrix rounded to the nearest mark and with calibration."""
    g = torch.Generator().manual_seed(0)
    w, x = torch.randn(64, 256, generator=g), noise * torch.randn(256, 4096, generator=g)
    if causes:
        x = x + torch.randn(256, causes, generator=g) @ torch.randn(causes, 4096, generator=g)
    h = x @ x.T
    near, calibrated = Q.round_groups(w, 4, 128), Q.gptq(w, h, 4, 128)
    return tuple(Q.output_error(w, Q.dequantize(*r), h) for r in (near, calibrated))


if __name__ == "__main__":
    gains = {}
    for causes in (0, 32, 8):
        near, calibrated = errors(causes)
        gains[causes] = near / calibrated
        print(f"{causes or 'no':>2} hidden causes: output error {near:.3f} to the nearest mark, "
              f"{calibrated:.3f} with calibration, {near / calibrated:.1f}x smaller")  # fmt: skip
    assert gains[0] < 1.2 < gains[32] < gains[8]
