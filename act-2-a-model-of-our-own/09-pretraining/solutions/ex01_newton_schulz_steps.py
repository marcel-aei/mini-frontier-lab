"""Exercise 09.1: how many Newton-Schulz steps, and what happens after them.

The matrix of the lesson, divided by its norm, has singular values between 0.006 and 0.24.
One step multiplies a small value by about a = 3.4, so the smallest needs about
log(0.5 / 0.006) / log(3.4) = 3.6 steps to pass 0.5: it passes after four (0.68), the
largest already overshoots to 1.2 after two. Iterating further does not converge to one. The
polynomial's fixed point near 0.87 repels (its slope there is about -1.6), and a value near it
circles through 0.68, 1.13, 0.75, 1.05 and back: after 20 steps the largest is still 1.13
and the smallest 0.68. The coefficients buy speed at zero with a band instead of a limit; the classic cubic
1.5 x - 0.5 x^3 converges to exactly one but needs many more steps from 0.006.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex01_newton_schulz_steps.py
"""

from __future__ import annotations

import torch

from lab.pretrain import muon


def main() -> None:
    torch.manual_seed(0)
    g = torch.randn(512, 128) @ torch.diag(torch.logspace(0, -1.5, 128))
    s0 = torch.linalg.svdvals(g / g.norm())
    print(f"before: smallest {s0.min():.4f}, largest {s0.max():.3f}")
    first = None
    for steps in range(1, 21):
        s = torch.linalg.svdvals(muon.newton_schulz(g, steps))
        print(f"{steps:>2} steps: smallest {s.min():.3f}, largest {s.max():.3f}")
        if first is None and s.min() > 0.5:
            first = steps
    cubic, n = g / g.norm(), 0
    while torch.linalg.svdvals(cubic).min() <= 0.5 and n < 100:
        cubic, n = 1.5 * cubic - 0.5 * cubic @ cubic.T @ cubic, n + 1
    print(f"smallest above 0.5 after {first} steps; the cubic needs {n}")
    assert first == 4
    assert 1.05 < s.max() < 1.25 and 0.6 < s.min() < 0.75  # a band, not convergence
    assert n > 2 * first


if __name__ == "__main__":
    main()
