"""Exercise 14.14: chapter 13's step-time model on the production engine's steps.

One fixed time per step cannot serve two kinds of step. Fitted on the same grid, the straight line
takes the decode steps right and then has to put the floor of a prompt between its two levels: a
step that reads 256 tokens comes out 17 percent too slow and one that reads 1,024 comes out 36
percent too fast. The customer's prompts bring mostly a few hundred new tokens, right where the
line is wrong in both directions.
"""

from __future__ import annotations

from lab.infer import examples as X
from lab.serve.engine import StepShape
from lab.serve.steptime import fit


def shapes(card: str) -> dict[str, tuple[StepShape, float]]:
    """name -> (what the step computes, its measured seconds)."""
    out = {f"decode {b}": (StepShape(0, 0, 0, b, b * c), t)
           for (b, c), t in X.steps("bf16", card).items() if c == 512}  # fmt: skip
    return out | {f"read {n}": (StepShape(n, 1, n * (n + 1) // 2, 0, 0), t)
                  for n, t in X.prefills("bf16", card).items()}  # fmt: skip


if __name__ == "__main__":
    grid = shapes("h100")
    line = fit([s for s, _ in grid.values()], [t for _, t in grid.values()])
    levels = X.steptime("bf16", "h100")
    miss = {}
    for name in ("decode 1", "read 64", "read 256", "read 1024", "read 8192"):
        shape, t = grid[name]
        miss[name] = (line.seconds(shape) / t - 1, levels.seconds(shape) / t - 1)
        print(f"{name:10s} measured {t * 1000:5.1f} ms, straight line {miss[name][0]:+.0%}, "
              f"two levels {miss[name][1]:+.0%}")  # fmt: skip
    assert miss["read 256"][0] > 0.1 and miss["read 1024"][0] < -0.3
    assert all(abs(b) < 0.05 for _, b in miss.values())
