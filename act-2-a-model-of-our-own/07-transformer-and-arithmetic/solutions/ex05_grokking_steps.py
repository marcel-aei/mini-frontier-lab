"""Exercise 07.5: when each run memorized, when it generalized, and what weight decay did.

From the recorded logs: the step at which each run reaches 99 percent on the training pairs and
on the test pairs, the gap between them, and the weight norm at both points.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex05_grokking_steps.py
"""

from __future__ import annotations

from lab.model import examples as ex
from lab.model.grokking import grok_step


def norm_at(log: list[dict], step: int | None) -> float | None:
    return next((r["weight_norm"] for r in log if r["step"] == step), None)


def main() -> None:
    for name, log in ex.grok_logs().items():
        fit, gen = grok_step(log, key="train_acc"), grok_step(log)
        gap = f"{gen / fit:.0f}x later" if fit and gen else "never"
        print(
            f"{name:<20} train 99% at {fit}, test 99% at {gen} ({gap}); weight norm {norm_at(log, fit)} -> {norm_at(log, gen)}"
        )
        if name in ("grokking-no-decay", "grokking-small-init"):
            assert gen is None  # the control never generalized, nor did the first recording
        else:
            assert fit < gen and norm_at(log, gen) < norm_at(log, fit)


if __name__ == "__main__":
    main()
