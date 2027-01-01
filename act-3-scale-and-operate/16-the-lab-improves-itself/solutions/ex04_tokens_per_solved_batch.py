"""Exercise 16.4: what a solved batch costs in tokens.

Taken apart, a batch writes a little more and reads much more. But a failed batch has to be paid for
too, so the right denominator is the solved batches, and there the division wins at every length.
The prompt tokens are counted as sent; most of them are a repeated beginning, which an engine with a
prefix cache does not compute again.
"""

from __future__ import annotations

from lab.improve import examples as I


def per_solved(name: str, size: int) -> tuple[float, float]:
    rows = [e for e in I.gpu(f"probe-{name}")["episodes"] if len(I.request(e["task"]).tickets) == size]  # fmt: skip
    solved = sum(e["passed"] for e in rows)
    return tuple(sum(e[k] for e in rows) / solved for k in ("output_tokens", "input_tokens"))


if __name__ == "__main__":
    for size in I.SIZES:
        whole, split = per_solved("whole", size), per_solved("split", size)
        print(f"{size:2d} tickets: written {whole[0]:8,.0f} -> {split[0]:6,.0f} tokens per solved batch, "
              f"read {whole[1]:10,.0f} -> {split[1]:8,.0f}")  # fmt: skip
        assert split[0] < whole[0] and split[1] < whole[1]
