"""Solution to exercise 04.7: the queue length from which the deep agent reads fewer tokens.

The simple loop reads its whole history again on every step, so the prompt tokens of a queue of
``L`` tickets grow like ``a L + b L^2``: ``a`` is what a ticket costs on its own, ``b`` what it
costs to carry the tickets before it. The deep agent pays more per ticket (the lead's requests,
and a worker that reads its system prompt and skill again), but its workers start fresh and the
lead's old results are cleared, so its ``b`` is small. Per ticket the two designs read
``a + b L``, and the lines cross at

    L* = (a_deep - a_loop) / (b_loop - b_deep).

The fit uses the recorded queues of lesson 04.7, every length and both trials. The crossover is
a calculation from the fit; the lengths at which the measured tokens per ticket cross are the
measurement it is compared with.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex07_crossover.py
"""

from __future__ import annotations

import numpy as np

from lab.agent import deep
from lab.agent import examples as ex


def fit(runs) -> tuple[float, float, float]:
    """(a, b, R^2) of prompt tokens per queue = a L + b L^2, least squares without intercept."""
    L = np.array([r.length for r in runs], dtype=float)
    T = np.array([r.total_usage.prompt_tokens for r in runs], dtype=float)
    X = np.column_stack([L, L**2])
    (a, b), *_ = np.linalg.lstsq(X, T, rcond=None)
    r2 = 1 - np.sum((T - X @ [a, b]) ** 2) / np.sum((T - T.mean()) ** 2)
    return float(a), float(b), float(r2)


def per_ticket(runs, length: int) -> float:
    mine = [r for r in runs if r.length == length]
    return sum(r.total_usage.prompt_tokens for r in mine) / sum(r.length for r in mine)


def main() -> None:
    for provider in ex.PROVIDERS:
        loop, lead = ex.queue_runs(provider, "loop"), ex.queue_runs(provider, "deep")
        a_loop, b_loop, r2_loop = fit(loop)
        a_deep, b_deep, r2_deep = fit(lead)
        crossover = (a_deep - a_loop) / (b_loop - b_deep) if b_loop > b_deep else float("inf")
        measured = [
            length for length in deep.LENGTHS if per_ticket(lead, length) < per_ticket(loop, length)
        ]
        print(
            f"{provider:<10}loop a {a_loop:>6,.0f} b {b_loop:>5,.0f} (R^2 {r2_loop:.3f})   "
            f"deep a {a_deep:>6,.0f} b {b_deep:>5,.0f} (R^2 {r2_deep:.3f})   "
            f"crossover {crossover:5.1f} tickets (calculated), "
            f"deep cheaper per ticket at {measured or 'no length'} (measured)"
        )
        assert b_loop > 0 and r2_loop > 0.9, "the loop's tokens grow faster than linearly"
        assert a_deep > a_loop, "a short queue costs more with the deep agent"
        if measured:
            assert crossover <= 2 * max(deep.LENGTHS)


if __name__ == "__main__":
    main()
