"""Solution to exercise 04.10: test the expectation that a long queue favors the deep agent.

The expectation of lesson 04.10: the simple loop reads its whole history again on every step, so
the prompt tokens of a queue of ``L`` tickets grow like ``a L + b L^2`` with ``b > 0``, and from
some length on the deep agent, whose workers start fresh, reads fewer tokens per ticket.

The recorded queues refute it. The models batch: they call the tools for many tickets in one
response, so a queue of 32 takes a handful of requests, not 32 times six. The fitted ``b`` of the
loop is small or negative, its tokens per ticket fall with the length, and the deep agent reads
more per ticket at every length. What remains for the deep agent is accuracy, where one
provider's loop drops on long queues: the solution looks for the shortest length at which the
loop solves measurably fewer tickets (the loop's upper 95 percent bound below the deep agent's
lower bound) and prints what that accuracy costs. The tickets of one queue share a run, so the
interval is narrower than it should be; the lesson checks the result queue by queue.

    uv run python act-1-rented-intelligence/04-the-agent/solutions/ex10_crossover.py
"""

from __future__ import annotations

import numpy as np

from lab.agent import deep
from lab.agent import examples as ex
from lab.core.stats import wilson


def fit(runs) -> tuple[float, float]:
    """(a, b) of prompt tokens per queue = a L + b L^2, least squares without intercept."""
    L = np.array([r.length for r in runs], dtype=float)
    T = np.array([r.total_usage.prompt_tokens for r in runs], dtype=float)
    (a, b), *_ = np.linalg.lstsq(np.column_stack([L, L**2]), T, rcond=None)
    return float(a), float(b)


def at(runs, length: int) -> tuple[int, int, float, float, float]:
    """(tickets solved, tickets, prompt tokens per ticket, requests per queue, USD per ticket)."""
    mine = [r for r in runs if r.length == length]
    n = sum(r.length for r in mine)
    return (
        sum(r.solved for r in mine),
        n,
        sum(r.total_usage.prompt_tokens for r in mine) / n,
        sum(len(r.responses) for r in mine) / len(mine),
        sum(r.cost_usd for r in mine) / n,
    )


def main() -> None:
    longest = max(deep.LENGTHS)
    for provider in ex.PROVIDERS:
        loop, lead = ex.queue_runs(provider, "loop"), ex.queue_runs(provider, "deep")
        a_loop, b_loop = fit(loop)
        requests = at(loop, longest)[3]
        print(
            f"{provider:<10}loop a {a_loop:>6,.0f} b {b_loop:>6,.1f}   "
            f"{requests:4.1f} loop requests for {longest} tickets   "
            f"tokens per ticket loop/deep at {longest}: "
            f"{at(loop, longest)[2]:,.0f} / {at(lead, longest)[2]:,.0f}"
        )
        assert requests < longest, "the loop batches: fewer requests than tickets"
        assert all(at(lead, n)[2] > at(loop, n)[2] for n in deep.LENGTHS), (
            "the deep agent reads more tokens per ticket at every length"
        )
        better = None
        for length in deep.LENGTHS:
            k_l, n_l, *_, usd_l = at(loop, length)
            k_d, n_d, *_, usd_d = at(lead, length)
            if wilson(k_l, n_l)[1] < wilson(k_d, n_d)[0]:
                better = (length, k_l, k_d, n_l, usd_d / usd_l)
                break
        if better:
            length, k_l, k_d, n, ratio = better
            print(
                f"{'':<10}deep solves more from {length} tickets on: {k_d}/{n} vs {k_l}/{n}, "
                f"at {ratio:.1f} times the cost per ticket"
            )
        else:
            print(f"{'':<10}no length at which the deep agent solves measurably more")


if __name__ == "__main__":
    main()
