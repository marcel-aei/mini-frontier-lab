"""Exercise 14.1: how much does the tickets' objective gain if the wait for a turn's first token
drops to a tenth, and how much if the step drops by the same total time instead?

A ticket has about four turns and 264 reply tokens, so the wait for first tokens is a fraction of
a second out of seven. Cutting it to a tenth moves no ticket inside. Spread over the steps, the
same seconds are 0.6 milliseconds each, and move none either: what a lever brings is the seconds it
saves per ticket, and the first token has few to give at these prompt lengths.

    uv run python act-3-scale-and-operate/14-inference-efficiency/solutions/ex01_first_token.py
"""

from __future__ import annotations

import numpy as np

from lab.core.stats import share
from lab.infer import examples as X
from lab.serve import examples as S


def cases() -> dict[str, np.ndarray]:
    m = S.qwen_steptime()
    step, first = m.fixed, m.fixed + m.per_prefill
    turns, tokens = X.ticket_shape()
    saved = (turns * 0.9 * first).mean()  # seconds per ticket
    return {
        "today": X.ticket_seconds(step, first),
        "first token in a tenth": X.ticket_seconds(step, first / 10),
        "same seconds off the steps": X.ticket_seconds(step - saved / (tokens - turns).mean(), first),
    }  # fmt: skip


if __name__ == "__main__":
    rows = cases()
    for name, w in rows.items():
        met = int((w <= X.TICKET_SECONDS).sum())
        print(f"{name:27s} mean ticket {w.mean():.2f} s, within 10 s: {share(met, len(w))}")
    met = {k: (w <= X.TICKET_SECONDS).sum() for k, w in rows.items()}
    a, b = rows["first token in a tenth"], rows["same seconds off the steps"]
    assert abs(a.mean() - b.mean()) < 1e-6  # the same seconds per ticket, spent elsewhere
    assert max(met.values()) - met["today"] <= 3  # neither reaches the objective
    assert max(met.values()) < len(a)
