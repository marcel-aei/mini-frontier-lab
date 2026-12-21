"""Exercise 13.13: at how many times the customer's load do the day's batches no longer fit into
the 13 hours from 18:00 to 07:00?

The day's batches need their prompt and reply tokens read and written once; the GPU serves them
at the rate of the most heavily loaded simulated run (tokens per busy second). Their hours grow
with the load, and the load at which they reach 13 hours is the limit of the night window. Up to
there, the batches can leave the working day to the interactive classes; beyond it they need a
second GPU or the peak hours.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex13_night_window.py
"""

from __future__ import annotations

from lab.serve import examples as X
from lab.serve.traffic import day

NIGHT_HOURS = 13


def night_limit() -> tuple[float, float, float]:
    """(tokens per second, hours the day's batches need at the customer's load, the largest load
    multiple that fits into the night)."""
    runs = X.simulations()["runs"]
    top = max(r["scale"] for n, r in runs.items() if n.startswith("qwen-x") and n[6:].isdigit())
    full = X.run_summary(f"qwen-x{top}")
    rate = (full["prompt_tokens"] + full["decode_tokens"]) / full["busy"]
    need = sum(len(r.prompt) + r.output_len for r in day(seed=0, scale=1, classes=("batch",)))
    hours = need / rate / 3600
    return rate, hours, NIGHT_HOURS / hours


if __name__ == "__main__":
    rate, hours, limit = night_limit()
    print(
        f"{rate:,.0f} tokens per second; the day's batches need {hours:.1f} hours at the customer's load"
    )
    print(f"the night holds them up to {limit:.0f} times the customer's load")
    assert limit > 1
