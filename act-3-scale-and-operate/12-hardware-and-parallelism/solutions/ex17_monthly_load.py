"""Exercise 12.17: what does a month of batch requests cost on a rented H100?

30,000 requests of 2,000 generated tokens are 60 million tokens. At batch 256 one H100
generates about 8,000 tokens per second (lesson 12.4), so the month's work takes about two
hours. Rented for the whole month (730 hours at 4.50 USD) the GPU costs 3,285 USD, about 55 USD
per million tokens, more than a hundred times Haiku's price: the GPU is idle for more than 99
percent of the hours. Started as a job only for the two hours, the same tokens cost about 9 USD,
0.16 USD per million. For work that can wait, the GPU should be a job, not a server.

    uv run python act-3-scale-and-operate/12-hardware-and-parallelism/solutions/ex17_monthly_load.py
"""

from __future__ import annotations

from lab.core import cost
from lab.hardware import examples as X
from lab.hardware import specs

HOURS_PER_MONTH = 730


def monthly(requests: int = 30_000, tokens: int = 2_000, batch: int = 256) -> dict:
    step = next(r["seconds"] for r in X.gpu("decode")["rows"]
                if r["path"] == "forward" and r["batch"] == batch and r["context"] == 2048)  # fmt: skip
    total = requests * tokens
    busy_hours = total / (batch / step) / 3600
    usd_per_hour = specs.price_per_chip(specs.ACCELERATORS["H100 80GB"])
    month, job = usd_per_hour * HOURS_PER_MONTH, usd_per_hour * busy_hours
    return {"busy_hours": busy_hours, "utilization": busy_hours / HOURS_PER_MONTH,
            "month_per_million": month / total * 1e6, "job_per_million": job / total * 1e6}  # fmt: skip


if __name__ == "__main__":
    r = monthly()
    haiku = cost.PRICES["claude-haiku-5-5"].output
    print(f"busy {r['busy_hours']:.1f} hours of {HOURS_PER_MONTH} ({r['utilization']:.2%})")
    print(
        f"rented all month: {r['month_per_million']:.1f} USD per million ({r['month_per_million'] / haiku:.0f}x Haiku)"
    )
    print(f"rented as a job:  {r['job_per_million']:.2f} USD per million")
    assert r["month_per_million"] > 100 * haiku > r["job_per_million"]
