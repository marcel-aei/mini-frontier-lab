"""Exercise 13.15: what do a day on the API and a day of one H100 cost at the customer's load, and
at which multiple of the load are they equal?

The API bills the working day's tokens: the peak hour's bill times the day's load over the peak
hour's (``lab.serve.traffic.PROFILE``: the ten hours sum to 10, the peak hour is 1.6). The GPU
bills 24 hours whether it serves anything or not. The multiple at which the two days cost the
same is higher than the peak hour's break-even of lesson 13.15, because the GPU's night and the
quiet hours are paid for too; unless the batches fill the night (lesson 13.14).

    uv run python act-3-scale-and-operate/13-serving-from-scratch/solutions/ex15_day_bill.py
"""

from __future__ import annotations

from lab.core import cost
from lab.hardware import specs
from lab.serve import examples as X
from lab.serve.traffic import PROFILE


def day_bills() -> tuple[float, float, float]:
    """(API USD per day, H100 USD per day, the load multiple at which they are equal)."""
    api = cost.price_for(cost.DEFAULT_MODELS["anthropic"])
    m = X.run_summary("qwen-x1")
    fresh = m["prompt_tokens"] - m["cached_tokens"]
    hour = (
        fresh * api.input + m["cached_tokens"] * api.cache_read + m["decode_tokens"] * api.output
    ) / 1e6
    window = X.simulations()["window_hours"]
    api_day = hour * sum(PROFILE) / PROFILE[int(window[0]) - 8]
    gpu_day = 24 * specs.price_per_chip(specs.ACCELERATORS["H100 80GB"])
    return api_day, gpu_day, gpu_day / api_day


if __name__ == "__main__":
    api_day, gpu_day, even = day_bills()
    print(f"a working day on the API: {api_day:.2f} USD; a day of one H100: {gpu_day:.2f} USD")
    print(f"equal at {even:.0f} times the customer's load")
    assert gpu_day > api_day
