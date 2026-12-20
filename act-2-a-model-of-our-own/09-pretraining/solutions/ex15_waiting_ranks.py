"""Exercise 09.15: what the evaluation on one rank would have cost with eight GPUs waiting.

CORE on all items took 3,273 seconds on rank 0. Had the barrier waited, the eight-H100 machine
would have run for those 3,273 seconds at 36 USD per hour: 32.73 USD, seven eighths of it for GPUs
doing nothing, more than half of what the training loop cost. Run as its own job on one H100 at
4.50 USD per hour, the same evaluation cost 4.09 USD. These are calculations from the measured
seconds and the prices in ``lab.core.cost``.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex15_waiting_ranks.py
"""

from __future__ import annotations

from lab.core.cost import machine_price
from lab.pretrain import examples as ex


def main() -> None:
    main_run = ex.gpu_run("main")
    seconds = main_run["final"]["core"]["seconds"]
    eight = machine_price("gpu-h100-sxm/8gpu-128vcpu-1600gb", "nebius", spot=False)
    one = machine_price("gpu-h100-sxm/1gpu-16vcpu-200gb", "nebius", spot=False)
    waiting = seconds / 3600 * eight
    alone = seconds / 3600 * one
    train = main_run["meta"]["train_seconds"] / 3600 * eight
    print(f"CORE on all items: {seconds:,.0f} s")
    print(f"on the 8-GPU machine: {waiting:.2f} USD, of it idle {waiting * 7 / 8:.2f} USD")
    print(f"as its own job on one H100: {alone:.2f} USD; the training loop: {train:.2f} USD")
    assert round(waiting, 2) == 32.73 and round(alone, 2) == 4.09


if __name__ == "__main__":
    main()
