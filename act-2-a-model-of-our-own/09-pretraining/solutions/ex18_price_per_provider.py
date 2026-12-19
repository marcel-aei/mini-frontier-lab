"""Exercise 09.18: the chapter's number at the prices each run actually paid.

At one common price the ratio is 1.27. Priced at what each paid, the main run at Nebius's 36 USD
per hour (about 57 USD) and nanochat at the lab's GCP price, it becomes 2.38: the factor of 1.87
between the two machine prices, not anything the runs did. A ratio of CORE per dollar across
providers measures the providers; at one price it measures the runs.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex18_price_per_provider.py
"""

from __future__ import annotations

from lab.core.cost import machine_price
from lab.pretrain import examples as ex
from lab.pretrain import gpu


def main() -> None:
    run = ex.gpu_run("main")
    core, hours = run["final"]["core"]["core"], run["meta"]["train_seconds"] / 3600
    common = gpu.act_number(core, hours, gpu.PLANS["main"].machine, "europe-west4")
    paid = hours * machine_price("gpu-h100-sxm/8gpu-128vcpu-1600gb", "nebius", spot=False)
    ratio = (core / paid) / common["nanochat_core_per_usd"]
    print(f"common price: {common['usd']:.2f} USD, ratio {common['ratio']:.2f}")
    print(f"as paid: {paid:.2f} USD at Nebius, ratio {ratio:.2f}")
    print(f"the two prices differ by {common['usd'] / paid:.2f}")
    assert round(common["ratio"], 2) == 1.27 and round(ratio, 2) == 2.38


if __name__ == "__main__":
    main()
