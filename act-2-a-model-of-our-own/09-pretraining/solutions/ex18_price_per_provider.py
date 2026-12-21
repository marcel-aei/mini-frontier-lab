"""Exercise 09.18: the chapter's number at the price each lab states for its own machine.

At one common price the ratio is 1.27. nanochat's README charges itself about 24 USD per hour for
eight H100, the main run paid 36 at Nebius. Priced that way the main run cost 57.26 USD and
nanochat's entry 66.24, and the ratio falls to 0.85: the lab now looks worse, although neither run
changed. The factor of 1.5 between the two results is the ratio of the two hourly prices. A ratio
of CORE per dollar across providers measures the providers; at one price it measures the runs.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex18_price_per_provider.py
"""

from __future__ import annotations

from lab.core.cost import NANOCHAT_NODE_PER_HOUR
from lab.pretrain import examples as ex
from lab.pretrain import gpu


def main() -> None:
    run = ex.gpu_run("main")
    core, hours = run["final"]["core"]["core"], run["meta"]["train_seconds"] / 3600
    common = gpu.act_number(core, hours)
    stated = gpu.NANOCHAT["hours"] * NANOCHAT_NODE_PER_HOUR
    ratio = common["core_per_usd"] / (gpu.NANOCHAT["core"] / stated)
    print(f"common price: {common['usd']:.2f} against {common['nanochat_usd']:.2f} USD, ratio {common['ratio']:.2f}")  # fmt: skip
    print(f"as stated: {common['usd']:.2f} against {stated:.2f} USD, ratio {ratio:.2f}")
    print(f"the two results differ by {common['ratio'] / ratio:.2f}")
    assert round(common["ratio"], 2) == 1.27 and round(ratio, 2) == 0.85


if __name__ == "__main__":
    main()
