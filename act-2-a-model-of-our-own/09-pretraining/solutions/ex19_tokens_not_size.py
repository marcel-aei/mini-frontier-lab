"""Exercise 09.19: a model of Qwen3-4B's size at Chinchilla's ratio, and why that is not the alternative.

At 20 tokens per parameter, 80 billion tokens, a 4-billion-parameter model costs 1.9e21 FLOPs,
about 170 hours of an eight-H100 machine and about 11,000 USD at the lab's price: within reach.
The open model read 36 trillion tokens, 450 times as many, and those tokens are what its quality
rests on and what the 5.1 million USD pay for. A model of the same size trained at the
compute-optimal ratio is a different, weaker model, and it would still need 80 billion tokens of
filtered text the lab does not have. What makes an open model hard to replace is its data.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex19_tokens_not_size.py
"""

from __future__ import annotations

from lab.pretrain import gpu


def main() -> None:
    qwen = gpu.OPEN_WEIGHT
    chinchilla = gpu.pretraining_cost(qwen["params"], 20 * qwen["params"])
    again = gpu.pretraining_cost(qwen["params"], qwen["tokens"])
    print(f"20 tokens per parameter: {chinchilla['flops']:.2e} FLOPs, {chinchilla['machine_hours']:.0f} machine-hours, {chinchilla['usd']:,.0f} USD")  # fmt: skip
    print(
        f"{qwen['tokens'] / 1e12:.0f} T tokens: {again['flops']:.2e} FLOPs, {again['usd']:,.0f} USD"
    )
    print(f"tokens per parameter of the open model: {qwen['tokens'] / qwen['params']:,.0f}")
    print(f"the open model read {qwen['tokens'] / (20 * qwen['params']):.0f} times as many tokens")
    assert 10_000 < chinchilla["usd"] < 13_000 and 5.0e6 < again["usd"] < 5.3e6


if __name__ == "__main__":
    main()
