"""Exercise 07.8: where a bf16 sum stops, and a sum that does not stop.

bf16 has 7 mantissa bits: between 2^k and 2^(k+1) its step is 2^(k-7). Adding a value rounds back
to the same sum once the value is less than half a step. Adding ones, the sum stops at 256, where
the step is 2. Adding 0.01, it stops at 4, where the step is 1/32 and half a step 0.016.

A tree adds neighbours first, then the sums of neighbours: every addition joins two numbers of
about the same size, so none is lost against a large total. In bf16 the tree of 4,000 times 0.01
lands within a percent of 40; the one-by-one sum stops at 4.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex08_accumulator.py
"""

from __future__ import annotations

import torch

from lab.model.formats import running_sum


def stops_at(value: float, dtype: torch.dtype) -> float:
    total = torch.zeros((), dtype=dtype)
    while True:
        new = total + torch.tensor(value, dtype=dtype)
        if new == total:
            return total.item()
        total = new


def tree_sum(values: torch.Tensor) -> float:
    while len(values) > 1:
        if len(values) % 2:
            values = torch.cat([values, values.new_zeros(1)])
        values = values[0::2] + values[1::2]
    return values.item()


def main() -> None:
    for value in (1.0, 0.01):
        print(f"bf16, adding {value}: stops at {stops_at(value, torch.bfloat16):g}")
    values = torch.full((4000,), 0.01, dtype=torch.bfloat16)
    one_by_one, tree = running_sum(values, torch.bfloat16), tree_sum(values)
    print(f"4,000 times 0.01 in bf16: one by one {one_by_one:g}, as a tree {tree:g}")
    assert stops_at(1.0, torch.bfloat16) == 256 and stops_at(0.01, torch.bfloat16) == 4
    assert abs(tree - 40) / 40 < 0.01 and one_by_one == 4


if __name__ == "__main__":
    main()
