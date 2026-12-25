"""Exercise 14.7: rounding the output layer as well.

The output layer has one row of 2,048 weights for each of the 248,320 tokens, 508 million weights.
In bf16 it is 1.0 GB, most of what an INT4 step still reads. In INT4 it would be 0.26 GB. The
H100 reads the difference in 0.2 ms, the L40S in 0.9 ms (a calculation: whether the predictions
survive it, and what its kernel costs, would have to be measured).
"""

from __future__ import annotations

from lab.hardware import roofline, specs
from lab.infer import checkpoint, gpu
from lab.infer import examples as X

if __name__ == "__main__":
    int4, shape = gpu.FORMATS["int4"], roofline.qwen35_2b()
    now = checkpoint.read_bytes(shape, int4)
    then = checkpoint.read_bytes(shape, int4, embedding=0)
    print(
        f"INT4 reads {now / 1e9:.2f} GB per step, with the output layer in INT4 {then / 1e9:.2f} GB"
    )
    for name, card in (("h100", specs.ACCELERATORS["H100 80GB"]), ("l40s", specs.L40S)):
        step, less = X.steps("int4", name)[1, 512], (now - then) / card.bandwidth
        print(f"{name}: {step * 1000:.2f} ms measured, {less * 1000:.2f} ms less by the formula, "
              f"{step / (step - less):.2f}x")  # fmt: skip
