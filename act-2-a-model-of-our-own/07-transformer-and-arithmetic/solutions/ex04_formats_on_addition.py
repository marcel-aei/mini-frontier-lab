"""Exercise 07.4: which formats keep the modular-addition model right, and what they save.

Store the weights of the recorded modular-addition model in bf16, fp8, int8 and int4 and measure
its accuracy on the pairs it never saw, with an interval. Then: in which formats do the weights
of the larger candidate, Qwen3.5-4B, fit on an L4 with half its memory left for the cache?

The exercise asks for a prediction first. The answer surprises most readers: every format keeps
the model right on all 8,939 pairs, int4 included. The answer is the largest of 113 logits, and
in fp32 the right answer's logit lies at least 11.7 above the next one on every pair (median
17.3); rounding the weights by a tenth moves the logits, not their order. The documents model of this lesson paid for int4 in
its loss, because its loss counts every probability, not only the top one.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex04_formats_on_addition.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.model import examples as ex
from lab.model.formats import quantized
from lab.model.sizing import ACCELERATORS_GIB, BYTES, CANDIDATES, GIB


def main() -> None:
    model, run, _ = ex.grok_model()
    results = {}
    for name in ("fp32", "bf16", "fp8 e4m3", "int8", "int4"):
        right, n = ex.accuracy(quantized(model, name), run.task)
        results[name] = right / n
        print(f"{name:<9}{share(right, n)}")
    assert results["bf16"] >= 0.99 and results["int8"] >= 0.99

    large = CANDIDATES[1]
    budget = ACCELERATORS_GIB["L4"] / 2
    for fmt, b in BYTES.items():
        gib = large.params * b / GIB
        print(f"{large.name} in {fmt:<5}{gib:6.1f} GiB  {'fits' if gib <= budget else 'too large'}")
    assert large.params * BYTES["bf16"] / GIB <= budget < large.params * BYTES["fp32"] / GIB


if __name__ == "__main__":
    main()
