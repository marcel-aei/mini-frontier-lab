"""Exercise 07.13: the wave of a + b after the MLP, probed at every frequency.

A probe for cos and sin of w(a + b), fitted on the training pairs and scored on the test pairs,
for every frequency k from 1 to 56. After the MLP the model writes the waves of its key
frequencies, and they read with R^2 0.96 to 1.00. Most other frequencies read at about zero (median
-0.03); one, k = 38, reads at 0.77. It is twice the key frequency 19, and the MLP's products of
waves at 19 also produce waves at 38: a probe finds what the model computes on the side, too.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex13_probe_every_frequency.py
"""

from __future__ import annotations

from lab.model import examples as ex
from lab.model.interp import key_frequencies, probes


def main() -> None:
    model, run, _ = ex.grok_model()
    keys = key_frequencies(model)
    r2 = {}
    for k in range(1, run.task.p // 2 + 1):
        r2[k] = next(pr.r2_test for pr in probes(model, run.task, k) if pr.point == "after the MLP at =" and pr.target == "a+b")  # fmt: skip
    for k in keys:
        print(f"key frequency {k:>2}: R^2 {r2[k]:.2f}")
    others = sorted((v, k) for k, v in r2.items() if k not in keys)
    print(
        f"other frequencies: highest R^2 {others[-1][0]:.2f} (k = {others[-1][1]}), median {others[len(others) // 2][0]:.2f}"
    )
    assert min(r2[k] for k in keys) > 0.9
    assert others[-1][0] < min(r2[k] for k in keys)


if __name__ == "__main__":
    main()
