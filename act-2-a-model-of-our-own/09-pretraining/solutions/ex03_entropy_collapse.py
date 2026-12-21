"""Exercise 09.3: when the attention of the plain model collapses.

The runs log the attention entropy every 100 steps. Without QK-norm, every rate from 0.01 up is
below one bit at the first measurement after the start, step 100: the collapse happens within
the first hundred steps, long before the loss shows it. At 0.003 the plain model sharpens to
about 1.5 bits and stays there. With QK-norm no run comes below 3 bits at any rate.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex03_entropy_collapse.py
"""

from __future__ import annotations

import numpy as np

from lab.pretrain import examples as ex


def main() -> None:
    first, lowest = {}, {}
    for kind, rows in ex.stability_sweep().items():
        for lr, r in rows:
            steps, entropy = r.evals("attn_entropy")
            bits = np.array(entropy) / np.log(2)  # recorded in nats
            first[kind, lr] = next((s for s, b in zip(steps, bits) if b < 1), None)
            lowest[kind, lr] = bits[1:].min()
            print(
                f"{kind:>5} at {lr:<5}: below one bit from step {first[kind, lr]}, lowest {lowest[kind, lr]:.2f} bits"
            )
    assert all(first["plain", lr] == 100 for lr in (0.01, 0.03, 0.1))
    assert first["plain", 0.003] is None
    assert all(v > 3 for (kind, _), v in lowest.items() if kind == "qk")


if __name__ == "__main__":
    main()
