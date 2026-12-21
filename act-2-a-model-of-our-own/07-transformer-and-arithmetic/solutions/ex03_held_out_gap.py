"""Exercise 07.3: training loss and held-out loss of the recorded run, side by side.

The training loss is logged every step on random windows of the training manuals; the held-out
loss every 100 steps on 64 windows of the customer's manuals. Over the last 1,000 steps both are
compared in bits per byte, the training loss averaged over the 50 steps up to each held-out
measurement. ``2^L`` turns a loss into the number of equally likely next bytes it corresponds to:
a model at 0.10 bits per byte is as unsure as a choice between about 1.07 bytes.

    uv run python act-2-a-model-of-our-own/07-transformer-and-arithmetic/solutions/ex03_held_out_gap.py
"""

from __future__ import annotations

import math

from lab.model import examples as ex


def main() -> None:
    log = ex.docs_model()[1].log
    last = log[-1]["step"]
    train_at = {r["step"]: r["train_loss"] for r in log}
    gaps, train, held = [], [], []
    for r in log:
        if "held_out_loss" in r and r["step"] > last - 1000:
            window = [train_at[s] for s in range(r["step"] - 49, r["step"] + 1) if s in train_at]
            t, h = sum(window) / len(window) / math.log(2), r["held_out_loss"] / math.log(2)
            train.append(t)
            held.append(h)
            gaps.append(h - t)
    t, h = sum(train) / len(train), sum(held) / len(held)
    print(
        f"last 1,000 steps, {len(held)} measurements: training {t:.3f}, held out {h:.3f} bits per byte"
    )
    print(
        f"held out minus training: {sum(gaps) / len(gaps):+.3f} (from {min(gaps):+.3f} to {max(gaps):+.3f})"
    )
    print(f"equally likely next bytes: training {2**t:.3f}, held out {2**h:.3f}")
    assert abs(h - t) < 0.05  # the model learned the template, not the training documents
    assert 2**h < 1.2


if __name__ == "__main__":
    main()
