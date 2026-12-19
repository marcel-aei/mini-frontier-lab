"""Exercise 09.11: the models continued at 1,024 tokens, asked at 2,048.

At 2,048 positions the slowest rotary pairs go twice as far as any of the three continuations
saw, the situation of the base model at 512, one step up. The solution recomputes the loss by
position of the raised-base model at 2,048 and compares it with the recording, then prints, for
the base model and the three continuations, how much higher the loss is in the last quarter of
the window (positions 1,536 to 2,047) than in the first (0 to 511), with a bootstrap interval
over the 32 windows.

All four rise; none of the remedies carries beyond the length it was trained at. The base model
rises most (0.67 bits per token), then interpolation (0.51), the raised base (0.44) and the
positions as they are (0.29). On the same windows the differences are clear: the raised base
rises 0.15 more than plain positions (0.13 to 0.17), interpolation 0.07 more than the raised
base. Each continuation was trained once, so the seed noise is the base model's, about 0.03 bits
per token (0.009 bits per byte at 3.4 bytes per token): the differences are several times as
large. The order is the reverse of the usual argument for the remedies. Interpolation and the
raised base keep the angles familiar only up to the length they were set for; past it, they
squeeze the angles further, and the model learned less about distances than the one that saw
the positions as they are. At 1,024 the three were within about one seed noise of each other. A
method that wins at its target length can lose beyond it, and the only way to know is to
measure beyond it.

    uv run python act-2-a-model-of-our-own/09-pretraining/solutions/ex11_twice_as_long.py
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch

from lab.model.gpt import GPT
from lab.pretrain import context, data
from lab.pretrain import examples as ex

NAMES = {
    "base-s0": "base, not continued",
    "ctx-plain": "as they are",
    "ctx-interp": "interpolated",
    "ctx-base": "raised base",
}


def at_length(name: str, length: int) -> GPT:
    trained = ex.record(name).model()
    model = GPT(replace(trained.cfg, max_seq=length))
    model.load_state_dict(trained.state_dict())  # the rotary tables are not in it
    return model.eval()


def main() -> None:
    torch.set_num_threads(4)
    table = ex.context_table()
    filler = data.val_head_tokens()
    windows = 8  # recompute the first 8 of the 32 recorded windows
    bits = context.position_bits(at_length("ctx-base", 2048), filler, 2048, n=windows)
    recorded = np.array(table["ctx-base"]["positions"]["2048"])[:windows]
    print(f"recomputed = recorded: {np.allclose(bits, recorded, atol=1e-3)}")
    rise = {}
    for name, label in NAMES.items():
        p = np.array(table[name]["positions"]["2048"])
        rise[name] = p[:, -2:].mean(1) - p[:, :2].mean(1)  # one value per window
        mean, low, high = ex.mean_interval(rise[name])
        print(
            f"{label:>20}: last quarter - first quarter = {mean:+.2f} ({low:+.2f} to {high:+.2f}) bits per token"
        )
    pairs = {}
    for a, b in (("ctx-base", "ctx-plain"), ("ctx-interp", "ctx-base"), ("base-s0", "ctx-interp")):
        pairs[a, b] = ex.mean_interval(rise[a] - rise[b])  # paired: the same windows
        mean, low, high = pairs[a, b]
        print(f"rise of {NAMES[a]} - rise of {NAMES[b]}: {mean:+.2f} ({low:+.2f} to {high:+.2f})")
    assert np.allclose(bits, recorded, atol=1e-3)
    assert all(ex.mean_interval(r)[1] > 0 for r in rise.values())  # every model rises
    assert pairs["ctx-base", "ctx-plain"][1] > 0  # the raised base rises more than plain


if __name__ == "__main__":
    main()
