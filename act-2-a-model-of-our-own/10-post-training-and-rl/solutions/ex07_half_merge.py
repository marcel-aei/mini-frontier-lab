"""Exercise 10.7: what does the half-way merge of the base and the distilled model get wrong?

RESULT

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex07_half_merge.py
"""

from __future__ import annotations

import torch

from lab.posttrain import examples as ex
from lab.posttrain import merge as M
from lab.posttrain import train as T

torch.set_num_threads(1)


def half_merge_outcomes(a: str = "base-s0", b: str = "sft-anthropic", lam: float = 0.5):
    model = T.load_model(b)
    model.load_state_dict(M.interpolate(T.load_model(a).state_dict(), model.state_dict(), lam))
    with torch.no_grad():
        actions = T.evaluate(model)
    return T.outcomes(T.eval_cards(), actions)


if __name__ == "__main__":
    print("distilled:", dict(ex.error_kinds("sft-anthropic")))
    print("half-way: ", dict(half_merge_outcomes()))
