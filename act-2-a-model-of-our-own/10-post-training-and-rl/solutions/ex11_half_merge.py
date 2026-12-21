"""Exercise 10.11: what does the half-way merge of the base and the distilled model get wrong?

The half-way merge is right on 627 of the 1,000 tickets, against 833 for the distilled model, and
the lost answers are not lost to silence: its wrong writes rise from 103 to 273, its missed
writes only from 64 to 100. Half of the task vector moves the model far enough to answer in the
format, not far enough to answer right: it writes an action where the distilled model would
have written the right one, and the action is often a write. For the customer a wrong write is
the expensive error (lesson 10.1), so a merge that keeps the format but not the decision is
worse than either end of the line.

    uv run python act-2-a-model-of-our-own/10-post-training-and-rl/solutions/ex11_half_merge.py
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
    half = half_merge_outcomes()
    print("half-way: ", dict(half))
    start = ex.error_kinds("sft-anthropic")
    assert half["right"] < start["right"] and half["wrong write"] > 2 * start["wrong write"]
