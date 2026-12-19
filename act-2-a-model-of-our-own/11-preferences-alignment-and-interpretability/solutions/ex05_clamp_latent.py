"""Exercise 11.5: can the latent of booked visits steer the card model?

Set at every token to three times its mean value on booked training cards, the latent changes
6 of 300 actions on cards of other cases (at its mean value, 3): four escalations become notes,
two visits become escalations. A booked visit is answered with a note, so the changes point
the way the latent's meaning would predict, but 2 percent of the cards is not a lever. As with
removing it in the lesson, the model's decision does not run through this one direction.

    uv run python act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/solutions/ex05_clamp_latent.py
"""

from __future__ import annotations

import collections
import itertools

import torch

from lab.align import sae as S
from lab.posttrain import cards as C
from lab.posttrain import train as T

torch.set_num_threads(4)


def clamp(case: str = "booked", scale: float = 3.0, n: int = 300) -> collections.Counter:
    """Changed actions (before, after), by action kind, on ``n`` test cards of other cases."""
    rec, sae = S.load()
    model = T.load_model(S.MODEL)
    latent = rec.final["latents"][case]["latent"]
    train = list(itertools.islice(C.stream(list(C.TRAIN_SEEDS), seed=rec.config["seed"]), 1000))
    with torch.no_grad():
        z = sae.encode(S.activations(model, train, last_only=True))
        inside = torch.tensor([c.case == case for c in train])
        value = scale * float(z[inside, latent].mean())
    test = T.eval_cards()
    other = [i for i, c in enumerate(test) if c.case != case][:n]
    after = S.actions_with(
        model, [test[i] for i in other], {S.HOOK: S.with_latent(sae, latent, value)}
    )
    before = rec.final["actions"]
    kind = lambda a: a.split()[0] if a else ""  # noqa: E731
    return collections.Counter(
        (kind(before[i]), kind(a)) for i, a in zip(other, after, strict=True) if before[i] != a
    )


if __name__ == "__main__":
    changed = clamp()
    print(f"changed {sum(changed.values())} of 300:", dict(changed))
    assert 0 < sum(changed.values()) < 300 * 0.05
