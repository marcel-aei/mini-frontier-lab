"""Exercise 14.10: does the count draft's acceptance rise or fall when the model writes greedily
instead of sampling, and what does that do to the tokens per step at k = 4?

Greedily, model and draft each name one token, and a guess is accepted when they are equal.
Sampling accepts a guess in proportion to the overlap of the two distributions. Neither is larger
by rule. On these documents the two come out alike, about 3.4 tokens per step: most bytes are
nearly certain for model and draft, and there the overlap and the agreement are the same thing.

    uv run python act-3-scale-and-operate/14-inference-efficiency/solutions/ex10_greedy_drafts.py
"""

from __future__ import annotations

import torch

from lab.infer import speculate as S
from lab.model import examples as M
from lab.model.data import Corpus


def run(temperature: float, k: int = 4, n: int = 12) -> S.Counts:
    model, _ = M.docs_model()
    corpus = Corpus.make(40)
    draft = S.CountDraft(corpus.train.tolist()[:400_000], 256, 4)
    held = corpus.held_out.tolist()
    g = torch.Generator().manual_seed(k)
    return S.pooled([S.decode(model, draft, held[i * 3000 : i * 3000 + 128], 96, k, temperature, g)
                     for i in range(n)])  # fmt: skip


if __name__ == "__main__":
    out = {}
    for name, t in (("sampled", 1.0), ("greedy", 0.0)):
        r = out[name] = run(t)
        a = S.conditional(r.accepted, r.drafts)
        print(f"{name:8s} accepted per position {', '.join(f'{x:.2f}' for x in a)}; "
              f"{r.tokens_per_step:.2f} tokens per step, formula {S.expected_tokens(a, 4):.2f}")  # fmt: skip
        assert abs(r.tokens_per_step / S.expected_tokens(a, 4) - 1) < 0.05
