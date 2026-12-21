"""A language model as a policy: prompts in, completions out, with the log-probabilities that
supervised fine-tuning and reinforcement learning both need.

Everything here works on right-padded batches. A causal model never looks to the right, so the
padding after a sequence cannot change any logit of the sequence; only the positions that are
read have to be chosen with care. That keeps the code free of attention masks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lab.model.gpt import GPT

PAD = 0
STOP = "\n"  # a completion ends with its first line


@dataclass
class Batch:
    """Token ids, right-padded, and a mask of the positions whose next token is trained on."""

    ids: torch.Tensor  # (b, t)
    target: torch.Tensor  # (b, t): ids shifted left by one
    mask: torch.Tensor  # (b, t): 1 where target is a completion token

    @property
    def tokens(self) -> int:
        return int(self.mask.sum())


def batch(prompts: Sequence[list[int]], completions: Sequence[list[int]]) -> Batch:
    """Prompt plus completion per row; only the completion is predicted (the loss mask)."""
    rows = [p + c for p, c in zip(prompts, completions, strict=True)]
    t = max(len(r) for r in rows)
    ids = torch.full((len(rows), t), PAD, dtype=torch.long)
    mask = torch.zeros((len(rows), t))
    for i, (p, r) in enumerate(zip(prompts, rows, strict=True)):
        ids[i, : len(r)] = torch.tensor(r)
        mask[i, len(p) - 1 : len(r) - 1] = 1.0  # the position before a token predicts it
    target = torch.cat([ids[:, 1:], torch.full((len(rows), 1), PAD)], dim=1)
    return Batch(ids, target, mask)


def token_logprobs(model: GPT, b: Batch) -> torch.Tensor:
    """log pi(token | prefix) at every position, zero outside the mask: (b, t)."""
    logits = model(b.ids).logits.float()
    lp = -F.cross_entropy(logits.transpose(1, 2), b.target, reduction="none")
    return lp * b.mask


def sequence_logprobs(model: GPT, b: Batch) -> torch.Tensor:
    """log pi(completion | prompt) per row."""
    return token_logprobs(model, b).sum(dim=1)


@torch.no_grad()
def sample(
    model: GPT,
    prompts: Sequence[list[int]],
    stop: int,
    max_new: int = 12,
    temperature: float = 1.0,
    generator: torch.Generator | None = None,
) -> list[list[int]]:
    """One completion per prompt, ending with ``stop`` or after ``max_new`` tokens.
    ``temperature`` 0 is greedy decoding. Prompts of equal length share one batch and a KV
    cache, so every prompt is read once and every new token costs one position."""
    out: list[list[int]] = [[] for _ in prompts]
    by_length: dict[int, list[int]] = {}
    for i, p in enumerate(prompts):
        by_length.setdefault(len(p), []).append(i)
    for _, rows in sorted(by_length.items()):
        ids = torch.tensor([prompts[i] for i in rows])
        for i, completion in zip(rows, _sample_equal(model, ids, stop, max_new, temperature,
                                                     generator), strict=True):  # fmt: skip
            out[i] = completion
    return out


def _sample_equal(model, ids, stop, max_new, temperature, generator) -> list[list[int]]:
    n = ids.shape[0]
    if (ids == ids[0]).all():  # a group: one prompt, many samples; read it once
        o = model(ids[:1])
        cache = [(k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in o.cache]
        logits = o.logits[:, -1].float().expand(n, -1)
    else:
        o = model(ids)
        cache, logits = o.cache, o.logits[:, -1].float()
    done = torch.zeros(n, dtype=torch.bool)
    out: list[list[int]] = [[] for _ in range(n)]
    for step in range(max_new):
        if temperature == 0:
            nxt = logits.argmax(-1)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        for i in torch.nonzero(~done).flatten().tolist():
            out[i].append(int(nxt[i]))
        done |= nxt == stop
        if done.all() or step == max_new - 1 or ids.shape[1] + step + 1 >= model.cfg.max_seq:
            break
        o = model(nxt[:, None], cache=cache)
        cache, logits = o.cache, o.logits[:, -1].float()
    return out
