"""Chapter 02's recall test for a base model: a fact early in a long context, asked for at the end.

Chapter 02 planted facts in long conversations and asked for them at the end. A base model has
no questions, so the test asks by repeating the start of the sentence: ``My project code is
KX-482.`` stands at the start of the context, a stretch of held-out web text follows, and the
context ends with ``My project code is``. The model has recalled the fact when greedy decoding
writes the code. Codes are drawn fresh for every trial (two letters, three digits), so they can
only come from the context.

Besides the share of codes written out, the test reports the bits the model needs for the code
with the fact in the context against without it: a model that cannot see the fact needs about
the bits of a random code.

Two simpler measurements go with it. ``repeat`` asks whether the model copies at all: a passage
of held-out text, filler, and the same passage again; a model that can look back needs far
fewer bits the second time. ``position_bits`` gives the loss at each position of long windows
of held-out text: a model that fails beyond its trained length shows it as loss that rises with
the position.

>>> t = trials(n=2, length=64, tokens=list(range(4096)) * 8)[0]
>>> t.code[:1].isalpha(), t.context.count(t.code)
(True, 1)
"""

from __future__ import annotations

import math
import random
import string
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from lab.chat.conversations import fact_sentence
from lab.core.stats import wilson
from lab.data.mix import lab_tokenizer
from lab.model.gpt import GPT

LENGTHS = (128, 256, 512, 768, 1024)


@dataclass(frozen=True)
class Trial:
    code: str
    context: str  # fact, filler, and the start of the sentence again
    filler_tokens: int


def _code(rng: random.Random) -> str:
    letters = "".join(rng.choice(string.ascii_uppercase) for _ in range(2))
    return f"{letters}-{rng.randint(100, 999)}"


def trials(n: int, length: int, tokens: list[int], seed: int = 0, tok=None) -> list[Trial]:
    """``n`` contexts of about ``length`` tokens, each with a fresh code and its own filler."""
    tok = tok or lab_tokenizer()
    rng = random.Random(f"recall-{seed}-{length}")
    out = []
    for _ in range(n):
        code = _code(rng)
        fact = fact_sentence("project_code", code)
        ask = "\n\n" + fact_sentence("project_code", "{v}").split("{v}")[0].rstrip()
        room = length - len(tok.encode(fact + " ")) - len(tok.encode(ask)) - 6
        start = rng.randrange(0, len(tokens) - room)
        filler = tok.decode(tokens[start : start + room])
        out.append(Trial(code, f"{fact}\n\n{filler}{ask}", room))
    return out


@torch.no_grad()
def score(model: GPT, trial: Trial, tok=None) -> tuple[bool, float]:
    """Does greedy decoding write the code, and how many bits do its tokens cost?"""
    tok = tok or lab_tokenizer()
    prefix = tok.encode(trial.context)
    target = tok.encode(trial.context + " " + trial.code)[len(prefix) :]
    x = torch.tensor([prefix + target], device=next(model.parameters()).device)
    model.eval()
    logits = model(x[:, -model.cfg.max_seq :]).logits[0]
    pos = logits.shape[0] - len(target) - 1
    logp = F.log_softmax(logits[pos : pos + len(target)].float(), -1)
    bits = -float(logp.gather(1, x[0, -len(target) :, None]).sum()) / math.log(2)
    greedy = logp.argmax(-1).tolist() == target
    return greedy, bits


@dataclass(frozen=True)
class Recall:
    length: int
    hits: int
    n: int
    bits: float  # mean bits for the code with the fact in the context
    bits_without: float  # the same codes after filler of the same length, without the fact

    @property
    def interval(self) -> tuple[float, float]:
        return wilson(self.hits, self.n)


def recall(
    model: GPT, tokens: list[int], length: int, n: int = 64, seed: int = 0, tok=None
) -> Recall:
    ts = trials(n, length, tokens, seed, tok)
    with_fact = [score(model, t, tok) for t in ts]
    without = []
    for t in ts:  # the fact sentence replaced by one about someone else's code of the same form
        other = fact_sentence("project_code", "QQ-000")
        stripped = t.context.replace(fact_sentence("project_code", t.code), other, 1)
        without.append(score(model, Trial(t.code, stripped, t.filler_tokens), tok)[1])
    hits = sum(g for g, _ in with_fact)
    return Recall(
        length,
        hits,
        n,
        sum(b for _, b in with_fact) / n,
        sum(without) / n,
    )


def _bits(model: GPT, x: torch.Tensor) -> torch.Tensor:
    """Bits for every next token of the rows of ``x``: shape (rows, length - 1)."""
    model.eval()
    x = x.to(next(model.parameters()).device)
    logits = model(x[:, :-1]).logits.float()
    nats = F.cross_entropy(logits.transpose(1, 2), x[:, 1:], reduction="none")
    return (nats / math.log(2)).cpu()


@torch.no_grad()
def repeat(
    model: GPT, tokens, length: int, n: int = 32, span: int = 32, seed: int = 0
) -> np.ndarray:
    """Bits per token of a passage of ``span`` tokens at the end of a context of ``length``, when
    the same passage stood at its start (column 0) and when another passage did (column 1).
    The first 8 tokens of the passage are not scored: the model has to recognize it first.
    Returns one row per trial."""
    rng = random.Random(f"repeat-{seed}-{length}")
    tokens = list(tokens)
    out = []
    for _ in range(n):
        a, b, c = (rng.randrange(0, len(tokens) - length) for _ in range(3))
        passage, other = tokens[a : a + span], tokens[c : c + span]
        filler = tokens[b : b + length - 2 * span]
        x = torch.tensor([passage + filler + passage, other + filler + passage])
        bits = _bits(model, x)[:, -(span - 8) :]
        out.append(bits.mean(1).tolist())
    return np.array(out)


@torch.no_grad()
def position_bits(model: GPT, tokens, length: int, n: int = 32, buckets: int = 8) -> np.ndarray:
    """Bits per token of ``n`` consecutive windows of ``length`` held-out tokens, averaged within
    ``buckets`` equal stretches of positions: shape (n, buckets), one row per window."""
    x = torch.as_tensor(np.asarray(tokens[: n * length], dtype=np.int64)).view(n, length)
    bits = _bits(model, x)  # positions 1 .. length - 1
    edges = np.linspace(0, length - 1, buckets + 1).astype(int)
    return np.stack(
        [bits[:, a:b].mean(1).numpy() for a, b in zip(edges[:-1], edges[1:], strict=True)], 1
    )
