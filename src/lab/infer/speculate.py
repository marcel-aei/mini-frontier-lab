"""Speculative decoding: guess several tokens cheaply, let the model check them in one step.

A decode step of the customer's model takes about the same time for one new token or for five
(chapter 12: it waits for launches and memory, not for multiplications). So a *draft* proposes
``k`` tokens, the model computes its predictions at all of them in one step, and the longest
prefix it agrees with is kept. One more token always comes for free: the model's own prediction
after the last accepted one.

Agreement does not mean equality. ``check`` accepts a token ``x`` that the draft drew from ``q``
with probability ``min(1, p(x) / q(x))``, and after a rejection draws from what is left,
``max(p - q, 0)`` normalized. The tokens that come out are then distributed exactly as if the
model had drawn each of them itself (Leviathan et al.; Chen et al.): the draft decides the speed,
never the text's distribution.

* ``expected_tokens``: tokens per step from the acceptance rate, and ``speedup`` with the prices
  of the draft and of the longer step;
* ``NgramDraft`` looks the last tokens up in the text so far; ``CountDraft`` and ``ModelDraft`` ask
  a smaller model;
* ``decode`` runs any model of the lab with any draft and counts what was accepted.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import torch


def expected_tokens(acceptance: float | Sequence[float], k: int) -> float:
    """Tokens a step yields with ``k`` drafted ones: ``1 + a_1 + a_1 a_2 + ...``. ``acceptance``:
    the probability that a drafted token is accepted given that all before it were, one number
    or one per position."""
    rates = [acceptance] * k if isinstance(acceptance, (int, float)) else list(acceptance)[:k]
    if len(rates) < k:
        raise ValueError(f"{k} draft positions need {k} acceptance rates")
    total, alive = 1.0, 1.0
    for a in rates:
        alive *= a
        total += alive
    return total


def conditional(accepted_per_position: Sequence[int], drafts: int) -> list[float]:
    """Acceptance per position given that the positions before it were accepted, from counts of
    accepted tokens per position."""
    before, out = drafts, []
    for n in accepted_per_position:
        out.append(n / before if before else 0.0)
        before = n
    return out


def speedup(acceptance, k: int, step: Callable[[int], float], draft: float = 0.0) -> float:
    """Tokens per second with ``k`` drafted tokens relative to none. ``step(n)``: seconds of a
    step that computes ``n`` tokens per sequence; ``draft``: seconds per drafted token."""
    return expected_tokens(acceptance, k) * step(1) / (step(k + 1) + k * draft)


def check(p: torch.Tensor, q: torch.Tensor, token: int, generator=None) -> tuple[bool, int]:
    """Whether ``token``, drawn from ``q``, stands for a draw from ``p``; if not, the token that
    replaces it."""
    if torch.rand((), generator=generator) * q[token] < p[token]:
        return True, token
    rest = (p - q).clamp_min(0)
    return False, int(torch.multinomial(rest / rest.sum(), 1, generator=generator))


class NgramDraft:
    """Copies: finds the last place where the text already contained its final ``n`` tokens
    (``n`` from ``longest`` down to ``shortest``) and proposes what followed there. No model, no
    GPU; the proposal is certain, so its ``q`` is one at the proposed token."""

    def __init__(self, longest: int = 4, shortest: int = 2):
        self.longest, self.shortest = longest, shortest

    def propose(self, tokens: Sequence[int], k: int) -> list[int]:
        tokens = list(tokens)
        for n in range(min(self.longest, len(tokens) - 1), self.shortest - 1, -1):
            tail = tokens[-n:]
            for i in range(len(tokens) - n - 1, -1, -1):
                if tokens[i : i + n] == tail:
                    return tokens[i + n : i + n + k]
        return []

    def __call__(self, tokens, k: int, temperature: float, generator=None):
        return [(t, None) for t in self.propose(tokens, k)]


class ModelDraft:
    """A smaller model drafts, one step per token."""

    def __init__(self, model):
        self.model = model

    def __call__(self, tokens, k: int, temperature: float, generator=None):
        out, text = [], list(tokens)
        for _ in range(k):
            q = distribution(logits_of(self.model, text)[-1], temperature)
            t = int(torch.multinomial(q, 1, generator=generator))
            out.append((t, q))
            text.append(t)
        return out


class CountDraft:
    """The smallest draft model there is: how often each token followed the last ``order`` tokens
    in a training text, backing off to a shorter context where the longer one was never seen."""

    def __init__(self, text: Sequence[int], vocab: int, order: int = 4):
        self.vocab, self.order = vocab, order
        self.counts: list[dict[tuple[int, ...], dict[int, int]]] = [{} for _ in range(order + 1)]
        text = list(text)
        for n in range(order + 1):
            table = self.counts[n]
            for i in range(n, len(text)):
                row = table.setdefault(tuple(text[i - n : i]), {})
                row[text[i]] = row.get(text[i], 0) + 1

    def predict(self, tokens: Sequence[int], temperature: float) -> torch.Tensor:
        for n in range(min(self.order, len(tokens)), -1, -1):
            row = self.counts[n].get(tuple(tokens[len(tokens) - n :]))
            if row:
                p = torch.zeros(self.vocab)
                p[list(row)] = torch.tensor(list(row.values()), dtype=torch.float)
                return distribution(p.log(), temperature)
        raise ValueError("a draft counted on an empty text")

    def __call__(self, tokens, k: int, temperature: float, generator=None):
        out, text = [], list(tokens[-self.order :])
        for _ in range(k):
            q = self.predict(text, temperature)
            t = int(torch.multinomial(q, 1, generator=generator))
            out.append((t, q))
            text.append(t)
        return out


def distribution(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0:
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()
    return torch.softmax(logits.float() / temperature, -1)


@torch.no_grad()
def logits_of(model, tokens: Sequence[int]) -> torch.Tensor:
    """(positions, vocabulary) of a lab GPT or of any callable from ids to logits."""
    out = model(torch.tensor([list(tokens)]))
    return getattr(out, "logits", out)[0]


@dataclass
class Counts:
    tokens: list[int] = field(default_factory=list)  # what was generated
    steps: int = 0  # steps of the model
    drafts: int = 0  # steps that had a draft
    proposed: int = 0
    accepted: list[int] = field(default_factory=list)  # per draft position

    @property
    def tokens_per_step(self) -> float:
        return len(self.tokens) / max(self.steps, 1)


def pooled(runs: Sequence[Counts]) -> Counts:
    """Several texts' counts as one."""
    out = Counts(accepted=[0] * max((len(r.accepted) for r in runs), default=0))
    for r in runs:
        out.tokens += r.tokens
        out.steps, out.drafts = out.steps + r.steps, out.drafts + r.drafts
        out.proposed += r.proposed
        for i, n in enumerate(r.accepted):
            out.accepted[i] += n
    return out


def decode(model, draft, prompt: Sequence[int], n: int, k: int, temperature: float = 1.0,
           generator: torch.Generator | None = None) -> Counts:  # fmt: skip
    """``n`` tokens after ``prompt``, ``k`` drafted per step (``draft`` None: plain decoding). The
    text is recomputed in every step: this counts steps, it does not time them."""
    text, out = list(prompt), Counts(accepted=[0] * k)
    while len(out.tokens) < n:
        guess = draft(text, k, temperature, generator) if draft and k else []
        logits = logits_of(model, text + [t for t, _ in guess])
        at = len(text) - 1
        new: list[int] = []
        for i, (t, q) in enumerate(guess):
            p = distribution(logits[at + i], temperature)
            q = torch.nn.functional.one_hot(torch.tensor(t), len(p)).float() if q is None else q
            ok, t = check(p, q, t, generator)
            new.append(t)
            if not ok:
                break
            out.accepted[i] += 1
        else:
            p = distribution(logits[at + len(guess)], temperature)
            new.append(int(torch.multinomial(p, 1, generator=generator)))
        out.steps += 1
        out.drafts += bool(guess)
        out.proposed += len(guess)
        out.tokens += new
        text += new
    out.tokens = out.tokens[:n]
    return out
