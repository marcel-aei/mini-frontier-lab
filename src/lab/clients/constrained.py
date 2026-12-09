r"""Constrained decoding in miniature: a toy LM and a grammar as a mask.

At every step the grammar allows only a subset ``A(s)`` of the vocabulary. We set the logits of
all other tokens to minus infinity and renormalize:

.. math::

    \tilde p(x \mid s) = \frac{p(x)\,\mathbf{1}[x \in A(s)]}{\sum_{x' \in A(s)} p(x')}

Every output is then valid. The price: the mask shifts probability mass. If the model wants to
say something the schema does not allow, its opinion lands on one of the allowed values.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EOS = "<eos>"

# Small vocabulary: JSON pieces, values, and some chatter that models like to put first.
VOCAB: list[str] = [
    "{",
    "}",
    '"sentiment"',
    '"score"',
    ":",
    ",",
    '"pos"',
    '"neg"',
    '"mixed"',
    *[str(d) for d in range(10)],
    "Sure,",
    " here",
    " is",
    " the",
    " JSON:",
    "```",
    EOS,
]
TOKEN_ID = {t: i for i, t in enumerate(VOCAB)}

# Grammar for {"sentiment": "pos"|"neg", "score": 0-9} as a sequence of allowed sets.
GRAMMAR: list[set[str]] = [
    {"{"},
    {'"sentiment"'},
    {":"},
    {'"pos"', '"neg"'},
    {","},
    {'"score"'},
    {":"},
    {str(d) for d in range(10)},
    {"}"},
    {EOS},
]

SCHEMA = {
    "type": "object",
    "properties": {
        "sentiment": {"type": "string", "enum": ["pos", "neg"]},
        "score": {"type": "integer", "minimum": 0, "maximum": 9},
    },
    "required": ["sentiment", "score"],
    "additionalProperties": False,
}

CHATTER = ("Sure,", " here", " is", " the", " JSON:", "```")


def allowed_mask(state: int, grammar: list[set[str]] | None = None) -> np.ndarray:
    grammar = GRAMMAR if grammar is None else grammar
    mask = np.zeros(len(VOCAB), dtype=bool)
    if state < len(grammar):
        for tok in grammar[state]:
            mask[TOKEN_ID[tok]] = True
    return mask


@dataclass
class ToyLM:
    """A toy language model that *mostly* knows JSON.

    The logits depend on the text so far, like in a real model:

    * Before the first brace it likes to chat ('Sure, here is the JSON:'), strength ``chattiness``.
    * After that it knows the structure and prefers the next grammar step, strength ``json_skill``.
    * For the sentiment it has its own opinion: it thinks the text is 'mixed', a value the schema
      does not allow.
    * Plus noise, so it makes mistakes.
    """

    seed: int = 0
    chattiness: float = 2.0
    json_skill: float = 6.0
    noise: float = 1.0
    opinion: dict[str, float] = field(
        default_factory=lambda: {'"mixed"': 0.5, '"pos"': 0.4, '"neg"': 0.0}
    )

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = len(VOCAB)
        self.W = rng.normal(0.0, self.noise, size=(n + 1, n))  # row n = start of sequence

    def logits(self, history: list[int]) -> np.ndarray:
        prev = history[-1] if history else len(VOCAB)
        z = self.W[prev].copy()
        brace = TOKEN_ID["{"]
        if brace not in history:
            for t in CHATTER:
                z[TOKEN_ID[t]] += self.chattiness
            z[brace] += self.json_skill
            return z
        step = len(history) - history.index(brace)
        if step < len(GRAMMAR):
            for t in GRAMMAR[step]:
                z[TOKEN_ID[t]] += self.json_skill
        if step == 3:  # the sentiment value: here the model has an opinion
            for t, bonus in self.opinion.items():
                z[TOKEN_ID[t]] += bonus + (0 if t in GRAMMAR[3] else self.json_skill)
        return z


def softmax(z: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = z / max(temperature, 1e-6)
    z = z - z[np.isfinite(z)].max()
    e = np.exp(z)
    return e / e.sum()


def generate(
    lm: ToyLM,
    rng: np.random.Generator,
    *,
    constrained: bool,
    temperature: float = 1.0,
    max_len: int = 16,
    grammar: list[set[str]] | None = None,
) -> list[str]:
    history: list[int] = []
    for state in range(max_len):
        z = lm.logits(history)
        if constrained:
            z[~allowed_mask(state, grammar)] = -np.inf
        tok = int(rng.choice(len(VOCAB), p=softmax(z, temperature)))
        if VOCAB[tok] == EOS:
            break
        history.append(tok)
    return [VOCAB[t] for t in history]


def detokenize(tokens: list[str]) -> str:
    return "".join(tokens)


def is_valid(tokens: list[str], schema: dict | None = None) -> bool:
    from lab.clients.structured import parse_json

    value, errors = parse_json(detokenize(tokens), SCHEMA if schema is None else schema)
    return value is not None and not errors
