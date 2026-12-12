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
    raise NotImplementedError


def trials(n: int, length: int, tokens: list[int], seed: int = 0, tok=None) -> list[Trial]:
    """``n`` contexts of about ``length`` tokens, each with a fresh code and its own filler."""
    raise NotImplementedError


@torch.no_grad()
def score(model: GPT, trial: Trial, tok=None) -> tuple[bool, float]:
    """Does greedy decoding write the code, and how many bits do its tokens cost?"""
    raise NotImplementedError


@dataclass(frozen=True)
class Recall:
    length: int
    hits: int
    n: int
    bits: float  # mean bits for the code with the fact in the context
    bits_without: float  # the same codes after filler of the same length, without the fact

    @property
    def interval(self) -> tuple[float, float]:
        raise NotImplementedError


def recall(
    model: GPT, tokens: list[int], length: int, n: int = 64, seed: int = 0, tok=None
) -> Recall:
    raise NotImplementedError


def _bits(model: GPT, x: torch.Tensor) -> torch.Tensor:
    """Bits for every next token of the rows of ``x``: shape (rows, length - 1)."""
    raise NotImplementedError


@torch.no_grad()
def repeat(
    model: GPT, tokens, length: int, n: int = 32, span: int = 32, seed: int = 0
) -> np.ndarray:
    """Bits per token of a passage of ``span`` tokens at the end of a context of ``length``, when
    the same passage stood at its start (column 0) and when another passage did (column 1).
    The first 8 tokens of the passage are not scored: the model has to recognize it first.
    Returns one row per trial."""
    raise NotImplementedError


@torch.no_grad()
def position_bits(model: GPT, tokens, length: int, n: int = 32, buckets: int = 8) -> np.ndarray:
    """Bits per token of ``n`` consecutive windows of ``length`` held-out tokens, averaged within
    ``buckets`` equal stretches of positions: shape (n, buckets), one row per window."""
    raise NotImplementedError
