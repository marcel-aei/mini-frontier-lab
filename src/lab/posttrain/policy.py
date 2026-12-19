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
        raise NotImplementedError


def batch(prompts: Sequence[list[int]], completions: Sequence[list[int]]) -> Batch:
    """Prompt plus completion per row; only the completion is predicted (the loss mask)."""
    raise NotImplementedError


def token_logprobs(model: GPT, b: Batch) -> torch.Tensor:
    """log pi(token | prefix) at every position, zero outside the mask: (b, t)."""
    raise NotImplementedError


def sequence_logprobs(model: GPT, b: Batch) -> torch.Tensor:
    """log pi(completion | prompt) per row."""
    raise NotImplementedError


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
    raise NotImplementedError


def _sample_equal(model, ids, stop, max_new, temperature, generator) -> list[list[int]]:
    raise NotImplementedError
