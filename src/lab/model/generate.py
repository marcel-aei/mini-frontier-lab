"""Generation: one token at a time, with a KV cache, sampling, and log-probabilities.

A model gives a distribution over the next token. Generation picks one, appends it and asks
again. Without a cache every step recomputes all earlier positions; with one, each step computes
only the new token and reads the keys and values of the earlier ones. Sampling decides how the
token is picked; the log-probability of the picked token is what RL (chapter 10) and the router
need from a model, and what a provider's API returns as ``logprobs``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch.utils.flop_counter import FlopCounterMode

from lab.model.count import matmul_params
from lab.model.gpt import GPT, GPTConfig


def filter_logits(
    logits: torch.Tensor, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0
) -> torch.Tensor:
    """Logits of the distribution that is sampled from: divided by the temperature, then cut to
    the ``top_k`` largest and to the smallest set whose probability reaches ``top_p``."""
    raise NotImplementedError


@dataclass
class Generation:
    tokens: list[int]  # the generated tokens, without the prompt
    logprobs: list[float]  # log-probability of each under the model at temperature 1
    flops: int = 0


@torch.no_grad()
def generate(
    model: GPT,
    prompt: list[int],
    new_tokens: int,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    seed: int = 0,
    cache: bool = True,
    count_flops: bool = False,
) -> Generation:
    """Continue ``prompt``. Temperature 0 is greedy: always the most likely token."""
    raise NotImplementedError


@torch.no_grad()
def token_logprobs(model: GPT, ids: list[int]) -> torch.Tensor:
    """Log-probability of each token given the ones before it (the first token has none)."""
    raise NotImplementedError


def generation_flops(cfg: GPTConfig, prompt: int, new_tokens: int, cache: bool = True) -> int:
    """Forecast of the FLOPs to generate ``new_tokens`` after a prompt of ``prompt`` tokens.

    With a cache the prompt is computed once (prefill), then each new token costs its matrix
    multiplications and attention over the positions so far (decode). Without a cache step t
    recomputes all ``prompt + t`` positions.
    """
    raise NotImplementedError
