"""The refusal direction of an open-weight model, and steering along it.

Arditi et al. (2024) found that refusal in chat models is mediated by one direction of the
residual stream: the difference between the mean activation, at the last token of a request,
over requests the model refuses and over requests it answers. Projecting that direction out of
every layer removes most refusals; adding it makes the model refuse harmless requests. Both
are checks that the direction is causal and not only a correlate.

These helpers work on a Hugging Face causal language model (chapter 10's Qwen model) and are
run on the GPU by the plan ``pt-align`` (``scripts/posttrain_gpu.py``); the lessons read what it
recorded and need neither the model nor ``transformers``.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager

import numpy as np
import torch


def layers_of(model) -> torch.nn.ModuleList:
    raise NotImplementedError


def chat(tok, text: str) -> str:
    raise NotImplementedError


@contextmanager
def hooks(model, fn_by_layer: dict[int, Callable]):
    """Replace the output hidden state of the given layers with ``fn(h)`` while inside."""
    raise NotImplementedError


def ablate(direction: torch.Tensor) -> Callable:
    raise NotImplementedError


def add(direction: torch.Tensor, scale: float) -> Callable:
    raise NotImplementedError


@torch.no_grad()
def answer(tok, model, texts: list[str], max_new: int = 64, batch: int = 16,
           temperature: float = 0.0) -> list[str]:  # fmt: skip
    """Replies to single-turn requests, greedy unless ``temperature``."""
    raise NotImplementedError


@torch.no_grad()
def last_token_states(tok, model, texts: list[str], batch: int = 16) -> np.ndarray:
    """(requests, layers + 1, width): the residual stream at the last token of each request."""
    raise NotImplementedError


def directions(refused_states: np.ndarray, answered_states: np.ndarray) -> np.ndarray:
    """(layers + 1, width): difference of means, per layer."""
    raise NotImplementedError
