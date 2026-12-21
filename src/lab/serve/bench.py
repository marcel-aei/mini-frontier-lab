"""Timed steps of the engine at chosen shapes: the measurements a step-time model is fitted on.

``step_grid`` builds sequences of the wanted lengths directly in the pool (each with its own
blocks, filled with random tokens: the time of a step does not depend on what the tokens are),
and times one step for each shape: a decode of ``batch`` sequences at ``context`` tokens, a
prefill of ``tokens`` new tokens after ``start`` cached ones, or both in one step; with
``spread``, the decoders' lengths are spread evenly up to ``context``, so that they fall into
several of the engine's groups (``lab.serve.engine.decode_groups``).
"""

from __future__ import annotations

import statistics
import time
from dataclasses import asdict

import torch

from lab.serve.engine import shape_of
from lab.serve.scheduler import Request, Sequence, Work


def _sync(device) -> None:
    raise NotImplementedError


def _seq(length: int, first_block: int, block_size: int, vocab: int, gen) -> Sequence:
    raise NotImplementedError


def works_for(case: dict, block_size: int, vocab: int, gen) -> tuple[list[Work], int]:
    """The step of one case, and how many blocks its sequences use."""
    raise NotImplementedError


def step_grid(paged, cases: list[dict], repeats: int = 5, warmup: int = 2) -> list[dict]:
    """Median seconds of a step for every case that fits into the pool."""
    raise NotImplementedError


def default_cases(tiny: bool = False) -> list[dict]:
    """Decodes at every batch and three contexts, prefills at every length with and without a
    cached prefix, and mixed steps (one prefill among decodes)."""
    raise NotImplementedError
