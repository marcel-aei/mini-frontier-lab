"""The training data of chapter 09: FineWeb-Edu as delivered, plus a small share of domain text.

Chapter 08 decided the mixture: FineWeb-Edu, filtered and deduplicated by its authors, and the
customer's domain text after the lab's pipeline (deduplicated, redacted, checked against the
course's tests) at a share of 5 percent. The web text is one shard of the shuffled FineWeb-Edu
that nanochat trains on (``karpathy/fineweb-edu-100b-shuffle``, ODC-By), drawn at a fixed
revision and checked by its SHA-256 (``scripts/sample_chapter09.py``). Its last 2,000 documents
are the validation set; the rest is read in order, never twice in the runs of this chapter.

The shard is 95 MB and not part of the repository. The runs are recorded
(``data/fixtures/09``); tests and the tiny configuration read the first tokens of the stream,
which are stored (``train-head.npy``), so that every run can be replayed from its first step.

Batches are read in order, as nanochat's loader reads them: row after row of ``seq + 1``
tokens. Which rows of a batch come from the domain text is drawn with the run's seed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch

from lab.core.config import FIXTURES_DIR
from lab.data.mix import lab_tokenizer
from lab.data.pipeline import domain_pipeline
from lab.data.web import customer_texts

RUNS_DIR = FIXTURES_DIR / "09"
REPO = "karpathy/fineweb-edu-100b-shuffle"
REVISION = "4c8f30d6756da75362432a4d5569e1b229263b71"
SHARD = "shard_00000.parquet"
SHA256 = "6a3450ea745ee6b6830c09819c0f2c72682eba443022de595bcb50ceb3092c22"
VAL_DOCS = 2_000
HEAD_TOKENS = 1 << 19  # stored: enough for every replay test and the tiny configuration
VAL_HEAD_TOKENS = 1 << 16  # stored: held-out filler for the recall test without the shard
DOMAIN_SHARE = 0.05  # chapter 08's decision
DOMAIN_SEEDS = range(1, 41)


def cache_dir() -> Path:
    raise NotImplementedError


def tokens_path() -> Path:
    raise NotImplementedError


def has_shard() -> bool:
    raise NotImplementedError


@cache
def shard_tokens() -> tuple[np.ndarray, np.ndarray]:
    """The training and validation tokens of the shard (lab tokenizer, 4,096 tokens)."""
    raise NotImplementedError


def head_tokens() -> np.ndarray:
    raise NotImplementedError


def val_head_tokens() -> np.ndarray:
    """The first validation tokens of the shard: documents no run trained on."""
    raise NotImplementedError


@cache
def domain_tokens(small: bool = False) -> np.ndarray:
    raise NotImplementedError


@cache
def customer_tokens() -> np.ndarray:
    raise NotImplementedError


@cache
def token_bytes() -> torch.Tensor:
    raise NotImplementedError


class Stream:
    """Rows of ``seq + 1`` tokens read in order; wraps around at the end (and counts it)."""

    def __init__(self, tokens: np.ndarray):
        raise NotImplementedError

    def rows(self, n: int, seq: int) -> torch.Tensor:
        raise NotImplementedError


@dataclass
class Data:
    web: Stream
    domain: Stream
    val: torch.Tensor
    customer: torch.Tensor
    domain_share: float = DOMAIN_SHARE

    def batch(self, n: int, seq: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """``n`` rows, each from the domain text with probability ``domain_share``."""
        raise NotImplementedError


def load_data(size: str = "full", domain_share: float = DOMAIN_SHARE) -> Data:
    """The shard for ``full`` and ``small``; the stored head of the stream for ``tiny``."""
    raise NotImplementedError


def replay_data() -> Data:
    """The data of a full run's first steps without the shard: the stored head of the stream
    and the full domain text. Validation reads the head too, so only the training losses of
    the first steps are comparable with a recorded log."""
    raise NotImplementedError
