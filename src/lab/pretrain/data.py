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
    return Path(os.environ.get("LAB_CACHE_DIR") or Path.home() / ".cache" / "mini-frontier-lab")


def tokens_path() -> Path:
    return cache_dir() / "09" / "fineweb-edu-4096.npz"


def has_shard() -> bool:
    return tokens_path().exists()


@cache
def shard_tokens() -> tuple[np.ndarray, np.ndarray]:
    """The training and validation tokens of the shard (lab tokenizer, 4,096 tokens)."""
    path = tokens_path()
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing: run `uv run --with pyarrow python scripts/sample_chapter09.py`"
        )
    with np.load(path) as f:
        return f["train"], f["val"]


def head_tokens() -> np.ndarray:
    return np.load(RUNS_DIR / "train-head.npy")


def val_head_tokens() -> np.ndarray:
    """The first validation tokens of the shard: documents no run trained on."""
    return np.load(RUNS_DIR / "val-head.npy")


@cache
def domain_tokens(small: bool = False) -> np.ndarray:
    seeds = range(1, 3) if small else DOMAIN_SEEDS
    text = "\n\n".join(domain_pipeline(seeds).texts)
    return np.array(lab_tokenizer().encode(text), dtype=np.uint16)


@cache
def customer_tokens() -> np.ndarray:
    return np.array(lab_tokenizer().encode("\n\n".join(customer_texts())), dtype=np.uint16)


@cache
def token_bytes() -> torch.Tensor:
    return torch.tensor([len(b) for b in lab_tokenizer().vocab])


class Stream:
    """Rows of ``seq + 1`` tokens read in order; wraps around at the end (and counts it)."""

    def __init__(self, tokens: np.ndarray):
        self.tokens = torch.from_numpy(tokens.astype(np.int64))
        self.pos = 0
        self.epochs = 0

    def rows(self, n: int, seq: int) -> torch.Tensor:
        out = []
        for _ in range(n):
            if self.pos + seq + 1 > len(self.tokens):
                self.pos, self.epochs = 0, self.epochs + 1
            out.append(self.tokens[self.pos : self.pos + seq + 1])
            self.pos += seq + 1
        return torch.stack(out)


@dataclass
class Data:
    web: Stream
    domain: Stream
    val: torch.Tensor
    customer: torch.Tensor
    domain_share: float = DOMAIN_SHARE

    def batch(self, n: int, seq: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        """``n`` rows, each from the domain text with probability ``domain_share``."""
        n_domain = int((torch.rand(n, generator=gen) < self.domain_share).sum())
        parts = [self.web.rows(n - n_domain, seq)]
        if n_domain:
            parts.append(self.domain.rows(n_domain, seq))
        rows = torch.cat(parts)
        return rows[:, :-1], rows[:, 1:]


def load_data(size: str = "full", domain_share: float = DOMAIN_SHARE) -> Data:
    """The shard for ``full`` and ``small``; the stored head of the stream for ``tiny``."""
    if size == "tiny":
        head = head_tokens()
        train, val = head[: HEAD_TOKENS - 32_768], head[HEAD_TOKENS - 32_768 :]
        domain = domain_tokens(small=True)
    else:
        train, val = shard_tokens()
        domain = domain_tokens()
    return Data(
        Stream(train),
        Stream(domain),
        torch.from_numpy(val.astype(np.int64)),
        torch.from_numpy(customer_tokens().astype(np.int64)),
        domain_share,
    )


def replay_data() -> Data:
    """The data of a full run's first steps without the shard: the stored head of the stream
    and the full domain text. Validation reads the head too, so only the training losses of
    the first steps are comparable with a recorded log."""
    head = head_tokens()
    return Data(
        Stream(head),
        Stream(domain_tokens()),
        torch.from_numpy(head[-32_768:].astype(np.int64)),
        torch.from_numpy(customer_tokens().astype(np.int64)),
    )
