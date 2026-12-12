"""Training loops for the two models of chapter 07, and the recorded runs they produced.

A recorded run is the analogue of a cassette: the final weights in ``data/fixtures/07/*.npz``
and the training log in ``*.json``, written once with ``LAB_SIZE=full`` by
``scripts/train_chapter07.py``. Lessons, tests and the checkpoint read them instead of training
for about an hour per run; ``tests/test_model.py`` checks that the code still reproduces the first steps of
each log.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lab.core.config import FIXTURES_DIR
from lab.model.data import Corpus, tiles, windows
from lab.model.gpt import GPT, GPTConfig

RUNS_DIR = FIXTURES_DIR / "07"


@dataclass(frozen=True)
class LMRun:
    """A language model on the documents: byte-level, trained with AdamW and a cosine schedule."""

    model: GPTConfig
    train_seeds: int = 40
    steps: int = 3000
    batch: int = 32
    seq: int = 256
    lr: float = 3e-3
    warmup: int = 100
    weight_decay: float = 0.1
    eval_every: int = 100
    eval_tiles: int = 64
    seed: int = 0


DOCS_MODEL = GPTConfig(vocab=256, d_model=128, n_layers=4, n_heads=4, max_seq=256)

LM_RUNS = {
    "full": LMRun(DOCS_MODEL),
    "small": LMRun(DOCS_MODEL, steps=600, train_seeds=10),
    "tiny": LMRun(
        GPTConfig(vocab=256, d_model=32, n_layers=1, n_heads=2, max_seq=64),
        train_seeds=2,
        steps=30,
        batch=8,
        seq=64,
        eval_every=10,
        eval_tiles=8,
    ),
}


def lr_at(step: int, steps: int, lr: float, warmup: int) -> float:
    """Linear warmup, then cosine decay to a tenth of the peak."""
    raise NotImplementedError


@torch.no_grad()
def held_out_loss(model: GPT, data: torch.Tensor, seq: int, limit: int) -> float:
    """Mean cross-entropy in nats per byte over non-overlapping windows."""
    raise NotImplementedError


def train_lm(
    run: LMRun, corpus: Corpus | None = None, steps: int | None = None
) -> tuple[GPT, list[dict]]:
    """Train from a fixed seed and return the model and its log. ``steps`` stops early, with
    the schedule of the full run (for the replay test)."""
    raise NotImplementedError


# --- recorded runs --------------------------------------------------------------------------


@dataclass
class Recorded:
    """A recorded run: the config it was trained with, its log, and its final weights."""

    name: str
    config: dict
    log: list[dict]
    meta: dict = field(default_factory=dict)

    def weights(self) -> dict[str, torch.Tensor]:
        raise NotImplementedError


def save_run(name: str, model: GPT | None, config: dict, log: list[dict], meta: dict) -> Path:
    """Write the log and, if given, the weights of a run to ``data/fixtures/07``."""
    raise NotImplementedError


def load_run(name: str) -> Recorded:
    raise NotImplementedError


def lm_config(run: LMRun) -> dict:
    raise NotImplementedError


def load_lm(name: str = "docs-gpt") -> tuple[GPT, Recorded]:
    """The recorded model of the customer's documents, ready for generation."""
    raise NotImplementedError
