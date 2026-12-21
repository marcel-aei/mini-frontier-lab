"""The pretraining loop of chapter 09: one function for the CPU runs of the lessons and the GPU runs.

A ``Run`` is the complete description of a training run: the model, the optimizer, the
schedule, the batch, the data mixture and the seed. ``pretrain`` trains it and writes a log
with the training loss, the learning rate, and at every evaluation the loss on held-out
FineWeb-Edu and on the customer's documents in bits per byte, the share of tokens the busiest
expert received, and the lowest attention entropy (lesson 09.3's sign of instability).

A ``Guard`` watches the run: it stops on a loss that is not finite or has grown far above the
best so far, and at a wall-clock limit. On the GPU the same guard ends a run before the budget
is gone; the machine itself has a deadline on top (``lab.core.compute``).

Recorded runs are stored like chapter 08's: the log and the config in
``data/fixtures/09/<name>.json``, weights for some in ``<name>.npz``.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn.functional as F

from lab.model.gpt import GPT, GPTConfig
from lab.model.moe import balance, imbalance
from lab.pretrain.data import RUNS_DIR, Data, token_bytes
from lab.pretrain.muon import make_optimizer
from lab.pretrain.schedule import factor


@dataclass(frozen=True)
class Run:
    model: GPTConfig
    steps: int
    batch: int = 16
    seq: int = 256
    optimizer: str = "muon"  # "muon" or "adamw"
    lr: float = 0.02  # Muon's for the block matrices, or AdamW's for everything
    adam_lr: float = 3e-3  # embedding, unembedding and norms when the optimizer is Muon
    weight_decay: float = 0.0
    schedule: str = "wsd"  # "wsd", "cosine" or "constant"
    warmup: int = 50
    decay: float = 0.2  # WSD: the decayed fraction of the steps
    domain_share: float = 0.05
    balance_rate: float = 1e-3  # mixture of experts: bias step per update, 0 = no balancing
    clip: float = 1.0
    eval_every: int = 100
    eval_rows: int = 64
    seed: int = 0

    @property
    def tokens(self) -> int:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: dict) -> Run:
        raise NotImplementedError


@dataclass
class Guard:
    """Stop a run that diverged or ran out of time. ``spike``: stop when the training loss,
    averaged over ``window`` steps, exceeds the best average by this many nats."""

    max_seconds: float | None = None
    spike: float = 2.0
    window: int = 20


def _loss(model: GPT, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError


@torch.no_grad()
def window_bits(
    model: GPT, data: torch.Tensor, seq: int, rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Summed loss in bits and target bytes of each of the first ``rows`` windows of ``data``."""
    raise NotImplementedError


def bpb(model: GPT, data: torch.Tensor, seq: int, rows: int) -> float:
    raise NotImplementedError


@torch.no_grad()
def attention_entropy(model: GPT, x: torch.Tensor) -> float:
    """The lowest mean entropy of any head's attention, in nats: near zero, a head puts all its
    weight on one key, which is how attention logits that grow without bound show up."""
    raise NotImplementedError


def pretrain(
    run: Run,
    data: Data,
    steps: int | None = None,
    guard: Guard | None = None,
    device: str = "cpu",
    report=None,
    snapshots: tuple[int, ...] = (),
    resume: dict | None = None,
    init: dict[str, torch.Tensor] | None = None,
    wrap=None,
) -> tuple[GPT, list[dict], dict]:
    """Train ``run`` and return the model, its log, and a summary. ``steps`` stops early with
    the schedule of the full run (for the replay tests). ``snapshots``: steps after which the
    weights, the optimizer state and the position in the data are kept in the summary;
    ``resume`` continues from one of them under this run's schedule (the WSD branches of
    lesson 09.4). ``init``: weights to start from (mid-training, lesson 09.11). ``wrap``: a
    function that changes the model in place before the optimizer sees it (fp8 layers, 12.9)."""
    raise NotImplementedError


@torch.no_grad()
def final_eval(model: GPT, data: Data, run: Run, rows: int = 256) -> dict:
    """The numbers every recorded run keeps: validation and customer loss, the customer's
    facts separately (chapter 08's digit loss), and per-window bits for paired comparisons."""
    raise NotImplementedError


# --- recorded runs ---------------------------------------------------------------------------


@dataclass
class Record:
    name: str
    config: dict
    log: list[dict]
    final: dict
    meta: dict = field(default_factory=dict)

    @property
    def run(self) -> Run:
        raise NotImplementedError

    def model(self) -> GPT:
        raise NotImplementedError

    def evals(self, key: str) -> tuple[list[int], list[float]]:
        raise NotImplementedError


def save(record: Record, model: GPT | None = None) -> None:
    raise NotImplementedError


def load(name: str) -> Record:
    raise NotImplementedError


def exists(name: str) -> bool:
    raise NotImplementedError
