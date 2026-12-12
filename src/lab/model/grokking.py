"""Grokking: a one-layer transformer on modular addition, first memorizing, then generalizing.

The setup follows Nanda et al. (2023): p = 113, 30 percent of all pairs for training, full-batch
AdamW with weight decay 1, one layer, four heads, a ReLU MLP, learned positions, no norm. The
model first fits the training pairs and stays at chance on the rest; thousands of steps later,
with the training loss already near zero, the test accuracy jumps. Weight decay drives it: it
prefers the small, general solution over the large memorized one.

Besides the losses, the log records how the embedding's norm spreads over Fourier frequencies,
which shows the general circuit forming long before the test accuracy moves.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F

from lab.model.data import ModularAddition
from lab.model.gpt import GPT, GPTConfig
from lab.model.interp import fourier_basis, frequency_norms


@dataclass(frozen=True)
class GrokRun:
    task: ModularAddition
    d_model: int = 128
    n_heads: int = 4
    d_ff: int = 512
    steps: int = 25_000
    lr: float = 1e-3
    weight_decay: float = 1.0
    log_every: int = 100
    seed: int = 0
    init: str = "scaled"  # the initialization of the reference implementation of Nanda et al.
    bias: bool = True
    loss_dtype: str = "float64"

    def config(self) -> GPTConfig:
        raise NotImplementedError

    def to_dict(self) -> dict:
        raise NotImplementedError


GROK_RUNS = {
    "full": GrokRun(ModularAddition()),
    "small": GrokRun(ModularAddition(p=59, train_frac=0.5), steps=6000),
    "tiny": GrokRun(
        ModularAddition(p=23, train_frac=0.5), d_model=32, d_ff=128, steps=300, log_every=50
    ),
}


def last_logits(model: GPT, x: torch.Tensor, hooks=None) -> torch.Tensor:
    """Logits at the position of ``=``, over the p answers (the ``=`` token itself excluded)."""
    raise NotImplementedError


def evaluate(model: GPT, task: ModularAddition) -> dict:
    """Loss and accuracy on the training and the test pairs."""
    raise NotImplementedError


def train_grok(run: GrokRun, steps: int | None = None, report=None) -> tuple[GPT, list[dict]]:
    """Full-batch training from a fixed seed; returns the model and its log. The loss is
    computed in float64, as the comment in the reference's loss function asks for (its code
    casts to float32): in float32 the log-probability of a confidently memorized pair can only
    take multiples of about 1e-7, which gives loss spikes and poor gradients. ``report`` is called with every log row."""
    raise NotImplementedError


def grok_step(log: list[dict], threshold: float = 0.99, key: str = "test_acc") -> int | None:
    """The first logged step at which ``key`` reaches ``threshold``."""
    raise NotImplementedError
