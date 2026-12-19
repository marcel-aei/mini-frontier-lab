"""A sparse autoencoder on the residual stream of chapter 10's card model.

The residual stream of a model is a vector per token; its coordinates mean nothing on their
own, because the model stores more features than it has dimensions, each as a direction, and
most of them are off for any given token (superposition). A sparse autoencoder looks for those
directions: it maps an activation ``x`` to many more latents than dimensions, keeps only the
``k`` largest (TopK, Gao et al.), and reconstructs ``x`` as a sum of decoder directions. A
latent that fires on one kind of input, and whose direction changes the model's output when
it is removed, is a candidate feature.

Reconstruction is measured by the fraction of variance unexplained (FVU) and, more strictly,
by the loss of the model when its activation is replaced by the reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lab.model.gpt import GPT
from lab.posttrain import cards as C
from lab.posttrain import train as T

HOOK = "block2.resid_post"  # between the third and the last block
MODEL = "grpo"  # chapter 10's card model after GRPO
GPT_WIDTH = 128  # its residual stream


class TopKSAE(nn.Module):
    def __init__(self, d: int, latents: int, k: int):
        raise NotImplementedError

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def normalize(self) -> None:
        raise NotImplementedError


@torch.no_grad()
def activations(model: GPT, cards, hook: str = HOOK, last_only: bool = False) -> torch.Tensor:
    """The residual stream at ``hook`` on every token of every card's prompt (or only at the
    last token, where the model decides), stacked."""
    raise NotImplementedError


@dataclass
class SAERun:
    latents: int = 1024
    k: int = 16
    steps: int = 3000
    batch: int = 1024
    lr: float = 1e-3
    seed: int = 0


def train_sae(acts: torch.Tensor, run: SAERun, log_fn=None) -> TopKSAE:
    raise NotImplementedError


@torch.no_grad()
def fvu(sae: TopKSAE, acts: torch.Tensor) -> float:
    """Fraction of variance unexplained by the reconstruction."""
    raise NotImplementedError


@torch.no_grad()
def spliced_accuracy(model: GPT, sae: TopKSAE, cards, hook: str = HOOK) -> float:
    """Success on ``cards`` when the activation at ``hook`` is replaced by its reconstruction."""

    raise NotImplementedError


def _greedy(model: GPT, prompts, hooks, max_new: int = 12) -> list[list[int]]:
    """Greedy decoding with hooks, recomputing the whole sequence at every step."""
    raise NotImplementedError


def top_cards(z: torch.Tensor, cards, latent: int, n: int = 5) -> list[tuple[float, C.Card]]:
    """The cards on which a latent fires most strongly at the decision token."""
    raise NotImplementedError


@torch.no_grad()
def actions_with(model: GPT, cards, hooks: dict | None = None) -> list[str]:
    """Greedy actions on ``cards`` with the given hooks."""
    raise NotImplementedError


def without_latent(sae: TopKSAE, latent: int):
    """A hook that removes one latent's contribution from the activation (the rest stays as it
    was, reconstruction error included): the intervention that tests whether it matters."""

    raise NotImplementedError


def with_latent(sae: TopKSAE, latent: int, value: float):
    """A hook that sets one latent to ``value`` at every token (the rest stays as it was): the
    intervention that tests whether the latent can steer the model."""

    raise NotImplementedError


def load() -> tuple[T.Record, TopKSAE]:
    """The recorded run and its autoencoder."""
    raise NotImplementedError


def selective(z: torch.Tensor, cases: list[str]) -> dict[str, tuple[int, float]]:
    """For every case of ticket, the latent whose firing rate inside the case most exceeds its
    rate outside: (latent, difference). The case is the generator's label, used here only to
    pick which latents to look at, on training cards."""
    raise NotImplementedError


@torch.no_grad()
def measure(model: GPT, sae: TopKSAE, train: list, min_diff: float = 0.5) -> dict:
    """On the test cards: the reconstruction's FVU, the actions with the activation replaced by
    its reconstruction, and for every case with a selective latent (chosen on ``train``), the
    actions with that latent removed."""
    raise NotImplementedError


def record(
    run: SAERun | None = None, train_cards: int = 4000, log_fn=print
) -> tuple[T.Record, TopKSAE]:
    """Train the SAE on activations of training cards, then ``measure`` on the test cards."""
    raise NotImplementedError
