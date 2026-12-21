"""Reading the modular-addition model: Fourier basis, key frequencies, probes, activation patching.

The trained model computes ``(a + b) mod p`` with rotations: it embeds each number as cosines
and sines of a few frequencies, combines them in the MLP into ``cos(w (a + b))`` and
``sin(w (a + b))``, and reads the answer off with the unembedding (Nanda et al., 2023). Each
function here gives one kind of evidence for that claim: what the weights look like (Fourier
norms), what the activations encode (probes), and what the output depends on (patching).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lab.model.data import ModularAddition
from lab.model.gpt import GPT


def fourier_basis(p: int) -> torch.Tensor:
    """Orthonormal rows: the constant, then cos and sin of frequency k for k = 1 .. p // 2."""
    raise NotImplementedError


def freq_of(row: int) -> int:
    """The frequency of a row of ``fourier_basis``: 0 for the constant, k for cos and sin."""
    raise NotImplementedError


def frequency_norms(w: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Norm of a ``(p, d)`` embedding in each frequency, cos and sin together: shape p // 2 + 1."""
    raise NotImplementedError


def key_frequencies(model: GPT, share: float = 0.9) -> list[int]:
    """The fewest frequencies that hold ``share`` of the embedding's squared norm (constant
    left out), largest first."""
    raise NotImplementedError


def capture(model: GPT, x: torch.Tensor, names: list[str]) -> dict[str, torch.Tensor]:
    """Activations at the given hook points (``lab.model.gpt``) for a batch."""
    raise NotImplementedError


# --- probes ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Probe:
    """A linear probe: how much of a target the activations at one point encode."""

    point: str
    target: str
    r2_train: float
    r2_test: float


def fit_probe(acts: torch.Tensor, target: torch.Tensor, train: torch.Tensor, test: torch.Tensor):
    """Least squares from activations (with a bias) to a target; R^2 on the train and test pairs."""
    raise NotImplementedError


def probe_targets(task: ModularAddition, k: int) -> dict[str, torch.Tensor]:
    """cos and sin of frequency k for a, for b, and for their sum."""
    raise NotImplementedError


def probes(model: GPT, task: ModularAddition, k: int) -> list[Probe]:
    """Probe the residual stream at ``=`` before the MLP and after it, and the embedding of a,
    for cos and sin of frequency k of a, b and a + b."""
    raise NotImplementedError


# --- activation patching --------------------------------------------------------------------


def corrupted_pairs(task: ModularAddition, n: int, seed: int = 0, operand: int = 1):
    """``n`` test pairs (a, b) and corrupted twins with a different answer: (a, b') for
    ``operand`` 1, (a', b) for 0."""
    raise NotImplementedError


def logit_diff(model: GPT, x: torch.Tensor, right, wrong, hooks=None) -> torch.Tensor:
    """Logit of the right answer minus logit of the corrupted answer at ``=``, per pair."""
    raise NotImplementedError


def patch_hook(clean: torch.Tensor, position: int | None = None, mask=None):
    """A hook that writes the clean activation into the corrupted run, at one position or all,
    and with ``mask`` only on some units of the last axis."""

    raise NotImplementedError


@dataclass(frozen=True)
class Patch:
    component: str
    restored: float  # share of the clean logit difference that patching restores
    low: float = 0.0  # 95 percent interval from resampling the pairs
    high: float = 0.0


def neuron_frequencies(model: GPT, task: ModularAddition, share: float = 0.85) -> torch.Tensor:
    """For every MLP neuron at ``=``: the frequency that explains at least ``share`` of the
    variance of its activation over all pairs, or 0 if none does."""
    raise NotImplementedError


def patching(
    model: GPT, task: ModularAddition, n: int = 512, seed: int = 0, operand: int = 1
) -> list[Patch]:
    """Patch each component from clean runs into corrupted ones and measure the restored share
    of the logit difference: 1 means the component carries everything that changed, 0 nothing.
    ``operand`` says which number the corrupted runs change: 1 for b, 0 for a."""
    raise NotImplementedError


def _sum_directions(task: ModularAddition, keys: list[int]) -> torch.Tensor:
    """Orthonormal directions over all pairs, one row each: cos and sin of w(a + b) for every
    key frequency, as in the reference implementation of Nanda et al."""
    raise NotImplementedError


def _pair_logits(model: GPT, task: ModularAddition) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError


def restricted_loss(model: GPT, task: ModularAddition, keys: list[int]) -> float:
    """Loss on all pairs when the logits keep only their components along cos and sin of
    w(a + b) for the key frequencies, plus the average logit of each answer over all pairs
    (the bias correction of the reference): the restricted loss of Nanda et al."""
    raise NotImplementedError


def excluded_loss(
    model: GPT, task: ModularAddition, keys: list[int], split: str = "train"
) -> float:
    """Loss on the training (or test) pairs when exactly those components are removed from the
    logits: the excluded loss of Nanda et al. If the training pairs were memorized, a lookup
    table would survive this; an algorithm built on the key frequencies does not."""
    raise NotImplementedError
