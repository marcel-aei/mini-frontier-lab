"""Preferences instead of a verdict: a reward model and DPO on the cards, on the CPU.

Chapter 05's verifier says right or wrong. The customer's spec says more: a wrong write (an RMA
or a visit that costs money, an escalation that costs trust) is worse than no write, because a
missed ticket comes back to a person and a wrong write has already happened. Between two
failures the verifier is silent; a preference is not. ``RANK`` is that spec as an order.

* ``preference_pairs``: a policy samples several actions per training card; one pair the spec
  orders, drawn at random among all such pairs, if the actions differ in rank.
* ``RewardModel`` with ``bradley_terry_loss``: the RLHF route. A scalar head on chapter 09's
  base model learns P(chosen beats rejected) = sigmoid(r_chosen - r_rejected) from the pairs.
* ``dpo``: the direct route (Rafailov et al. 2023). The policy's own log-ratio to a frozen
  reference is the implicit reward, so the same pairs train the policy without a reward model
  and without sampling during training. The loss only asks that the chosen action gain on the
  rejected one; both can lose probability, and the mass goes somewhere else. ``nll`` adds the
  chosen action's likelihood to the loss (RPO, Pang et al. 2024) against that.

The pairs come from training customers only; the reward model's accuracy is measured on pairs
built on the test cards, the policy on the test cards as in chapter 10.
"""

from __future__ import annotations

import collections
import copy
import random
import time
from dataclasses import asdict, dataclass
from functools import cache

import torch
import torch.nn.functional as F

from lab.model.gpt import GPT
from lab.posttrain import cards as C
from lab.posttrain import policy as P
from lab.posttrain import train as T

RUNS_DIR = T.ROOT / "data" / "fixtures" / "11"
RANK = {"right": 2, "missed": 1, "wrong write": 0, "invalid": 0}  # the customer's spec


@torch.no_grad()
def preference_pairs(model: GPT, cards, samples: int = 8, seed: int = 0, n: int | None = None):
    """(card, chosen, rejected): of ``samples`` sampled actions on a card, one pair the spec
    orders, drawn from all such pairs, so that the middle of the order (a missed ticket over a
    wrong write) is taught too and not only the top against the bottom. Cards whose samples all
    rank the same give no pair; stops after ``n`` pairs."""
    raise NotImplementedError


def kinds(pairs) -> dict[str, int]:
    """How often each outcome was preferred over which: what the pairs teach."""
    raise NotImplementedError


@cache
def train_pairs(policy: str, n: int, samples: int = 8, seed: int = 0) -> tuple:
    """Pairs from a recorded policy's samples on fresh training cards (computed once per process:
    the reward model and every DPO variant of a policy learn from the same pairs)."""
    raise NotImplementedError


# --- the reward model (RLHF) -------------------------------------------------------------------


class RewardModel(torch.nn.Module):
    """Chapter 09's base model with a scalar head, read at the last token of card and action."""

    def __init__(self, body: GPT):
        raise NotImplementedError

    def forward(self, items) -> torch.Tensor:
        raise NotImplementedError


def bradley_terry_loss(r_w: torch.Tensor, r_l: torch.Tensor) -> torch.Tensor:
    """-log P(chosen beats rejected), P = sigmoid(r_chosen - r_rejected)."""
    raise NotImplementedError


@torch.no_grad()
def prefers(rm: RewardModel, pairs, chunk: int = 256) -> list[bool]:
    """Per pair, whether the reward model scores the chosen action above the rejected one."""
    raise NotImplementedError


@dataclass(frozen=True)
class RMRun:
    name: str
    policy: str  # whose samples form the pairs
    pairs: int = 4000
    samples: int = 8
    steps: int = 400
    batch: int = 64
    lr: float = 3e-4
    seed: int = 0


def reward_model(run: RMRun, log_fn=print) -> T.Record:
    raise NotImplementedError


# --- DPO ---------------------------------------------------------------------------------------


def dpo_loss(pol_w, pol_l, ref_w, ref_l, beta: float) -> torch.Tensor:
    """-log sigmoid(beta * margin), the margin being how much more the policy than the reference
    favors the chosen over the rejected action, in log-probability."""
    raise NotImplementedError


@dataclass(frozen=True)
class DPORun:
    name: str
    init: str
    pairs: int = 4000
    samples: int = 8
    beta: float = 0.1
    steps: int = 300
    batch: int = 32
    lr: float = 2e-5
    nll: float = 0.0  # weight of the chosen action's negative log-likelihood (RPO), 0 for plain DPO
    eval_every: int = 50
    seed: int = 0


def dpo(run: DPORun, log_fn=print) -> T.Record:
    raise NotImplementedError


def load(name: str) -> T.Record:
    raise NotImplementedError
