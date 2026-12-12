"""The router: a calibrated decision model that says, before any work, whether the lab's own model
will get a ticket right, so that the ticket goes to the own model or to the frontier API.

A router is a probability, not a classifier. The customer's decision is a threshold on it: send
a ticket to the own model when the predicted success is high enough that the expected cost of an
error is lower than the price of the API call. That only works if the probability means what it
says, so the router is trained with a proper scoring rule (log loss: the expected loss is lowest
only when the reported probability is the true one) and measured by its calibration error.

Three routers, all one forward pass over the card and no generated token:

* ``self_confidence``: the policy's own probability of its greedy action;
* ``DecisionModel``: chapter 09's base model with a scalar head on the last token, trained with
  log loss on cards labeled by the verifier (the action of the policy, right or wrong);
* ``FeatureRouter``: logistic regression on the facts a dispatcher could read off the card
  (kind of request, plan, history), the baseline without language.
"""

from __future__ import annotations

import copy
import math
import random
import re
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lab.model.gpt import GPT
from lab.posttrain import cards as C
from lab.posttrain import policy as P
from lab.posttrain import train as T

# --- labels ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Labeled:
    card: C.Card
    action: str
    right: bool
    confidence: float  # the policy's probability of its own greedy action


@torch.no_grad()
def label(policy: GPT, cards) -> list[Labeled]:
    """The policy's greedy action on every card, whether the verifier accepts it, and the
    policy's probability of that action."""
    actions = T.evaluate(policy, cards)
    out = []
    for chunk in T.chunks(list(zip(cards, actions, strict=True)), 200):
        pr, co = zip(*(T.encode(c, a) for c, a in chunk))
        lp = P.sequence_logprobs(policy, P.batch(pr, co))
        for (c, a), x in zip(chunk, lp.tolist(), strict=True):
            out.append(Labeled(c, a, C.verify(c, a), math.exp(x)))
    return out


# --- calibration -------------------------------------------------------------------------------


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width bins: the mean gap between predicted and
    observed success, weighted by the share of cards in each bin."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def ece_interval(p, y, bins: int = 10, draws: int = 1000, seed: int = 0):
    """ECE with a 95 percent bootstrap interval over cards. Binned ECE is biased upward (noise in
    a bin's observed share always adds to the gap), and resampling adds the bias a second time,
    so the interval is the basic bootstrap: reflected around the estimate, cut at zero."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(draws):
        i = rng.integers(0, len(p), len(p))
        vals.append(ece(p[i], y[i], bins))
    e = ece(p, y, bins)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return e, max(0.0, 2 * e - float(hi)), 2 * e - float(lo)


def reliability(p, y, bins: int = 10) -> list[tuple[float, float, int]]:
    """(mean predicted, observed share, n) per non-empty bin: the reliability diagram."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [
        (float(p[idx == b].mean()), float(y[idx == b].mean()), int((idx == b).sum()))
        for b in range(bins)
        if (idx == b).any()
    ]


def log_loss(p, y, eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def brier(p, y) -> float:
    return float(((np.asarray(p, float) - np.asarray(y, float)) ** 2).mean())


def fit_temperature(conf: np.ndarray, y: np.ndarray) -> float:
    """Temperature scaling of a probability: p' = sigmoid(logit(p) / t), t by log loss."""
    z = np.log(np.clip(conf, 1e-6, 1 - 1e-6) / np.clip(1 - conf, 1e-6, 1))
    best, best_t = math.inf, 1.0
    for t in np.exp(np.linspace(-2, 3, 200)):
        loss = log_loss(1 / (1 + np.exp(-z / t)), y)
        if loss < best:
            best, best_t = loss, float(t)
    return best_t


def scaled(conf: np.ndarray, t: float) -> np.ndarray:
    z = np.log(np.clip(conf, 1e-6, 1 - 1e-6) / np.clip(1 - conf, 1e-6, 1))
    return 1 / (1 + np.exp(-z / t))


# --- the decision model ------------------------------------------------------------------------


class DecisionModel(nn.Module):
    """A language model that reads the card once and returns one number: the log-odds that the
    policy gets the ticket right. The unembedding is replaced by a scalar head on the last token."""

    def __init__(self, body: GPT):
        super().__init__()
        self.body = body
        self.head = nn.Linear(body.cfg.d_model, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        h = {}

        def grab(x):
            h["x"] = x

        hooks = {f"block{self.body.cfg.n_layers - 1}.resid_post": grab}
        self.body(ids, hooks=hooks)
        x = self.body.norm(h["x"])
        last = x[torch.arange(ids.shape[0]), lengths - 1]
        return self.head(last).squeeze(-1)


def _ids(cards) -> tuple[torch.Tensor, torch.Tensor]:
    rows = [T.encode(c)[0] for c in cards]
    lengths = torch.tensor([len(r) for r in rows])
    ids = torch.full((len(rows), int(lengths.max())), P.PAD, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
    return ids, lengths


def train_decision_model(
    data: list[Labeled], steps: int = 400, batch: int = 64, lr: float = 3e-4, seed: int = 0,
    init: str = T.BASE, log_fn=None,
) -> DecisionModel:  # fmt: skip
    """Log loss on (card, right) pairs: a proper scoring rule, so honest probabilities win."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = DecisionModel(T.load_model(init))
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    for step in range(1, steps + 1):
        part = [rng.choice(data) for _ in range(batch)]
        ids, lengths = _ids([d.card for d in part])
        y = torch.tensor([float(d.right) for d in part])
        loss = F.binary_cross_entropy_with_logits(model(ids, lengths), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log_fn and step % 50 == 0:
            log_fn(step, float(loss.detach()))
    model.eval()
    return model


@torch.no_grad()
def predict(model: DecisionModel, cards, chunk: int = 250) -> np.ndarray:
    out = []
    for i in range(0, len(cards), chunk):
        ids, lengths = _ids(cards[i : i + chunk])
        out.append(torch.sigmoid(model(ids, lengths)).numpy())
    return np.concatenate(out)


# --- the baseline without language -------------------------------------------------------------

FEATURES = ("rma", "visit", "escalation", "Basic", "Plus", "Premium", "history", "damage",
            "installed")  # fmt: skip


def features(card: C.Card) -> np.ndarray:
    t = card.text
    history = not t.rstrip(".").endswith("History: none")
    row = [card.kind == k for k in ("rma", "visit", "escalation")]
    row += [f"{p} plan" in t for p in ("Basic", "Plus", "Premium")]
    row += [history, "Damage reported " in t and "no." not in t, "Installed: yes" in t]
    nums = [int(x) for x in re.findall(r"\b\d+\b", t)][:4]
    return np.array(row + nums + [0] * (4 - len(nums)), dtype=float)


class FeatureRouter:
    """Logistic regression with an L2 penalty, fitted by Newton's method."""

    def __init__(self, l2: float = 1.0):
        self.l2 = l2

    def fit(self, cards, y) -> FeatureRouter:
        x = np.stack([features(c) for c in cards])
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        x = np.hstack([np.ones((len(x), 1)), (x - self.mu) / self.sd])
        y = np.asarray(y, float)
        w = np.zeros(x.shape[1])
        for _ in range(50):
            p = 1 / (1 + np.exp(-x @ w))
            g = x.T @ (p - y) + self.l2 * np.r_[0, w[1:]]
            h = (x * (p * (1 - p))[:, None]).T @ x + self.l2 * np.diag(
                np.r_[0, np.ones(len(w) - 1)]
            )
            w -= np.linalg.solve(h, g)
        self.w = w
        return self

    def predict(self, cards) -> np.ndarray:
        x = np.stack([features(c) for c in cards])
        x = np.hstack([np.ones((len(x), 1)), (x - self.mu) / self.sd])
        return 1 / (1 + np.exp(-x @ self.w))


# --- routing -----------------------------------------------------------------------------------


def route(p, own_right, api_right, threshold: float) -> tuple[float, float]:
    """Success rate and share sent to the API when tickets with ``p`` below ``threshold`` go to
    the API. ``own_right`` and ``api_right`` say whether each side gets each ticket right."""
    p = np.asarray(p)
    to_api = p < threshold
    right = np.where(to_api, api_right, own_right)
    return float(right.mean()), float(to_api.mean())


def clone(model: nn.Module) -> nn.Module:
    return copy.deepcopy(model)
