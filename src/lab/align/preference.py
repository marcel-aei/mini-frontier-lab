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
    gen = torch.Generator().manual_seed(seed)
    rng = random.Random(seed)
    model.eval()
    out = []
    for card in cards:
        ids = P.sample(model, [T.encode(card)[0]] * samples, T.stop_token(), generator=gen)
        acts = sorted({T.decode_action(x) for x in ids})
        rank = {a: RANK[C.outcome(card, a)] for a in acts}
        ordered = [(a, b) for a in acts for b in acts if rank[a] > rank[b]]
        if ordered:
            out.append((card, *rng.choice(ordered)))
            if n is not None and len(out) >= n:
                break
    return out


def kinds(pairs) -> dict[str, int]:
    """How often each outcome was preferred over which: what the pairs teach."""
    c = collections.Counter(f"{C.outcome(k, w)} > {C.outcome(k, r)}" for k, w, r in pairs)
    return dict(c.most_common())


@cache
def train_pairs(policy: str, n: int, samples: int = 8, seed: int = 0) -> tuple:
    """Pairs from a recorded policy's samples on fresh training cards (computed once per process:
    the reward model and every DPO variant of a policy learn from the same pairs)."""
    model = T.load_model(policy)
    return tuple(
        preference_pairs(model, C.stream(list(C.TRAIN_SEEDS), seed=seed), samples, seed, n)
    )


# --- the reward model (RLHF) -------------------------------------------------------------------


class RewardModel(torch.nn.Module):
    """Chapter 09's base model with a scalar head, read at the last token of card and action."""

    def __init__(self, body: GPT):
        super().__init__()
        self.body = body
        self.head = torch.nn.Linear(body.cfg.d_model, 1)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.zeros_(self.head.bias)

    def forward(self, items) -> torch.Tensor:
        rows = [sum(T.encode(c, a), []) for c, a in items]
        b = P.batch(rows, [[] for _ in rows])
        grabbed = {}
        hook = f"block{self.body.cfg.n_layers - 1}.resid_post"
        self.body(b.ids, hooks={hook: lambda x: grabbed.__setitem__("x", x)})
        x = self.body.norm(grabbed["x"])
        last = torch.tensor([len(r) - 1 for r in rows])
        return self.head(x[torch.arange(len(rows)), last]).squeeze(-1)


def bradley_terry_loss(r_w: torch.Tensor, r_l: torch.Tensor) -> torch.Tensor:
    """-log P(chosen beats rejected), P = sigmoid(r_chosen - r_rejected)."""
    return -F.logsigmoid(r_w - r_l).mean()


@torch.no_grad()
def prefers(rm: RewardModel, pairs, chunk: int = 256) -> list[bool]:
    """Per pair, whether the reward model scores the chosen action above the rejected one."""
    rm.eval()
    out = []
    for i in range(0, len(pairs), chunk):
        part = pairs[i : i + chunk]
        out += (rm([(c, w) for c, w, _ in part]) > rm([(c, r) for c, _, r in part])).tolist()
    return out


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
    torch.manual_seed(run.seed)
    rng = random.Random(run.seed)
    pairs = train_pairs(run.policy, run.pairs, run.samples, run.seed)
    test = preference_pairs(T.load_model(run.policy), T.eval_cards(), run.samples, run.seed + 1)
    rm = RewardModel(T.load_model(T.BASE))
    opt = torch.optim.AdamW(rm.parameters(), lr=run.lr, weight_decay=0.01)
    log, t0 = [], time.time()
    for step in range(1, run.steps + 1):
        rm.train()
        part = [rng.choice(pairs) for _ in range(run.batch)]
        loss = bradley_terry_loss(
            rm([(c, w) for c, w, _ in part]), rm([(c, r) for c, _, r in part])
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 100 == 0 or step == run.steps:
            row = {"step": step, "loss": round(float(loss.detach()), 5),
                   "seconds": round(time.time() - t0, 1)}  # fmt: skip
            log.append(row)
            log_fn(row)
    final = {
        "train_pairs": kinds(pairs),
        "test_pairs": [[c.prompt, w, r] for c, w, r in test],
        "test_right": prefers(rm, test),
        "seconds": round(time.time() - t0, 1),
    }
    return T.Record(run.name, {**asdict(run), "model": rm.body.cfg.to_dict()}, log, final)


# --- DPO ---------------------------------------------------------------------------------------


def dpo_loss(pol_w, pol_l, ref_w, ref_l, beta: float) -> torch.Tensor:
    """-log sigmoid(beta * margin), the margin being how much more the policy than the reference
    favors the chosen over the rejected action, in log-probability."""
    return -F.logsigmoid(beta * ((pol_w - ref_w) - (pol_l - ref_l))).mean()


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
    torch.manual_seed(run.seed)
    rng = random.Random(run.seed)
    model = T.load_model(run.init)
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    pairs = train_pairs(run.init, run.pairs, run.samples, run.seed)
    opt = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=0.0)
    log = [T._measure(model, ref, 0, {"loss": None})]
    t0 = time.time()
    for step in range(1, run.steps + 1):
        model.train()
        part = [rng.choice(pairs) for _ in range(run.batch)]
        bw = P.batch(*zip(*(T.encode(c, w) for c, w, _ in part)))
        bl = P.batch(*zip(*(T.encode(c, r) for c, _, r in part)))
        with torch.no_grad():
            ref_w, ref_l = P.sequence_logprobs(ref, bw), P.sequence_logprobs(ref, bl)
        pol_w = P.sequence_logprobs(model, bw)
        loss = dpo_loss(pol_w, P.sequence_logprobs(model, bl), ref_w, ref_l, run.beta)
        if run.nll:  # keep the chosen action likely: plain DPO may lower both sides of a pair
            loss = loss - run.nll * pol_w.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % run.eval_every == 0 or step == run.steps:
            model.eval()
            row = T._measure(model, ref, step, {"loss": round(float(loss.detach()), 5)})
            row["seconds"] = round(time.time() - t0, 1)
            log.append(row)
            log_fn(row)
    model.eval()
    final = {"actions": T.evaluate(model), "pairs": kinds(pairs),
             "seconds": round(time.time() - t0, 1)}  # fmt: skip
    return T.Record(run.name, {**asdict(run), "model": model.cfg.to_dict()}, log, final)


def load(name: str) -> T.Record:
    return T.load(name, RUNS_DIR)
