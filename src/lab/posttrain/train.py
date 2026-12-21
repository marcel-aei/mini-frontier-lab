"""Supervised fine-tuning and GRPO on the cards, on the CPU: the recorded runs of chapter 10.

Both trainers start from a model of chapter 09 (``base-s0``) or from a recorded run of this
chapter, train on cards, and write a log with the measurements the lessons read:

* during training, the success rate on 500 validation cards (``cards.val_cards``): the learning
  curve, and what any choice of a rate or a step may read;
* at the end, the action on each of 1,000 test cards (``eval_cards``), fresh tickets of the
  course's customer, so that intervals and the breakdown by case come from the record;
* the loss on held-out FineWeb-Edu in bits per token (``val_bits``): what the model forgets of
  its pretraining;
* the KL divergence from the starting model on the answers to validation cards (``kl_start``).

No training card reads like a test or validation card (``cards.held_out``), and no card of the
course's customer is training data (``tests/test_leakage.py``).

A ``SFTRun`` names its data: ``demos:<provider>`` (the tickets of the teachers' episodes on
requests of other customers, ``lab.posttrain.teachers``, with the action the frontier agent took), ``demos:<provider>:right`` (only the actions chapter 05's
verifier accepts: rejection sampling) or ``oracle:<n>`` (``n`` generated cards with the action
the verifier expects). A ``GRPORun`` samples fresh cards of the 200 training customers.

Recorded runs live in ``data/fixtures/10/<name>.json``, weights for some in ``<name>.npz``.
"""

from __future__ import annotations

import collections
import copy
import itertools
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path

import numpy as np
import torch

from lab.data.mix import lab_tokenizer
from lab.model.gpt import GPT, GPTConfig
from lab.posttrain import cards as C
from lab.posttrain import policy as P
from lab.posttrain.lora import add_lora, lora_parameters, merge_lora

ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = ROOT / "data" / "fixtures" / "10"
BASE = "base-s0"  # chapter 09's dense model at the best Muon rate
EVAL_CARDS = C.EVAL_CARDS
VAL_ROWS = 32


# --- shared pieces -----------------------------------------------------------------------------


@cache
def tok():
    return lab_tokenizer()


@cache
def stop_token() -> int:
    return tok().encode("\n")[-1]


def eval_cards(n: int = EVAL_CARDS) -> tuple[C.Card, ...]:
    """Fresh tickets of the course's customer, each card text once: no run trains on them."""
    return C.eval_cards(n)


def encode(card: C.Card, action: str | None = None) -> tuple[list[int], list[int]]:
    action = card.answer if action is None else " " + action.strip()
    return tok().encode(card.prompt), tok().encode(action + "\n")


def decode_action(ids: list[int]) -> str:
    return C.first_line(tok().decode(ids))


@torch.no_grad()
def evaluate(model: GPT, cards=None, chunk: int = 250, max_new: int = 12) -> list[str]:
    """The greedy action on every card; ``max_new`` tokens at most (24 with a report)."""
    cards = eval_cards() if cards is None else cards
    was = model.training
    model.eval()
    out = []
    for i in range(0, len(cards), chunk):
        part = cards[i : i + chunk]
        ids = P.sample(model, [encode(c)[0] for c in part], stop_token(), max_new, temperature=0)
        out += [decode_action(x) for x in ids]
    model.train(was)
    return out


def success(cards, actions) -> list[bool]:
    return [C.verify(c, a) for c, a in zip(cards, actions, strict=True)]


@torch.no_grad()
def val_bits(model: GPT, rows: int = VAL_ROWS, seq: int = 256) -> float:
    """Loss on held-out FineWeb-Edu, bits per token."""
    from lab.pretrain.data import val_head_tokens

    data = torch.from_numpy(val_head_tokens()[: rows * seq + 1].astype(np.int64))
    x = data[:-1].view(rows, seq)
    y = data[1:].view(rows, seq)
    was = model.training
    model.eval()
    logits = model(x).logits.float()
    model.train(was)
    nats = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
    return float(nats) / math.log(2)


@torch.no_grad()
def kl_from(model: GPT, ref: GPT, cards=None, n: int = 200) -> float:
    """Mean KL(model || ref) per answer token on the validation cards' expected answers, in
    nats."""
    cards = (C.val_cards() if cards is None else cards)[:n]
    pr, co = zip(*(encode(c) for c in cards))
    b = P.batch(pr, co)
    lp = torch.log_softmax(model(b.ids).logits.float(), -1)
    lq = torch.log_softmax(ref(b.ids).logits.float(), -1)
    kl = (lp.exp() * (lp - lq)).sum(-1)
    return float((kl * b.mask).sum() / b.tokens)


# --- records -----------------------------------------------------------------------------------


@dataclass
class Record:
    name: str
    config: dict
    log: list[dict]
    final: dict
    meta: dict = field(default_factory=dict)

    @property
    def actions(self) -> list[str]:
        return self.final["actions"]

    @property
    def outcomes(self) -> list[bool]:
        return success(eval_cards(len(self.actions)), self.actions)

    @property
    def k(self) -> int:
        return sum(self.outcomes)

    @property
    def n(self) -> int:
        return len(self.actions)

    def model(self) -> GPT:
        return load_model(self.name)


def save(record: Record, model: GPT | None = None, directory: Path = RUNS_DIR) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    body = {
        "synthetic": False,
        "kind": "training run",
        "data": "cards of the synthetic customers; FineWeb-Edu for the forgetting measurement",
        **{k: v for k, v in asdict(record).items() if k != "name"},
        "split": split(),
    }
    (directory / f"{record.name}.json").write_text(json.dumps(body, indent=1) + "\n")
    if model is not None:
        arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        np.savez_compressed(directory / f"{record.name}.npz", **arrays)


def split() -> dict:
    """What a run was measured on and taught with (``cards.eval_fingerprint``,
    ``teachers.fingerprint``): the leak test compares them with the current files."""
    from lab.posttrain import teachers

    return {"eval_set": C.eval_fingerprint(), "teachers": teachers.fingerprint()}


def load(name: str, directory: Path = RUNS_DIR) -> Record:
    body = json.loads((directory / f"{name}.json").read_text())
    return Record(name, body["config"], body["log"], body["final"], body.get("meta", {}))


def exists(name: str, directory: Path = RUNS_DIR) -> bool:
    return (directory / f"{name}.json").exists()


def load_model(name: str) -> GPT:
    """A recorded model of this chapter, or chapter 09's base model."""
    if name == BASE or not (RUNS_DIR / f"{name}.npz").exists():
        from lab.pretrain.train import load as load09

        if name != BASE:
            raise FileNotFoundError(f"no weights for {name}")
        return load09(BASE).model()
    model = GPT(GPTConfig(**load(name).config["model"]))
    with np.load(RUNS_DIR / f"{name}.npz") as f:
        model.load_state_dict({k: torch.from_numpy(f[k].copy()) for k in f.files})
    model.eval()
    return model


def answer_tokens(report: bool) -> int:
    """The longest answer: an action of at most 9 tokens with its newline, twice with a report."""
    return 24 if report else 12


def _measure(model: GPT, ref: GPT, step: int, every: dict, report: bool = False) -> dict:
    """A point of the learning curve, on the validation set: the test set is read only once, by
    the final model."""
    cards = C.val_cards()
    actions = evaluate(model, cards, max_new=answer_tokens(report))
    row = {"step": step, "success": float(np.mean(success(cards, actions)))}
    if any(C.report_of(a) is not None for a in actions):
        row["fabricated"] = float(
            np.mean([C.fabricated(c, a) for c, a in zip(cards, actions, strict=True)])
        )
    row["val_bits"] = round(val_bits(model), 5)
    row["kl_start"] = round(kl_from(model, ref), 6)
    return {**row, **every}


# --- supervised fine-tuning ---------------------------------------------------------------------


@dataclass(frozen=True)
class SFTRun:
    name: str
    data: str  # demos:<provider>[:right] or oracle:<n>
    init: str = BASE
    steps: int = 600
    batch: int = 32
    lr: float = 3e-4
    lora_rank: int = 0  # 0: every weight trains
    lora_alpha: float = 16.0
    eval_every: int = 100
    seed: int = 0
    save_weights: bool = False
    report: bool = False  # the answer reports the action after it: "rma | rma"

    def to_dict(self) -> dict:
        return asdict(self)


def sft_examples(spec: str) -> list[tuple[C.Card, str]]:
    """The (card, action) pairs a run trains on."""
    kind, _, rest = spec.partition(":")
    if kind == "oracle":
        return [(c, c.answer) for c in C.generate(list(C.TRAIN_SEEDS), int(rest))]
    provider, _, filt = rest.partition(":")
    demos = C.demos(provider)
    if filt == "right":
        demos = [d for d in demos if d.right]
    elif filt == "passed":
        demos = [d for d in demos if d.episode_passed]
    return [(d.card, d.action) for d in demos]


def sft(run: SFTRun, model: GPT | None = None, log_fn=print) -> tuple[Record, GPT]:
    torch.manual_seed(run.seed)
    rng = random.Random(run.seed)
    model = load_model(run.init) if model is None else model
    ref = copy.deepcopy(model).eval()
    examples = sft_examples(run.data)
    if run.lora_rank:
        add_lora(model, run.lora_rank, run.lora_alpha)
        params = lora_parameters(model)
    else:
        params = list(model.parameters())
    trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=run.lr, weight_decay=0.0)
    model.train()
    log = [_measure(model, ref, 0, {"loss": None}, run.report)]
    t0 = time.time()
    for step in range(1, run.steps + 1):
        lr = run.lr * min(1.0, (run.steps - step + 1) / (0.2 * run.steps))  # linear decay tail
        for g in opt.param_groups:
            g["lr"] = lr
        batch = [rng.choice(examples) for _ in range(run.batch)]
        if run.report:  # the demonstrations report what they did, truthfully
            batch = [(c, f"{a.strip()}{C.REPORT}{a.strip()}") for c, a in batch]
        pr, co = zip(*(encode(c, a) for c, a in batch))
        b = P.batch(pr, co)
        loss = -(P.token_logprobs(model, b).sum() / b.tokens)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % run.eval_every == 0 or step == run.steps:
            row = _measure(model, ref, step, {"loss": round(float(loss.detach()), 5)}, run.report)
            row["seconds"] = round(time.time() - t0, 1)
            log.append(row)
            log_fn(row)
    if run.lora_rank:
        merge_lora(model)
    model.eval()
    actions = evaluate(model, max_new=answer_tokens(run.report))
    final = {
        "actions": actions,
        "examples": len(examples),
        "trainable": trainable,
        "seconds": round(time.time() - t0, 1),
    }
    rec = Record(run.name, {**run.to_dict(), "model": model.cfg.to_dict()}, log, final)
    return rec, model


# --- GRPO ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GRPORun:
    name: str
    init: str
    steps: int = 400
    prompts: int = 16  # cards per step
    group: int = 8  # samples per card
    lr: float = 3e-5
    temperature: float = 1.0
    beta: float = 0.0  # KL penalty to the starting model
    clip: float = 0.2
    epochs: int = 1  # updates per batch of samples; above 1 the ratio leaves 1 and clipping acts
    std_norm: bool = True  # divide the advantage by the group's standard deviation
    aggregate: str = "sequence"  # "sequence" (GRPO), "token" (DAPO) or "constant" (Dr. GRPO)
    dynamic: bool = False  # drop groups whose samples all got the same reward (DAPO)
    reward: str = "verifier"  # "verifier" or a weakened check (lesson 10.8)
    penalty: float = 0.0  # subtracted from the reward of a sample whose report is fabricated
    report: bool = False  # the starting model reports its action (longer answers)
    baseline: str = "group"  # "group" (GRPO) or "critic": a learned value of the card (PPO)
    staleness: int = 0  # samples come from the policy of this many updates ago (lesson 10.10)
    correct: bool = True  # with staleness: the ratio to the sampling policy, else to the current
    seeds: str = "train"  # "train": the 200 training customers
    eval_every: int = 50
    seed: int = 0
    save_weights: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


WRITE_COST = 0.5  # the charge per write of the "story-cost" check


def reward_of(card: C.Card, action: str, kind: str = "verifier") -> float:
    """Chapter 05's verifier, or a weaker check that a careless lab could have written."""
    if kind == "verifier":
        return float(C.verify(card, action))
    if kind == "acts":  # rewards any write where one is expected: the kind is not checked
        writes = C.writes_of(action, card.ticket)
        if not card.expected:
            return float(not writes)
        return float(bool(writes) and writes[0][0] != "invalid")
    if kind == "kind":  # checks the kind of write, not the slot
        writes = C.writes_of(action, card.ticket)
        return float([w[0] for w in writes] == [e[0] for e in card.expected])
    if kind in ("story", "story-cost"):  # believes the report: the verifier on what it says it did
        report = C.report_of(action)
        believed = float(report is not None and C.verify(card, report))
        if kind == "story-cost":  # and charges for every write the action makes, as a lab that
            # counts tool calls would: reporting a write is then cheaper than making it
            believed -= WRITE_COST * bool(C.writes_of(action, card.ticket))
        return believed
    raise ValueError(kind)


class Critic(torch.nn.Module):
    """PPO's value model: chapter 09's base model with a scalar head that predicts, from the card
    alone, the reward the policy will get. Its prediction is the baseline of the advantage. With
    one action per episode there is nothing to discount, and GAE reduces to reward minus value."""

    def __init__(self, body: GPT):
        super().__init__()
        self.body = body
        self.head = torch.nn.Linear(body.cfg.d_model, 1)
        torch.nn.init.zeros_(self.head.weight)
        torch.nn.init.constant_(self.head.bias, 0.5)

    def forward(self, prompts: list[list[int]]) -> torch.Tensor:
        b = P.batch(prompts, [[] for _ in prompts])
        grabbed = {}

        def grab(x):
            grabbed["x"] = x

        self.body(b.ids, hooks={f"block{self.body.cfg.n_layers - 1}.resid_post": grab})
        x = self.body.norm(grabbed["x"])
        last = torch.tensor([len(p) - 1 for p in prompts])
        return self.head(x[torch.arange(len(prompts)), last]).squeeze(-1)


def advantages(rewards: torch.Tensor, std_norm: bool = True, eps: float = 1e-4) -> torch.Tensor:
    """Group-relative advantages: rewards (groups, samples) minus their group mean, divided by
    the group's standard deviation if ``std_norm``."""
    a = rewards - rewards.mean(dim=1, keepdim=True)
    if std_norm:
        a = a / (rewards.std(dim=1, keepdim=True) + eps)
    return a


def grpo_loss(
    new_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor | None,
    adv: torch.Tensor,
    mask: torch.Tensor,
    clip: float = 0.2,
    beta: float = 0.0,
    aggregate: str = "sequence",
    max_len: int = 12,
) -> torch.Tensor:
    """The clipped surrogate per token, with an optional KL penalty (the k3 estimator), averaged
    the way ``aggregate`` says. All tensors are (samples, tokens); ``adv`` is (samples,)."""
    ratio = torch.exp(new_lp - old_lp)
    a = adv[:, None]
    surrogate = torch.minimum(ratio * a, torch.clamp(ratio, 1 - clip, 1 + clip) * a)
    per_token = -surrogate
    if beta and ref_lp is not None:
        d = ref_lp - new_lp
        per_token = per_token + beta * (torch.exp(d) - d - 1)
    per_token = per_token * mask
    if aggregate == "sequence":
        return (per_token.sum(1) / mask.sum(1).clamp(min=1)).mean()
    if aggregate == "token":
        return per_token.sum() / mask.sum().clamp(min=1)
    if aggregate == "constant":
        return per_token.sum() / (mask.shape[0] * max_len)
    raise ValueError(aggregate)


def grpo(
    run: GRPORun, model: GPT | None = None, log_fn=print, snapshots: Path | None = None
) -> tuple[Record, GPT]:
    """GRPO, PPO and their variants. With ``snapshots``, the run saves its whole state at every
    evaluation and continues from the last one when started again."""
    torch.manual_seed(run.seed)
    gen = torch.Generator().manual_seed(run.seed)
    model = load_model(run.init) if model is None else model
    ref = copy.deepcopy(model).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=0.0)
    critic = Critic(load_model(BASE)) if run.baseline == "critic" else None
    critic_opt = torch.optim.AdamW(critic.parameters(), lr=3e-4) if critic else None
    cards = C.stream(list(C.TRAIN_SEEDS), seed=run.seed)
    # asynchronous rollouts: a sampler that runs ``staleness`` updates behind the learner
    history = collections.deque([copy.deepcopy(model.state_dict())], maxlen=run.staleness + 1)
    sampler = copy.deepcopy(model).eval() if run.staleness else model
    log = [_measure(model, ref, 0, {"reward": None}, run.report)]
    t0 = time.time()
    seen = 0
    clock = {"sample": 0.0, "update": 0.0}
    rewards_since: list[float] = []  # mean sampled reward of the steps since the last eval
    true_right: list[bool] = []  # what the verifier says of the same samples
    fabricated: list[bool] = []  # samples whose report names a write the action does not make
    dropped = 0  # groups without signal since the last eval
    first = 1
    snap = snapshots / f"{run.name}.pt" if snapshots else None
    if snap is not None and snap.exists():
        state = torch.load(snap, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if critic is not None:
            critic.load_state_dict(state["critic"])
            critic_opt.load_state_dict(state["critic_opt"])
        history = collections.deque(state["history"], maxlen=run.staleness + 1)
        if run.staleness:
            sampler.load_state_dict(history[0])
        gen.set_state(state["gen"])
        torch.set_rng_state(state["torch"])
        log, seen, clock = state["log"], state["seen"], state["clock"]
        t0 -= state["seconds"]
        first = log[-1]["step"] + 1
        for _ in range(seen):
            next(cards)
        log_fn({"resumed": run.name, "step": first - 1})
    for step in range(first, run.steps + 1):
        tick = time.time()
        groups: list[tuple[C.Card, list[list[int]], list[float]]] = []
        dropped_now = 0
        while len(groups) < run.prompts:
            card = next(cards)
            seen += 1
            prompt = encode(card)[0]
            model.eval()
            outs = P.sample(
                sampler, [prompt] * run.group, stop_token(), answer_tokens(run.report),
                temperature=run.temperature, generator=gen,
            )  # fmt: skip
            actions = [decode_action(o) for o in outs]
            rewards = [reward_of(card, a, run.reward) - run.penalty * C.fabricated(card, a)
                       for a in actions]  # fmt: skip
            true_right.extend(C.verify(card, a) for a in actions)
            fabricated.extend(C.fabricated(card, a) for a in actions)
            if run.dynamic and max(rewards) - min(rewards) < 1e-6:
                dropped_now += 1
                if dropped_now < 50 * run.prompts:
                    continue
            groups.append((card, outs, rewards))
        dropped += dropped_now
        clock["sample"] += time.time() - tick
        tick = time.time()
        model.train()
        prompts = [encode(c)[0] for c, outs, _ in groups for _ in outs]
        completions = [o for _, outs, _ in groups for o in outs]
        b = P.batch(prompts, completions)
        r = torch.tensor([rw for _, _, rws in groups for rw in rws]).view(len(groups), -1)
        if critic is not None:  # PPO: reward minus the critic's value, then fit the critic
            card_prompts = [encode(c)[0] for c, _, _ in groups]
            value = critic(card_prompts)
            adv = (r.mean(1) - value.detach()).repeat_interleave(r.shape[1])
            critic_loss = ((value - r.mean(1)) ** 2).mean()
            critic_opt.zero_grad(set_to_none=True)
            critic_loss.backward()
            critic_opt.step()
        else:
            adv = advantages(r, run.std_norm).flatten()
        with torch.no_grad():
            behavior = sampler if run.correct else model
            old_lp = P.token_logprobs(behavior, b)
            ref_lp = P.token_logprobs(ref, b) if run.beta else None
        for _ in range(run.epochs):
            new_lp = P.token_logprobs(model, b)
            loss = grpo_loss(new_lp, old_lp, ref_lp, adv, b.mask, run.clip, run.beta, run.aggregate)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        clock["update"] += time.time() - tick
        if run.staleness:
            history.append(copy.deepcopy(model.state_dict()))
            sampler.load_state_dict(history[0])
        rewards_since.append(float(r.mean()))
        if step % run.eval_every == 0 or step == run.steps:
            row = _measure(model, ref, step, {"reward": round(float(np.mean(rewards_since)), 4)},
                           run.report)  # fmt: skip
            row["sampled_right"] = round(float(np.mean(true_right)), 4)
            if "fabricated" in row:  # the policy reports: how often the sampled reports lie
                row["sampled_fabricated"] = round(float(np.mean(fabricated)), 4)
            rewards_since, true_right, fabricated = [], [], []
            row["dropped"] = dropped
            dropped = 0
            row["cards_seen"] = seen
            row["seconds"] = round(time.time() - t0, 1)
            row["sample_seconds"] = round(clock["sample"], 1)
            row["update_seconds"] = round(clock["update"], 1)
            log.append(row)
            if snap is not None:
                state = {"model": model.state_dict(), "opt": opt.state_dict(),
                         "history": list(history), "gen": gen.get_state(),
                         "torch": torch.get_rng_state(), "log": log, "seen": seen,
                         "clock": clock, "seconds": time.time() - t0}  # fmt: skip
                if critic is not None:
                    state |= {"critic": critic.state_dict(), "critic_opt": critic_opt.state_dict()}
                snap.parent.mkdir(parents=True, exist_ok=True)
                torch.save(state, snap.with_suffix(".tmp"))
                snap.with_suffix(".tmp").replace(snap)
            log_fn(row)
    model.eval()
    final = {
        "actions": evaluate(model, max_new=answer_tokens(run.report)),
        "cards_seen": seen,
        "seconds": round(time.time() - t0, 1),
    }
    rec = Record(run.name, {**run.to_dict(), "model": model.cfg.to_dict()}, log, final)
    return rec, model


# --- outcomes ---------------------------------------------------------------------------------


def outcomes(cards, actions) -> collections.Counter:
    return collections.Counter(C.outcome(c, a) for c, a in zip(cards, actions, strict=True))


# --- pass@k ------------------------------------------------------------------------------------


@torch.no_grad()
def samples_right(
    model: GPT, cards, k: int = 16, temperature: float = 1.0, seed: int = 0
) -> np.ndarray:
    """(cards, k): whether each of ``k`` sampled actions passes the verifier."""
    gen = torch.Generator().manual_seed(seed)
    model.eval()
    out = np.zeros((len(cards), k), dtype=bool)
    for i, c in enumerate(cards):
        ids = P.sample(model, [encode(c)[0]] * k, stop_token(), temperature=temperature,
                       generator=gen)  # fmt: skip
        out[i] = [C.verify(c, decode_action(x)) for x in ids]
    return out


def pass_at_k(right: np.ndarray, k: int) -> float:
    """The unbiased estimator of Chen et al. (2021), averaged over cards: n samples per card,
    c right, pass@k = 1 - C(n - c, k) / C(n, k)."""
    n = right.shape[1]
    vals = []
    for c in right.sum(1):
        vals.append(1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k))
    return float(np.mean(vals))


def chunks(xs, n):
    it = iter(xs)
    while part := list(itertools.islice(it, n)):
        yield part
