"""The pretraining loop of chapter 09: one function for the CPU runs of the lessons and the GPU runs.

A ``Run`` is the complete description of a training run: the model, the optimizer, the
schedule, the batch, the data mixture and the seed. ``pretrain`` trains it and writes a log
with the training loss, the learning rate, and at every evaluation the loss on held-out
FineWeb-Edu and on the customer's documents in bits per byte, the share of tokens the busiest
expert received, and the lowest attention entropy (lesson 09.3's sign of instability).

A ``Guard`` watches the run: it stops on a loss that is not finite or has grown far above the
best so far, and at a wall-clock limit. On the GPU the same guard ends a run before the budget
is gone; the virtual machine itself has a hard time limit on top (``scripts/gcp``).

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
        return self.steps * self.batch * self.seq

    def to_dict(self) -> dict:
        return {**asdict(self), "model": self.model.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> Run:
        return cls(**{**d, "model": GPTConfig(**d["model"])})


@dataclass
class Guard:
    """Stop a run that diverged or ran out of time. ``spike``: stop when the training loss,
    averaged over ``window`` steps, exceeds the best average by this many nats."""

    max_seconds: float | None = None
    spike: float = 2.0
    window: int = 20


def _loss(model: GPT, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    logits = model(x).logits
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), y.reshape(-1))


@torch.no_grad()
def window_bits(
    model: GPT, data: torch.Tensor, seq: int, rows: int
) -> tuple[np.ndarray, np.ndarray]:
    """Summed loss in bits and target bytes of each of the first ``rows`` windows of ``data``."""
    n = min(rows, (len(data) - 1) // seq)
    x = data[: n * seq].view(n, seq)
    y = data[1 : n * seq + 1].view(n, seq)
    was = model.training
    model.eval()
    bits = []
    device = next(model.parameters()).device
    for i in range(0, n, 16):
        logits = model(x[i : i + 16].to(device)).logits.float()
        nats = F.cross_entropy(logits.transpose(1, 2), y[i : i + 16].to(device), reduction="none")
        bits.append((nats.sum(1) / math.log(2)).cpu())
    model.train(was)
    nbytes = token_bytes()[y].sum(1)
    return torch.cat(bits).numpy(), nbytes.numpy()


def bpb(model: GPT, data: torch.Tensor, seq: int, rows: int) -> float:
    bits, nbytes = window_bits(model, data, seq, rows)
    return float(bits.sum() / nbytes.sum())


@torch.no_grad()
def attention_entropy(model: GPT, x: torch.Tensor) -> float:
    """The lowest mean entropy of any head's attention, in nats: near zero, a head puts all its
    weight on one key, which is how attention logits that grow without bound show up."""
    lowest = [math.inf]

    def read(p: torch.Tensor) -> None:
        h = -(p * p.clamp_min(1e-12).log()).sum(-1)  # (batch, heads, seq)
        lowest[0] = min(lowest[0], float(h[..., 8:].mean((0, 2)).min()))  # skip the first keys

    was = model.training
    model.eval()
    hooks = {f"block{i}.attn_pattern": read for i in range(model.cfg.n_layers)}
    model(x, hooks=hooks)
    model.train(was)
    return lowest[0]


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
    torch.manual_seed(run.seed)
    model = GPT(run.model).to(device)
    if init is not None:
        model.load_state_dict(init)
    if wrap is not None:
        wrap(model)
    opt = make_optimizer(model, run.optimizer, run.lr, run.adam_lr, run.weight_decay)
    data.domain_share = run.domain_share
    gen = torch.Generator().manual_seed(run.seed)
    first = 0
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        data.web.pos, data.domain.pos = resume["web_pos"], resume["domain_pos"]
        gen.set_state(resume["generator"])
        first = resume["step"]
    guard = guard or Guard()
    log: list[dict] = []
    recent: list[float] = []
    best = math.inf
    status = "finished"
    kept = {}
    start = time.perf_counter()
    for step in range(first, steps if steps is not None else run.steps):
        opt.scale(factor(run.schedule, step, run.steps, run.warmup, run.decay))
        x, y = data.batch(run.batch, run.seq, gen)
        loss = _loss(model, x.to(device), y.to(device))
        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), run.clip)
        opt.step()
        if run.model.n_experts and run.balance_rate:
            balance(model, run.balance_rate)
        value = loss.item()
        row = {"step": step + 1, "train_loss": round(value, 5), "lr": opt.param_groups[0]["lr"]}
        row["grad_norm"] = round(float(norm), 4)
        if (step + 1) % run.eval_every == 0 or step == 0:
            row["val_bpb"] = round(bpb(model, data.val, run.seq, run.eval_rows), 5)
            row["customer_bpb"] = round(bpb(model, data.customer, run.seq, run.eval_rows), 5)
            row["attn_entropy"] = round(attention_entropy(model, x[:4].to(device)), 4)
            if run.model.n_experts:
                row["imbalance"] = round(imbalance(model), 3)
            if report:
                report(row)
        log.append(row)
        if step + 1 in snapshots:
            kept[step + 1] = {
                "step": step + 1,
                "model": {k: v.detach().clone() for k, v in model.state_dict().items()},
                "optimizer": copy.deepcopy(opt.state_dict()),
                "web_pos": data.web.pos,
                "domain_pos": data.domain.pos,
                "generator": gen.get_state(),
            }
        # the guard
        recent = (recent + [value])[-guard.window :]
        mean = sum(recent) / len(recent)
        if len(recent) == guard.window:
            best = min(best, mean)
        if not math.isfinite(value) or (step > run.warmup and mean > best + guard.spike):
            status = "diverged"
            break
        if guard.max_seconds and time.perf_counter() - start > guard.max_seconds:
            status = "stopped at the time limit"
            break
    seconds = time.perf_counter() - start
    summary = {
        "status": status,
        "seconds": round(seconds, 1),
        "tokens": log[-1]["step"] * run.batch * run.seq if log else 0,
        "web_epochs": data.web.epochs,
        "snapshots": kept,
    }
    return model, log, summary


@torch.no_grad()
def final_eval(model: GPT, data: Data, run: Run, rows: int = 256) -> dict:
    """The numbers every recorded run keeps: validation and customer loss, the customer's
    facts separately (chapter 08's digit loss), and per-window bits for paired comparisons."""
    from lab.data.mix import lab_tokenizer, loss_on_digits

    bits, nbytes = window_bits(model, data.val, run.seq, rows)
    cust_bits, cust_bytes = window_bits(model, data.customer, run.seq, 10_000)
    model.eval()
    digits = loss_on_digits(model.cpu(), lab_tokenizer(), data.customer, run.seq)
    return {
        "val_bpb": round(float(bits.sum() / nbytes.sum()), 5),
        "customer_bpb": round(float(cust_bits.sum() / cust_bytes.sum()), 5),
        "customer_digits": digits,
        "val_window_bits": [round(float(b), 3) for b in bits],
        "val_window_bytes": [int(b) for b in nbytes],
    }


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
        return Run.from_dict(self.config)

    def model(self) -> GPT:
        model = GPT(GPTConfig(**self.config["model"]))
        with np.load(RUNS_DIR / f"{self.name}.npz") as f:
            model.load_state_dict({k: torch.from_numpy(f[k].copy()) for k in f.files})
        model.eval()
        return model

    def evals(self, key: str) -> tuple[list[int], list[float]]:
        rows = [r for r in self.log if key in r]
        return [r["step"] for r in rows], [r[key] for r in rows]


def save(record: Record, model: GPT | None = None) -> None:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if model is not None:
        arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        np.savez_compressed(RUNS_DIR / f"{record.name}.npz", **arrays)
    body = {
        "synthetic": False,  # FineWeb-Edu is real web text; domain text and customer synthetic
        "kind": "training run",
        "data": "FineWeb-Edu shard (real), domain text and customer documents (synthetic)",
        **{k: v for k, v in asdict(record).items() if k != "name"},
    }
    (RUNS_DIR / f"{record.name}.json").write_text(json.dumps(body, indent=1) + "\n")


def load(name: str) -> Record:
    body = json.loads((RUNS_DIR / f"{name}.json").read_text())
    return Record(name, body["config"], body["log"], body["final"], body.get("meta", {}))


def exists(name: str) -> bool:
    return (RUNS_DIR / f"{name}.json").exists()
