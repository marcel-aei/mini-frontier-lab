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
    if step < warmup:
        return lr * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def held_out_loss(model: GPT, data: torch.Tensor, seq: int, limit: int) -> float:
    """Mean cross-entropy in nats per byte over non-overlapping windows."""
    model.eval()
    x, y = tiles(data, seq, limit)
    logits = model(x).logits
    model.train()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)).item()


def train_lm(
    run: LMRun, corpus: Corpus | None = None, steps: int | None = None
) -> tuple[GPT, list[dict]]:
    """Train from a fixed seed and return the model and its log. ``steps`` stops early, with
    the schedule of the full run (for the replay test)."""
    corpus = corpus or Corpus.make(run.train_seeds)
    torch.manual_seed(run.seed)
    model = GPT(run.model)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": run.weight_decay},
            {"params": other, "weight_decay": 0.0},
        ],
        lr=run.lr,
        betas=(0.9, 0.95),
    )
    gen = torch.Generator().manual_seed(run.seed)
    log = []
    for step in range(steps if steps is not None else run.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, run.steps, run.lr, run.warmup)
        x, y = windows(corpus.train, run.batch, run.seq, gen)
        logits = model(x).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        row = {"step": step + 1, "train_loss": round(loss.item(), 5)}
        if (step + 1) % run.eval_every == 0 or step == 0:
            row["held_out_loss"] = round(
                held_out_loss(model, corpus.held_out, run.seq, run.eval_tiles), 5
            )
        log.append(row)
    return model, log


# --- recorded runs --------------------------------------------------------------------------


@dataclass
class Recorded:
    """A recorded run: the config it was trained with, its log, and its final weights."""

    name: str
    config: dict
    log: list[dict]
    meta: dict = field(default_factory=dict)

    def weights(self) -> dict[str, torch.Tensor]:
        with np.load(RUNS_DIR / f"{self.name}.npz") as f:
            return {k: torch.from_numpy(f[k].copy()) for k in f.files}


def save_run(name: str, model: GPT | None, config: dict, log: list[dict], meta: dict) -> Path:
    """Write the log and, if given, the weights of a run to ``data/fixtures/07``."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    if model is not None:
        arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        np.savez_compressed(RUNS_DIR / f"{name}.npz", **arrays)
    path = RUNS_DIR / f"{name}.json"
    body = {
        "synthetic": True,  # the data are generated; the training run itself was recorded
        "kind": "training run",
        "config": config,
        "meta": meta,
        "log": log,
    }
    path.write_text(json.dumps(body, indent=1) + "\n", encoding="utf-8")
    return path


def load_run(name: str) -> Recorded:
    body = json.loads((RUNS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    return Recorded(name, body["config"], body["log"], body.get("meta", {}))


def lm_config(run: LMRun) -> dict:
    return {**asdict(run), "model": run.model.to_dict()}


def load_lm(name: str = "docs-gpt") -> tuple[GPT, Recorded]:
    """The recorded model of the customer's documents, ready for generation."""
    rec = load_run(name)
    model = GPT(GPTConfig(**rec.config["model"]))
    model.load_state_dict(rec.weights())
    model.eval()
    return model, rec
