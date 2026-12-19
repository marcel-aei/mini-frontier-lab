"""Chapter 09 on GPUs: tokenizer and token shards, the sweep and the main run, each under a guard.

The CPU runs of the lessons and the GPU runs use the same model (``lab.model.gpt``), the same
optimizer (``lab.pretrain.muon``) and the same schedule (``lab.pretrain.schedule``). What
changes at scale is around them:

- **Tokenizer**: 32,768 tokens trained by rustbpe on FineWeb-Edu (chapter 08: equal to the
  lab's own trainer merge for merge), encoded with tiktoken for speed, with a beginning-of-
  sequence token in front of every document, as in nanochat.
- **Data**: shards of ``uint16`` tokens written once (``prep``), read in order; every rank of a
  multi-GPU run reads its own rows.
- **Model**: nanochat's shapes: width 64 times depth, heads of 128, context 2,048.
- **Precision and speed**: bfloat16 autocast, PyTorch's fused attention, ``torch.compile``.
- **Several GPUs**: DistributedDataParallel; every rank applies Muon to the averaged gradient.
- **Guard**: the loop stops on a loss that is not finite or jumps, and at a time limit derived
  from the money the run may spend; checkpoints go to the object store every ``save_every`` seconds,
  so a preempted Spot VM loses at most that much.

Plans (``PLANS``) name a machine, a time limit and what runs; ``estimate`` prices them from
``lab.core.cost.MACHINES``, at GCP or at another provider (``at``). Nothing here starts a
machine: ``scripts/gpu/ctl.py`` does (``lab.core.compute``), and only from the workflow that
the owner of the project starts by hand.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import pickle
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lab.core import store
from lab.core.cost import MACHINES, machine_price
from lab.model.gpt import GPT, GPTConfig
from lab.pretrain.muon import make_optimizer
from lab.pretrain.schedule import factor
from lab.pretrain.train import Guard, Run

GPU_VOCAB = 32_768
BOS = "<|bos|>"
SEQ = 2_048
SHARD_TOKENS = 1 << 27  # 128 M tokens per shard file, 256 MB
FINEWEB_SHARDS = "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/{rev}/shard_{i:05d}.parquet"


def gpu_model(depth: int, vocab: int = GPU_VOCAB, seq: int = SEQ, **kw) -> GPTConfig:
    """nanochat's shape: width ``64 * depth`` rounded up to heads of 128."""
    raise NotImplementedError


@dataclass(frozen=True)
class Plan:
    name: str
    machine: str
    hours: float  # the VM deletes itself after this long, whatever happens
    description: str
    shards: int = 0  # FineWeb-Edu shards the plan needs (prep downloads them)
    # the machine at providers other than GCP, as (where, machine); where is the key of the
    # provider's prices in lab.core.cost.MACHINES
    elsewhere: tuple[tuple[str, str], ...] = ()


PLANS = {
    "prep": Plan(  # no GPU needed: 8 CPUs, no GPU quota, fits a new project's 12 CPUs
        "prep",
        "n2-standard-8",
        2.0,
        "download FineWeb-Edu shards, train the 32,768-token tokenizer, write token shards",
        shards=121,
    ),
    "smoke": Plan(
        "smoke",
        "g2-standard-8",
        1.5,
        "CORE of GPT-2 small against its published value; 200 steps of a depth-8 model with a "
        "checkpoint, a resume and a provoked guard stop",
        elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),),
    ),
    "sweep": Plan(
        "sweep",
        "a3-highgpu-8g",
        0.75,
        "IsoFLOP sweep: five depths at three budgets, one run per GPU",
        elsewhere=(("nebius", "gpu-h100-sxm/8gpu-128vcpu-1600gb"),),
    ),
    "main": Plan(
        "main",
        "a3-highgpu-8g",
        2.5,
        "the main run on eight GPUs, size and tokens from the sweep's fit, CORE at the end",
        elsewhere=(("nebius", "gpu-h100-sxm/8gpu-128vcpu-1600gb"),),
    ),
    "evaluate": Plan(  # args: --of <main run id>
        "evaluate",
        "g2-standard-8",
        1.5,
        "the main run's evals again from its last checkpoint, on one GPU",
        elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),),
    ),
}


def at(plan: Plan, where: str) -> Plan:
    """The plan at a provider's prices: ``where`` is a GCP region or another provider's key
    in ``lab.core.cost.MACHINES``. The time limit
    stays, because the machine has as many GPUs of the same kind or faster ones."""
    raise NotImplementedError


def estimate(plan: Plan, region: str, spot: bool = True) -> dict:
    """The most the plan can cost: its time limit times the machine's price (a calculation)."""
    raise NotImplementedError


def on_machine(plan: Plan, machine: str, region: str) -> Plan:
    """The plan on another machine of the same GPU: the time limit scales with the GPUs, so
    that the same work fits (two H100 instead of eight: four times as long, the same cost)."""
    raise NotImplementedError


def seconds_for(
    max_usd: float, plan: Plan, region: str, margin: float = 0.1, spot: bool = True
) -> float:
    """The wall-clock time a run may take so that the machine costs at most ``max_usd``."""
    raise NotImplementedError


# --- tokenizer and shards ----------------------------------------------------------------------


def train_tokenizer(texts, vocab: int = GPU_VOCAB):
    """rustbpe for training, tiktoken for encoding; ``<|bos|>`` is the last id."""
    raise NotImplementedError


def token_bytes_of(enc) -> torch.Tensor:
    """Bytes of every token, 0 for the special one (it covers no text)."""
    raise NotImplementedError


def write_shards(docs, enc, out: Path, prefix: str) -> list[Path]:
    """Documents, each after ``<|bos|>``, into files of ``SHARD_TOKENS`` uint16 tokens."""
    raise NotImplementedError


class ShardWriter:
    """``write_shards`` for a stream of document batches, one batch in memory at a time."""

    def __init__(self, enc, out: Path, prefix: str):
        raise NotImplementedError

    def add(self, docs: list[str]) -> None:
        raise NotImplementedError

    def _write(self) -> None:
        raise NotImplementedError

    def close(self) -> list[Path]:
        raise NotImplementedError


def _flush(buf: list[np.ndarray], path: Path) -> Path:
    raise NotImplementedError


class ShardLoader:
    """Rows of ``seq + 1`` tokens read in order across shard files; rank ``r`` of ``w`` takes
    every ``w``-th row, so the ranks never read the same tokens."""

    def __init__(self, paths: list[Path], seq: int, rank: int = 0, world: int = 1):
        raise NotImplementedError

    def total_rows(self) -> int:
        raise NotImplementedError

    def _get(self, i: int) -> np.ndarray:
        raise NotImplementedError

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def state(self) -> dict:
        raise NotImplementedError


# --- the distributed training loop ---------------------------------------------------------------


@dataclass
class Dist:
    rank: int = 0
    world: int = 1
    local: int = 0

    @property
    def main(self) -> bool:
        raise NotImplementedError


def init_dist() -> tuple[Dist, str]:
    """Rank and device from torchrun's environment; NCCL on GPUs, gloo on a CPU (for tests)."""
    raise NotImplementedError


def upload(local: Path, remote: str | None) -> None:
    """Copy to the object store (``lab.core.store``, on any provider); without one, keep it."""
    raise NotImplementedError


@torch.no_grad()
def val_bpb(model, loader: ShardLoader, token_bytes: torch.Tensor, rows: int, device: str) -> float:
    """Bits per byte over the first ``rows`` validation rows (the same rows every time)."""
    raise NotImplementedError


def train_gpu(
    run: Run,
    train: ShardLoader,
    val: ShardLoader,
    token_bytes: torch.Tensor,
    out: Path,
    remote: str | None = None,
    guard: Guard | None = None,
    batch_per_rank: int = 16,
    save_every: float = 600.0,
    resume: dict | None = None,
    compile_model: bool = True,
    report=print,
    stop_at: int | None = None,
) -> tuple[GPT, list[dict], dict]:
    """Train ``run`` on one or more GPUs. ``run.batch`` is the global batch in rows; each rank
    computes ``batch_per_rank`` rows per micro-step and accumulates to it. ``stop_at`` ends
    early under the full run's schedule (the smoke test resumes from there)."""
    raise NotImplementedError


class _null:
    def __enter__(self):
        raise NotImplementedError

    def __exit__(self, *a):
        raise NotImplementedError


def weights(state: dict) -> dict:
    """A checkpoint's weights without the prefixes of torch.compile and DistributedDataParallel."""
    raise NotImplementedError


# The main run's model as published by scripts/gpu/publish.py (the revision pins the upload).
PUBLISHED = {
    "repo": "MarcelDeSutter/mini-frontier-lab-base",
    "revision": "faa10e73e0ff08fcd65bb2fff099e4514030b121",
}


class _TokenizerUnpickler(pickle.Unpickler):
    """A pickle can run any code it names. The tokenizer needs exactly one class, so every
    other name is refused: a file swapped on the hub fails instead of running."""

    def find_class(self, module: str, name: str):
        raise NotImplementedError


def load_published(repo: str = PUBLISHED["repo"], revision: str | None = PUBLISHED["revision"]):
    """The main run's model and tokenizer as published by scripts/gpu/publish.py: ``repo`` is a
    Hugging Face model id or a local folder with the same files. Returns (model, encoding)."""
    raise NotImplementedError


def save_checkpoint(out: Path, model, opt, train: ShardLoader, step: int, run: Run, log, remote):
    raise NotImplementedError


def sweep_runs(budgets=(3e16, 1e17, 3e17), depths=(6, 8, 10, 12, 14)) -> dict[str, Run]:
    """The GPU IsoFLOP sweep: one run per GPU, global batch 128 rows of 2,048 tokens."""
    raise NotImplementedError


# --- the act number ------------------------------------------------------------------------------

# The last leaderboard entry trained on FineWeb-Edu, the lab's data; later entries moved to a
# ClimbMix-based mixture (docs/state-of-the-art.md), and data change CORE at equal compute.
NANOCHAT = {
    "core": 0.2602,
    "hours": 2.76,
    "machine": "a3-highgpu-8g",
    "source": "nanochat README, time-to-GPT-2 leaderboard, entry 3 (commit 2c062aa), FineWeb-Edu",
}


def act_number(core: float, hours: float, machine: str, region: str, spot: bool = True) -> dict:
    """CORE per dollar of training: the machine hours of the training loop at the price of
    ``lab.core.cost`` (a calculation from measured hours). nanochat's entry is priced the same
    way, at the same machine and region, so that only the runs differ, not the prices."""
    raise NotImplementedError


# --- pretrain or post-train: the customer's question at the end of the act --------------------

H100_BF16_FLOPS = 989e12  # dense bfloat16 peak of one H100 SXM, without sparsity
OPEN_WEIGHT = {  # the candidate the customer could run on its own hardware
    "name": "Qwen3-4B",
    "params": 4.0e9,
    "tokens": 36e12,
    "license": "Apache-2.0",
    "source": "Qwen3 Technical Report (arXiv 2505.09388), section 3.1 and table 7",
}


def pretraining_cost(
    params: float,
    tokens: float,
    machine: str = "a3-highgpu-8g",
    region: str = "europe-west4",
    utilization: float = 0.4,
    spot: bool = True,
) -> dict:
    """What pretraining ``params`` on ``tokens`` would cost the lab: 6 N D FLOPs, machine hours at
    ``utilization`` of the GPUs' peak, at the price of ``lab.core.cost``. A calculation, not a
    measurement: the utilization is an assumption, and attention's FLOPs are left out."""
    raise NotImplementedError
