"""Every recorded run of chapter 09 on the CPU: its name, its ``Run``, and what it starts from.

All runs train on the same stream (FineWeb-Edu plus 5 percent domain text, ``lab.pretrain.data``)
with the same recipe unless the experiment changes it: the base model of 4 layers of width 128
(1.85 million parameters, 1.33 million of them multiplying each token), Muon at 0.02 for the
block matrices and AdamW at 0.003 for the rest, a WSD schedule, batches of 16 sequences of 256
tokens, normalized queries and keys, and logits capped at 15 (nanochat's recipe at small scale).

The experiments, one per lesson:

- ``opt-*``: Muon and AdamW over a range of learning rates (09.1)
- ``stab-*``: AdamW at high learning rates with and without normalized queries and keys (09.3)
- ``sched-*``: cosine runs of three lengths against one WSD run and two decayed branches (09.4)
- ``iso-*``: five sizes at each of three compute budgets (09.5)
- ``base-s*``, ``moe-*``: dense against a mixture of 8 experts at equal active compute (09.7)
- ``attn-*``: grouped-query and latent attention against multi-head attention (09.9)
- ``ctx-*``: the base model trained on at 1,024 tokens, three ways to extend RoPE (09.11)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from lab.model.gpt import GPTConfig
from lab.pretrain.scaling import flops_per_token
from lab.pretrain.train import Run

VOCAB = 4096
BASE_MODEL = GPTConfig(
    vocab=VOCAB,
    d_model=128,
    n_layers=4,
    n_heads=4,
    max_seq=256,
    qk_norm=True,
    softcap=15.0,
    sdpa=True,
)
BASE = Run(BASE_MODEL, steps=1000)  # Muon at 0.02: the schedules and IsoFLOP runs
# The comparisons of architectures (09.7, 09.9) and the context runs (09.11) use the best Muon
# rate of lesson 09.1's sweep, so that no variant is compared at a rate that handicaps it.
ABLATION_LR = 0.005
TINY_MODEL = replace(BASE_MODEL, d_model=32, n_layers=1, n_heads=2, max_seq=64)
TINY = Run(TINY_MODEL, steps=12, batch=4, seq=64, warmup=2, eval_every=4, eval_rows=4)

MUON_LRS = (0.00125, 0.0025, 0.005, 0.01, 0.02, 0.04, 0.08)
ADAMW_LRS = (0.0005, 0.001, 0.002, 0.004, 0.008)
STABILITY_LRS = (0.003, 0.01, 0.03, 0.1)
SCHEDULE_LENGTHS = (500, 1000, 1500)
BUDGETS = (1e13, 3e13, 1e14)
# (layers, width), head width 32; each budget gets the five shapes around its expected best
SHAPES = ((1, 32), (2, 64), (3, 96), (4, 128), (5, 160), (6, 192))
SHAPES_AT = {1e13: SHAPES[:5], 3e13: SHAPES[:5], 1e14: SHAPES[1:]}
CONTEXT = 1024
NTK_BASE = 10_000 * (CONTEXT / 256) ** (32 / 30)  # base raised for a 4x longer context


@dataclass(frozen=True)
class Planned:
    name: str
    run: Run
    start: str | None = None  # a recorded run whose weights or snapshot it continues
    snapshot: int | None = None  # continue the snapshot of ``start`` taken after this step
    snapshots: tuple[int, ...] = ()
    weights: bool = False  # store the final weights


def shape(layers: int, width: int, base: GPTConfig = BASE_MODEL) -> GPTConfig:
    raise NotImplementedError


def iso_steps(cfg: GPTConfig, budget: float, run: Run = BASE) -> int:
    raise NotImplementedError


def plan(size: str = "full") -> dict[str, Planned]:
    raise NotImplementedError


def _tiny_shape(cfg: GPTConfig) -> dict:
    raise NotImplementedError
