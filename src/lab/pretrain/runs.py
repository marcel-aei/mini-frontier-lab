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
    return replace(base, d_model=width, n_layers=layers, n_heads=width // 32)


def iso_steps(cfg: GPTConfig, budget: float, run: Run = BASE) -> int:
    return max(20, round(budget / (flops_per_token(cfg, run.seq) * run.batch * run.seq)))


def plan(size: str = "full") -> dict[str, Planned]:
    base = BASE if size == "full" else TINY
    scale = 1 if size == "full" else 0  # tiny: the same names, a few steps each
    out: dict[str, Planned] = {}

    def add(name: str, run: Run, **kw) -> None:
        if not scale:  # the same experiment at the tiny shape, for tests
            run = replace(
                run,
                model=replace(run.model, **_tiny_shape(run.model)),
                batch=min(run.batch, TINY.batch),
                seq=TINY.seq if run.seq <= 256 else 128,
                warmup=TINY.warmup,
                eval_every=TINY.eval_every,
                eval_rows=TINY.eval_rows,
            )
        out[name] = Planned(name, run, **kw)

    # 09.1 optimizers
    for lr in MUON_LRS:
        add(f"opt-muon-{lr}", replace(base, lr=lr), weights=lr == 0.02)
    for lr in ADAMW_LRS:
        add(f"opt-adamw-{lr}", replace(base, optimizer="adamw", lr=lr))
    # 09.3 stability: AdamW, no logit cap, with and without normalized queries and keys
    for lr in STABILITY_LRS:
        for qk in (True, False):
            model = replace(base.model, qk_norm=qk, softcap=0.0)
            name = f"stab-{'qk' if qk else 'plain'}-{lr}"
            add(name, replace(base, model=model, optimizer="adamw", lr=lr, steps=600 * scale or 12))
    # 09.4 schedules
    longest = max(SCHEDULE_LENGTHS)
    for n in SCHEDULE_LENGTHS:
        add(f"sched-cosine-{n}", replace(base, schedule="cosine", steps=n * scale or 12))
    branches = [round(0.8 * n) for n in SCHEDULE_LENGTHS[:-1]]
    add(
        f"sched-wsd-{longest}",
        replace(base, steps=longest * scale or 12),
        snapshots=tuple(branches) if scale else (8,),
    )
    for n, at in zip(SCHEDULE_LENGTHS[:-1], branches, strict=True):
        add(
            f"sched-wsd-{n}",
            replace(base, steps=n * scale or 10),
            start=f"sched-wsd-{longest}",
            snapshot=at if scale else 8,
        )
    # 09.5 IsoFLOP
    for budget in BUDGETS:
        for layers, width in SHAPES_AT[budget]:
            cfg = shape(layers, width, base.model)
            steps = iso_steps(cfg, budget, base) if scale else 12
            warmup = min(50, max(5, steps // 10))
            run = replace(base, model=cfg, steps=steps, warmup=warmup)
            run = replace(run, eval_every=max(10, steps // 10))
            add(f"iso-{budget:.0e}-{layers}x{width}", run)
    # 09.7 experts and 09.9 attention at the best rate of the sweep: two seeds each, a third
    # for the dense model and the mixture, whose two seeds differ by more than the dense ones
    base = replace(base, lr=ABLATION_LR)
    moe = replace(base.model, n_experts=8, top_k=2)
    for seed in (0, 1, 2):
        add(f"base-s{seed}", replace(base, seed=seed), weights=seed == 0)
        add(f"moe-s{seed}", replace(base, model=moe, seed=seed), weights=seed == 0)
    for seed in (0, 1):
        add(
            f"attn-gqa-s{seed}",
            replace(base, model=replace(base.model, n_kv_heads=1), seed=seed),
        )
        mla = replace(base.model, kv_latent=32, rope_dim=16)
        add(f"attn-mla-s{seed}", replace(base, model=mla, seed=seed), weights=seed == 0)
    add(
        "moe-nobalance-s0",
        replace(base, model=replace(base.model, n_experts=8, top_k=2), balance_rate=0.0),
        weights=True,
    )
    # 09.11 context: continue the base model at 1,024 tokens, a quarter of the batch
    long = replace(base.model, max_seq=CONTEXT if scale else 128)
    variants = {
        "ctx-plain": long,
        "ctx-interp": replace(long, rope_interp=CONTEXT / 256 if scale else 2.0),
        "ctx-base": replace(long, rope_base=NTK_BASE),
    }
    for name, cfg in variants.items():
        run = replace(
            base,
            model=cfg,
            steps=300 * scale or 6,
            batch=4 * scale or 2,
            seq=CONTEXT if scale else 128,
            warmup=30 * scale or 2,
            decay=0.3,
            eval_every=50 * scale or 3,
        )
        add(name, run, start="base-s0", weights=True)
    return out


def _tiny_shape(cfg: GPTConfig) -> dict:
    kw = {"d_model": 32, "n_layers": 1, "n_heads": 2, "max_seq": max(64, min(cfg.max_seq, 128))}
    if cfg.kv_latent:
        kw.update(kv_latent=8, rope_dim=8)
    if cfg.n_kv_heads:
        kw["n_kv_heads"] = 1
    return kw
