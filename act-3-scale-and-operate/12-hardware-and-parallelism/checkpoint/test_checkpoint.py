"""Checkpoint chapter 12: Hardware and Parallelism.

Goal 1: Attention in tiles is exact: the online softmax equals naive attention to rounding, for
        lengths that are and are not multiples of the block, and never holds more than a block
        of scores.
Goal 2: The memory planner predicts what autograd saves, byte for byte, under bf16 autocast, and
        ZeRO's stages divide exactly the states they shard.
Goal 3: The parallel training code computes what one process computes: the ring all-reduce,
        data parallelism with and without overlap, ZeRO-3 sharding and the tensor-parallel MLP,
        on CPU processes.
Goal 4: The roofline is a bound: a decode step of the customer's model is memory-bound at every
        batch and context the lessons use, and the cost per token falls with the batch.
Goal 5: fp8 with scales costs less than the seed: each paired difference to the full-precision
        run is below the smallest difference between two seeds, and the run without scales is
        worse by more than ten times that.
Goal 6: The monitor finds what the logs hold: every checkpoint save of chapter 09's main run, no
        alarm on a healthy small run, and Young and Daly's interval minimizes the overhead.
Goal 7: Every measurement on the H100 stays behind the roofline: copies below the datasheet's
        bandwidth, matrix products below its peak, every decode step slower than its bound; and
        the own kernels win where the bytes say they should.
Goal 8: The profiles say where the time goes: a decode step keeps the GPU busy for less than
        half of its time, and TF32 with ``torch.compile`` more than doubles the MFU of chapter
        09's training step.

Run: ``make checkpoint CHAPTER=12``
"""

import json

import numpy as np
import pytest
import torch

from lab.hardware import checks, flash, memory, monitor, spot
from lab.hardware import examples as X
from lab.hardware import roofline as R
from lab.hardware import specs as S
from lab.model.gpt import GPT, GPTConfig
from lab.pretrain import examples as P

pytestmark = pytest.mark.checkpoint


@pytest.mark.parametrize("n", [1, 64, 100, 257])
def test_goal1_tiled_attention_is_exact(n):
    torch.manual_seed(n)
    q, k, v = (torch.randn(2, 3, n, 32, dtype=torch.float64) for _ in range(3))
    out, _ = flash.tiled_attention(q, k, v, block_q=64, block_k=64)
    assert (out - flash.naive_attention(q, k, v)).abs().max() < 1e-12
    assert flash.io_bytes(1, 16, 4096, 128, "tiled") < flash.io_bytes(1, 16, 4096, 128, "naive") / 5


def test_goal2_planner_counts_what_autograd_saves():
    cfg = GPTConfig(vocab=512, d_model=128, n_layers=2, n_heads=2, max_seq=96, qk_norm=True,
                    softcap=15.0, sdpa=True)  # fmt: skip
    model = GPT(cfg)
    x, y = torch.randint(0, 512, (2, 96)), torch.randint(0, 512, (2, 96))

    def step():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(x).logits
            return torch.nn.functional.cross_entropy(logits.reshape(-1, 512), y.reshape(-1))

    plan = memory.gpt_step(cfg, 2, 96)
    assert memory.saved_bytes(model, step) == pytest.approx(plan.activations + plan.casts, abs=8)
    s3 = memory.zero(plan, 8, 3)
    assert s3.states == pytest.approx(plan.states / 8)


@pytest.mark.parametrize(
    "fn,args",
    [
        (checks.collectives, ()),
        (checks.data_parallel, (True,)),
        (checks.data_parallel, (False,)),
        (checks.sharded, (True,)),
        (checks.tensor_parallel, ()),
    ],
)
def test_goal3_parallel_code_equals_one_process(fn, args):
    if fn in (checks.data_parallel, checks.sharded):
        args = (*args, checks.reference_losses(3, *checks.data()))
    checks.spawn(fn, 2, *args)


def test_goal4_decode_is_memory_bound_and_cost_falls_with_batch():
    q, h100 = R.qwen35_2b(), S.ACCELERATORS["H100 80GB"]
    for context in (0, 512, 4096, 32768):
        for batch in (1, 8, 64, 512, 4096):
            assert R.decode_step(h100, q, batch, context).bound == "memory"
    costs = [R.usd_per_million_tokens(h100, q, 4096, batch=b) for b in (1, 8, 64, 512)]
    assert costs == sorted(costs, reverse=True)


def test_goal5_fp8_costs_less_than_the_seed():
    seeds = [
        P.paired(P.record(f"base-s{a}"), P.record(f"base-s{b}")).diff
        for a, b in ((1, 0), (2, 0), (1, 2))
    ]
    smallest = min(abs(d) for d in seeds)
    for name, base in X.fp8_pairs():
        d = P.paired(X.fp8_record(name), P.record(base)).diff
        if "unscaled" in name:
            assert d > 10 * smallest
        else:
            assert abs(d) < smallest


def test_goal6_monitor_and_checkpoint_interval():
    log = json.loads((X.FIXTURES / "09" / "gpu" / "main-20261213-193630" / "log.json").read_text())[
        "log"
    ]
    slow = [a.step for a in monitor.watch(log) if a.kind == "slow step"]
    saves_every = np.diff(slow)
    assert len(slow) == 8 and all(800 < s < 1000 for s in saves_every)
    healthy = json.loads((X.FIXTURES / "09" / "base-s0.json").read_text())["log"]
    assert monitor.watch(healthy) == []
    c, m = 56.0, 4 * 3600.0
    best = spot.young_daly(c, m)
    assert all(spot.overhead(best, c, m) <= spot.overhead(t, c, m) for t in (best / 2, best * 2))


def test_goal7_the_h100_stays_behind_the_roofline():
    h100, q = S.ACCELERATORS["H100 80GB"], R.qwen35_2b()
    m = X.gpu("roofline")
    assert all(r["bytes_per_s"] < h100.bandwidth for r in m["copy"])
    assert all(r["flops_per_s"] < h100.flops["bf16"] for r in m["matmul"])
    assert all(r["flops_per_s"] < h100.flops["fp8"] for r in m["matmul_fp8"])
    for r in X.gpu("decode")["rows"]:
        if r["path"] == "forward":
            assert r["seconds"] > R.decode_step(h100, q, r["batch"], r["context"]).seconds
    k = X.gpu("kernels")
    for seq in (2048, 4096):
        t = {r["kernel"]: r for r in k["attention"] if r["seq"] == seq}
        assert t["tiled"]["seconds"] < t["naive"]["seconds"]
        assert t["tiled"]["io_bytes"] < t["naive"]["io_bytes"]
    widest = max(r["rows"] * r["d"] for r in k["norm"])
    n = {r["kernel"]: r["seconds"] for r in k["norm"] if r["rows"] * r["d"] == widest}
    assert n["triton"] < n["eager"] / 5


def test_goal8_the_profiles_say_where_the_time_goes():
    p = X.gpu("decode")["profile"]
    assert p["gpu_seconds"] < 0.5 * p["wall_seconds"]
    t = X.gpu("train-profile")
    peak = S.ACCELERATORS["H100 80GB"].flops["bf16"]
    mfu = {s["name"]: monitor.mfu(t["flops_per_token"], t["tokens"], s["seconds"], peak)
           for s in t["settings"]}  # fmt: skip
    assert mfu["fp32"] < mfu["tf32"] < mfu["tf32+compile"]
    assert mfu["tf32+compile"] > 2 * mfu["fp32"]
