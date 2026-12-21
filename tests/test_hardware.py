"""Chapter 12: the roofline, attention in tiles, the memory planner, and the parallel code on
CPU processes (gloo), each checked against one process doing the same work."""

from __future__ import annotations

import os

import pytest
import torch

from lab.hardware import checks, flash, kernels, memory, roofline, specs
from lab.hardware import collectives as C
from lab.model.gpt import GPT, GPTConfig

CFG = GPTConfig(vocab=64, d_model=32, n_layers=2, n_heads=2, max_seq=16)


# --- roofline ------------------------------------------------------------------------------------


def test_ridge_points_and_decode_is_memory_bound():
    h100 = specs.ACCELERATORS["H100 80GB"]
    assert 290 < h100.ridge() < 300
    shape = roofline.qwen35_2b()
    assert 1.85e9 < shape.matmul_params < 1.9e9
    for batch in (1, 32, 256):
        assert roofline.decode_step(h100, shape, batch, 4096).bound == "memory"
    # large square matrix multiplications are compute-bound, a matrix-vector product is not
    assert roofline.matmul_intensity(8192, 8192, 8192) > h100.ridge()
    assert roofline.matmul_intensity(1, 8192, 8192) < 1.01


def test_cost_per_token_falls_with_the_batch():
    h100 = specs.ACCELERATORS["H100 80GB"]
    shape = roofline.qwen35_2b()
    one = roofline.usd_per_million_tokens(h100, shape, 4096, batch=1)
    full = roofline.usd_per_million_tokens(h100, shape, 4096)
    assert one > 10 * full > 0
    assert roofline.usd_per_million_tokens(specs.ACCELERATORS["B200"], shape, 4096) is None


# --- attention in tiles --------------------------------------------------------------------------


@pytest.mark.parametrize("n", [1, 63, 64, 130])
def test_tiled_attention_equals_naive(n):
    torch.manual_seed(n)
    q, k, v = (torch.randn(2, 3, n, 16, dtype=torch.float64) for _ in range(3))
    out, lse = flash.tiled_attention(q, k, v, block_q=32, block_k=16)
    assert torch.allclose(out, flash.naive_attention(q, k, v), atol=1e-12)
    s = (q @ k.transpose(-1, -2)) / 4.0
    s = s.masked_fill(torch.ones(n, n, dtype=torch.bool).triu(1), float("-inf"))
    assert torch.allclose(lse.double(), torch.logsumexp(s, -1), atol=1e-6)


def test_tiling_saves_the_score_traffic():
    naive = flash.io_bytes(1, 16, 8192, 128, "naive")
    tiled = flash.io_bytes(1, 16, 8192, 128, "tiled")
    assert naive > 5 * tiled


@pytest.mark.skipif(
    os.environ.get("TRITON_INTERPRET") != "1", reason="Triton interpreter not enabled"
)
def test_triton_kernels_in_the_interpreter():
    if not kernels.available():  # asked here, not at import, so that stubs fail one test only
        pytest.skip("Triton is not installed")
    torch.manual_seed(0)
    x, w = torch.randn(5, 100), torch.randn(100)
    assert torch.allclose(kernels.rmsnorm(x, w), kernels.rmsnorm_eager(x, w), atol=1e-5)
    q, k, v = (torch.randn(1, 2, 70, 16) for _ in range(3))
    out, _ = kernels.flash_forward(q, k, v, block_m=16, block_n=16)
    assert torch.allclose(out, flash.naive_attention(q, k, v), atol=1e-5)


# --- memory planner ------------------------------------------------------------------------------


def test_planner_counts_what_autograd_saves_under_autocast():
    cfg = GPTConfig(vocab=1024, d_model=256, n_layers=2, n_heads=2, max_seq=128, qk_norm=True,
                    softcap=15.0, sdpa=True)  # fmt: skip
    model = GPT(cfg)
    x, y = torch.randint(0, 1024, (3, 64)), torch.randint(0, 1024, (3, 64))

    def step():
        with torch.autocast("cpu", dtype=torch.bfloat16):
            logits = model(x).logits
            return torch.nn.functional.cross_entropy(logits.reshape(-1, 1024), y.reshape(-1))

    measured = memory.saved_bytes(model, step)
    plan = memory.gpt_step(cfg, 3, 64)
    assert measured == pytest.approx(plan.activations + plan.casts, abs=8)


def test_zero_stages_divide_the_states():
    plan = memory.gpt_step(CFG, 4, 16, optimizer="adamw")
    s1, s2, s3 = (memory.zero(plan, 8, s) for s in (1, 2, 3))
    assert s1.optimizer == plan.optimizer / 8 and s1.grads == plan.grads
    assert s2.grads == plan.grads / 8 and s2.weights == plan.weights
    assert s3.weights == plan.weights / 8
    full = memory.finetune(2e9, "full", 4096, 0.0)
    lora = memory.finetune(2e9, "lora", 4096, 0.0)
    assert full.states / 2e9 == 16 and lora.states < full.states / 6


# --- collectives and parallel training on CPU processes ------------------------------------------


@pytest.mark.parametrize("world", [2, 3])
def test_ring_collectives(world):
    checks.spawn(checks.collectives, world)


def test_cost_model_fit_recovers_alpha_and_beta():
    rows = [{"bytes": b, "world": p, "seconds": C.ring_seconds(b, p, 2e-5, 1e11)}
            for b in (1e3, 1e5, 1e7, 1e9) for p in (2, 4, 8)]  # fmt: skip
    cost = C.fit_cost(rows)
    assert cost.alpha == pytest.approx(2e-5, rel=1e-6) and cost.beta == pytest.approx(
        1e11, rel=1e-6
    )


@pytest.mark.parametrize("overlap", [True, False])
def test_data_parallel_equals_one_process(overlap):
    checks.spawn(checks.data_parallel, 2, overlap, checks.reference_losses(3, *checks.data()))


@pytest.mark.parametrize("ring", [True, False])
def test_sharded_equals_one_process(ring):
    checks.spawn(checks.sharded, 2, ring, checks.reference_losses(3, *checks.data()))


def test_tensor_parallel_mlp_equals_the_whole():
    checks.spawn(checks.tensor_parallel, 2)


def test_pipeline_bubble():
    from lab.hardware.tensor import bubble

    assert bubble(4, 1) == pytest.approx(0.75)
    assert bubble(4, 32) < 0.1


def test_monitor_raises_each_alarm_once_and_skips_evaluation_steps():
    from lab.hardware import monitor as M

    rows, t = [], 0.0
    for step in range(1, 301):
        t += 30.0 if step == 201 else 1.0 + 0.01 * (step % 3)  # 201 carries the eval of 200
        row = {"step": step, "train_loss": 3.0 + 0.01 * (step % 5), "grad_norm": 1.0, "seconds": t}
        if step == 200:
            row["val_bpb"] = 1.0
        if step == 250:
            t += 20.0
            row["seconds"] = t
        if step == 260:
            row["train_loss"] = 9.0
        if step == 270:
            row["grad_norm"] = 50.0
        rows.append(row)
    kinds = {(a.step, a.kind) for a in M.watch(rows)}
    assert kinds == {(250, "slow step"), (260, "loss spike"), (270, "gradient-norm spike")}
    rows[280]["train_loss"] = float("nan")
    assert M.watch(rows)[-1].kind == "loss not finite"
