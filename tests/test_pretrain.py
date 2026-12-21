"""Tests for lab.pretrain and the chapter-09 options of lab.model: Muon, schedules, experts,
latent attention, the scaling fits, the recall test, CORE's prompts, the GPU loader and plans."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from lab.model.gpt import GPT, GPTConfig, rope_tables
from lab.model.mla import cache_values_per_token
from lab.model.moe import MoE, balance, imbalance
from lab.pretrain import context, core, gpu, scaling, schedule
from lab.pretrain.data import Stream, head_tokens, replay_data
from lab.pretrain.muon import Muon, make_optimizer, matrix_params, newton_schulz
from lab.pretrain.runs import BASE_MODEL, TINY_MODEL, plan
from lab.pretrain.train import pretrain

SMALL = GPTConfig(vocab=64, d_model=32, n_layers=2, n_heads=4, max_seq=32)

# --- Muon ------------------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(64, 32), (32, 64), (3, 16, 48)])
def test_newton_schulz_equalizes_the_singular_values(shape):
    g = torch.randn(*shape) * torch.logspace(-1.5, 0, shape[-1])  # singular values spread 30-fold
    s = torch.linalg.svdvals(newton_schulz(g))
    assert s.shape == torch.linalg.svdvals(g).shape
    assert float(s.min()) > 0.5 and float(s.max()) < 1.3


def test_newton_schulz_keeps_the_directions():
    u, _, vt = torch.linalg.svd(torch.randn(48, 32), full_matrices=False)
    g = u @ torch.diag(torch.linspace(0.1, 10, 32)) @ vt
    o = newton_schulz(g)
    cos = float((o * (u @ vt)).sum() / (o.norm() * (u @ vt).norm()))
    assert cos > 0.95  # close to U V^T


def test_muon_takes_only_the_block_matrices():
    model = GPT(SMALL)
    opt = make_optimizer(model, "muon", 0.02)
    muon = next(o for o in opt.opts if isinstance(o, Muon))
    muon_ids = {id(p) for g in muon.param_groups for p in g["params"]}
    assert muon_ids == {id(p) for p in matrix_params(model)}
    assert id(model.embed.weight) not in muon_ids and id(model.unembed.weight) not in muon_ids
    total = sum(len(g["params"]) for g in opt.param_groups)
    assert total == len(list(model.parameters()))


def test_both_optimizers_lower_the_loss():
    torch.manual_seed(0)
    x = torch.randint(0, 64, (8, 16))
    for kind, lr in (("muon", 0.02), ("adamw", 3e-3)):
        torch.manual_seed(0)
        model = GPT(SMALL)
        opt = make_optimizer(model, kind, lr)
        losses = []
        for _ in range(30):
            logits = model(x[:, :-1]).logits
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 64), x[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        assert losses[-1] < losses[0] - 1.0, kind


# --- schedules -------------------------------------------------------------------------------


def test_schedules():
    assert schedule.wsd(0, 100, 10) == pytest.approx(0.1)
    assert schedule.wsd(50, 100, 10) == 1.0 and schedule.wsd(79, 100, 10) == 1.0
    assert schedule.wsd(99, 100, 10) == pytest.approx(0.05)
    assert schedule.cosine(99, 100, 10) == pytest.approx(0.1, abs=1e-3)
    assert schedule.constant(500, 100, 10) == 1.0


# --- the model's new options ----------------------------------------------------------------


def test_one_expert_is_the_dense_mlp():
    cfg = replace(SMALL, n_experts=1, top_k=1, expert_hidden=SMALL.hidden)
    torch.manual_seed(0)
    moe, dense = GPT(cfg), GPT(SMALL)
    state = dense.state_dict()
    for i, block in enumerate(moe.blocks):
        m = block.mlp
        state.pop(f"blocks.{i}.mlp.gate.weight")
        with torch.no_grad():
            m.gate.copy_(dense.blocks[i].mlp.gate.weight[None])
            m.up.copy_(dense.blocks[i].mlp.up.weight[None])
            m.down.copy_(dense.blocks[i].mlp.down.weight[None])
        state.pop(f"blocks.{i}.mlp.up.weight")
        state.pop(f"blocks.{i}.mlp.down.weight")
    moe.load_state_dict(state, strict=False)
    x = torch.randint(0, 64, (2, 10))
    assert torch.allclose(moe(x).logits, dense(x).logits, atol=1e-5)


def test_balancing_moves_the_bias_against_the_load():
    torch.manual_seed(0)
    model = GPT(replace(SMALL, n_experts=4))
    model(torch.randint(0, 64, (4, 16)))
    m = model.blocks[0].mlp
    assert isinstance(m, MoE) and int(m.load.sum()) == 4 * 16 * 2
    load, before = m.load.clone(), m.bias.clone()
    balance(model, 0.1)
    moved = m.bias - before
    assert torch.all((moved > 0) == (load < load.mean())) and imbalance(model) >= 1.0


def test_latent_attention_caches_less_and_matches_its_cache():
    cfg = replace(SMALL, kv_latent=16, rope_dim=8)
    torch.manual_seed(0)
    model = GPT(cfg)
    x = torch.randint(0, 64, (2, 12))
    full = model(x).logits
    out = model(x[:, :7])
    assert torch.allclose(model(x[:, 7:], cache=out.cache).logits, full[:, 7:], atol=1e-5)
    assert cache_values_per_token(cfg) == 2 * (16 + 8)
    assert cache_values_per_token(SMALL) == 2 * 2 * 32


def test_position_interpolation_divides_the_positions():
    cos1, _ = rope_tables(16, 64, 10_000.0)
    cos4, _ = rope_tables(16, 256, 10_000.0, interp=4.0)
    assert torch.allclose(cos4[::4][:64], cos1, atol=1e-6)


def test_the_fused_kernel_computes_the_same():
    for kw in ({}, {"n_kv_heads": 2}, {"kv_latent": 16}, {"qk_norm": True, "softcap": 10.0}):
        cfg = replace(SMALL, **kw)
        torch.manual_seed(0)
        a = GPT(cfg)
        b = GPT(replace(cfg, sdpa=True))
        b.load_state_dict(a.state_dict())
        x = torch.randint(0, 64, (2, 20))
        assert torch.allclose(a(x).logits, b(x).logits, atol=1e-5), kw


# --- scaling ---------------------------------------------------------------------------------


def test_size_counts_the_matrices_that_multiply_a_token():
    cfg = BASE_MODEL
    assert scaling.size(cfg) == 4 * (4 * 128**2 + 3 * 128 * 352) + 128 * 4096
    moe = replace(cfg, n_experts=8, top_k=2)
    assert scaling.size(moe) == scaling.size(cfg) + 4 * 128 * 8  # plus the routers
    dense_mlp = 4 * 3 * 128 * 352  # eight experts of half the width hold four dense MLPs
    assert scaling.size(moe, active=False) - scaling.size(moe) == 3 * dense_mlp
    assert scaling.total_params(cfg) == GPT(cfg).n_params()


def test_isoflop_valley_and_power_fit():
    pts = [
        scaling.Point(str(n), n, 0, 1e12, 3 + 0.2 * (math.log10(n) - 6) ** 2)
        for n in (1e5, 1e6, 1e7)
    ]
    v = scaling.isoflop_valley(pts, 1e12)
    assert v.n_opt == pytest.approx(1e6, rel=1e-6) and v.loss_opt == pytest.approx(3.0)
    e, k = scaling.power_fit([1e10, 1e12], [1e3, 1e4])
    assert e == pytest.approx(0.5) and k == pytest.approx(0.01)


def test_the_parametric_fit_recovers_a_known_law():
    law = scaling.LawFit(1.7, 400.0, 0.34, 2000.0, 0.28)
    pts = [
        scaling.Point("", n, d, 6 * n * d, law.loss(n, d))
        for n in (1e5, 3e5, 1e6, 3e6)
        for d in (1e6, 1e7, 1e8)
    ]
    fit = scaling.fit_law(pts)
    for n, d in ((2e5, 5e6), (5e6, 3e8)):
        assert fit.loss(n, d) == pytest.approx(law.loss(n, d), rel=0.01)
    n_opt, d_opt = law.optimum(1e18)
    assert 6 * n_opt * d_opt == pytest.approx(1e18)


# --- data and the training loop --------------------------------------------------------------


def test_the_stream_reads_in_order_and_wraps():
    s = Stream(np.arange(18, dtype=np.uint16))
    a, b = s.rows(2, 4), s.rows(2, 4)
    assert a[0].tolist() == [0, 1, 2, 3, 4] and a[1].tolist() == [5, 6, 7, 8, 9]
    assert b[1].tolist() == [0, 1, 2, 3, 4] and s.epochs == 1


def test_the_recorded_runs_replay():
    """The first steps of a recorded run reproduce its log (one thread, as recorded)."""
    from lab.pretrain import train

    if not train.exists("opt-muon-0.02"):
        pytest.skip("not recorded yet")
    rec = train.load("opt-muon-0.02")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _, log, _ = pretrain(rec.run, replay_data(), steps=3)
    finally:
        torch.set_num_threads(threads)
    for mine, theirs in zip(log, rec.log, strict=False):
        assert mine["train_loss"] == pytest.approx(theirs["train_loss"], rel=1e-3)


def test_snapshots_continue_exactly():
    run = plan("tiny")["opt-muon-0.02"].run
    data = replay_data()
    _, full, _ = pretrain(run, data)
    data = replay_data()
    _, first, summary = pretrain(run, data, steps=6, snapshots=(6,))
    data = replay_data()
    _, rest, _ = pretrain(run, data, resume=summary["snapshots"][6])
    assert [r["train_loss"] for r in first + rest] == pytest.approx(
        [r["train_loss"] for r in full], rel=1e-5
    )


def test_the_schedule_still_reaches_the_optimizer_after_loading_its_state():
    # torch replaces the group dicts on load; a stale list would keep the rate of the snapshot
    model = GPT(TINY_MODEL)
    opt = make_optimizer(model, "muon", 0.02)
    opt.load_state_dict(opt.state_dict())
    opt.scale(0.1)
    assert [g["lr"] for o in opt.opts for g in o.param_groups] == pytest.approx([0.002, 0.0003])


def test_every_planned_run_has_a_tiny_twin():
    full, tiny = plan("full"), plan("tiny")
    assert full.keys() == tiny.keys() and len(full) == 55
    assert all(p.start in full for p in full.values() if p.start)


def test_the_head_of_the_stream_is_stored():
    assert len(head_tokens()) == 1 << 19


# --- context ---------------------------------------------------------------------------------


def test_recall_trials_hold_the_fact_once_and_score():
    tokens = head_tokens()[:50_000].tolist()
    ts = context.trials(3, 128, tokens)
    assert all(t.context.count(t.code) == 1 and t.context.endswith("is") for t in ts)
    model = GPT(replace(BASE_MODEL, d_model=32, n_layers=1, n_heads=2))
    r = context.recall(model, tokens, 128, n=3)
    assert r.n == 3 and r.bits > 0 and r.bits_without > 0


# --- CORE ------------------------------------------------------------------------------------


def test_core_prompts_follow_nanochat():
    mc = core.Task("t", "", 1, core.MC, "\nAnswer: ")
    data = [
        {"query": "Q0", "choices": ["a", "b"], "gold": 1},
        {"query": "Q1", "choices": ["c", "d"], "gold": 0},
    ]
    assert core.prompts(mc, data, 0) == [
        "Q1\nAnswer: c\n\nQ0\nAnswer: a",
        "Q1\nAnswer: c\n\nQ0\nAnswer: b",
    ]
    lm = core.Task("t", "", 0, core.LM)
    assert core.prompts(lm, [{"context": " ctx ", "continuation": "go"}], 0) == ["ctx", "ctx go"]
    schema = core.Task("t", "", 0, core.SCHEMA)
    item = {"context_options": ["A x", "B y"], "continuation": "end", "gold": 0}
    assert core.prompts(schema, [item], 0) == ["A x end", "B y end"]
    toks, starts, ends = core.spans(schema, [[1, 2, 9, 9], [3, 9, 9]])
    assert starts == [2, 1] and ends == [4, 3]
    assert core.centered(0.5, 50.0) == 0.0


# --- GPUs ------------------------------------------------------------------------------------


def test_gpu_plans_are_priced_and_capped():
    est = gpu.estimate(gpu.PLANS["main"], "europe-west4")
    assert est["max_usd"] == pytest.approx(67.50 * 2.5)
    worst = sum(gpu.estimate(p, "europe-west4")["max_usd"] for p in gpu.PLANS.values())
    assert worst < 230  # the project's budget: every plan at its time limit still fits
    elsewhere = gpu.estimate(gpu.PLANS["prep"], "europe-west4")["max_usd"] + sum(
        gpu.estimate(gpu.at(gpu.PLANS[p], "nebius"), "nebius", spot=False)["max_usd"]
        for p in ("smoke", "sweep", "main")
    )
    assert round(elsewhere, 2) == 124.05  # the plans on Nebius, as design 09 states
    assert gpu.seconds_for(20.0, gpu.PLANS["main"], "europe-west4") == pytest.approx(
        0.9 * 20 / 67.5 * 3600
    )
    with pytest.raises(KeyError):
        gpu.estimate(gpu.PLANS["main"], "asia-east1")
    two = gpu.on_machine(gpu.PLANS["main"], "a3-highgpu-2g", "europe-west4")
    assert two.hours == 4 * gpu.PLANS["main"].hours  # a quarter of the GPUs, four times as long
    assert gpu.estimate(two, "europe-west4")["max_usd"] == pytest.approx(16.8741 * 10, abs=0.01)
    with pytest.raises(ValueError):
        gpu.on_machine(gpu.PLANS["main"], "g2-standard-8", "europe-west4")
    h200 = gpu.on_machine(gpu.at(gpu.PLANS["main"], "nebius"), "gpu-h200-sxm/8gpu-128vcpu-1600gb",
                          "nebius")  # fmt: skip
    assert h200.hours == gpu.PLANS["main"].hours  # as many GPUs, at least as fast
    assert gpu.estimate(h200, "nebius", spot=False)["usd_per_hour"] == 43.20
    cfg = gpu.gpu_model(20)
    assert cfg.d_model == 1280 and cfg.n_heads == 10


def test_ranks_read_different_rows(tmp_path):
    path = tmp_path / "train_0000.bin"
    np.arange(10 * 9, dtype=np.uint16).tofile(path)
    a, b = gpu.ShardLoader([path], 8, 0, 2), gpu.ShardLoader([path], 8, 1, 2)
    xa, _ = a.batch(2)
    xb, _ = b.batch(2)
    starts = {int(xa[0, 0]), int(xa[1, 0]), int(xb[0, 0]), int(xb[1, 0])}
    assert starts == {0, 9, 18, 27}


def test_muon_scales_an_expert_like_the_dense_mlp():
    """Experts are stored in nn.Linear's layout, so Muon's factor sqrt(max(1, rows / cols)) is
    the same for an expert's matrices as for the dense MLP's of the same shape."""
    cfg = replace(SMALL, n_experts=4, top_k=2)
    m = GPT(cfg).blocks[0].mlp
    assert m.gate.shape[1:] == (cfg.expert_size, cfg.d_model)
    assert m.down.shape[1:] == (cfg.d_model, cfg.expert_size)


def test_contamination_record_counts_every_core_task():
    from lab.pretrain import examples

    total, touched = examples.contamination()
    assert total.startswith("0.22%")
    assert all(half <= hits for hits, half in touched.values())


def test_pretraining_an_open_model_again_is_a_calculation_at_the_lab_price():
    o = gpu.OPEN_WEIGHT
    cost = gpu.pretraining_cost(o["params"], o["tokens"])
    assert cost["flops"] == pytest.approx(8.64e23)
    assert cost["machine_hours"] == pytest.approx(8.64e23 / (8 * 989e12 * 0.4) / 3600)
    assert cost["usd"] == pytest.approx(cost["machine_hours"] * 67.50)


def test_the_published_tokenizer_may_name_only_its_own_class():
    import io
    import pickle

    from lab.pretrain import gpu

    class Evil:
        def __reduce__(self):
            return (print, ("ran",))

    with pytest.raises(pickle.UnpicklingError, match="refused: builtins.print"):
        gpu._TokenizerUnpickler(io.BytesIO(pickle.dumps(Evil()))).load()
