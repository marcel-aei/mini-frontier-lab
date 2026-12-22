"""Chapter 14: formats, checkpoints, speculative decoding, the GPU run's parts."""

from __future__ import annotations

import json

import pytest
import torch

from lab.infer import checkpoint as K
from lab.infer import gpu as G
from lab.infer import quant as Q
from lab.infer import speculate as S


def _layer(seed: int = 0, rows: int = 32, cols: int = 256, n: int = 2000):
    """A layer and the second moment of correlated inputs to it."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 32, generator=g) @ torch.randn(32, cols, generator=g)
    x += 0.3 * torch.randn(n, cols, generator=g)
    return torch.randn(rows, cols, generator=g), x.T @ x / n


def test_rounding_stays_within_half_a_step_and_groups_confine_an_outlier():
    w, _ = _layer()
    w[0, 3] = 40.0
    for bits in (4, 8):
        for group in (0, 128, 32):
            q, scale = Q.round_groups(w, bits, group)
            assert q.min() >= -(2 ** (bits - 1)) and q.max() <= 2 ** (bits - 1) - 1
            step = scale.repeat_interleave(w.shape[1] // scale.shape[1], 1)
            assert ((Q.dequantize(q, scale) - w).abs() <= 0.5 * step + 1e-5).all()
    errors = [Q.relative_error(w[:1], Q.dequantize(*Q.round_groups(w[:1], 4, g))) for g in (0, 32)]
    assert errors[1] < errors[0]
    with pytest.raises(ValueError):
        Q.round_groups(w, 4, 100)


def test_gptq_trades_weight_error_for_output_error():
    w, h = _layer()
    for group in (0, 128, 64):
        plain = Q.dequantize(*Q.round_groups(w, 4, group))
        better = Q.dequantize(*Q.gptq(w, h, 4, group))
        assert Q.output_error(w, better, h) < 0.5 * Q.output_error(w, plain, h)
        assert Q.relative_error(w, better) > Q.relative_error(w, plain)


def test_pack_is_lossless():
    for bits in (4, 8):
        q, _ = Q.round_groups(_layer()[0], bits, 128)
        words = Q.pack(q, bits)
        assert words.dtype == torch.int32 and words.shape[1] == q.shape[1] * bits // 32
        assert torch.equal(Q.unpack(words, bits, q.shape[1]), q)


def test_fp8_keeps_small_values_that_int8_loses():
    x = torch.tensor([[100.0, 0.3, 0.2, -0.1]])  # one outlier and three small features
    fp8, int8 = Q.input_rounded(x, "fp8"), Q.input_rounded(x, "int8")
    assert (fp8 - x)[0, 1:].abs().max() < 0.02
    assert (int8[0, 1:] == 0).all()


def test_derive_writes_what_the_engine_reads(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    src, base = tmp_path / "src", tmp_path / "base"
    p = "model.language_model.layers.0."
    w = torch.randn(64, 256).to(torch.bfloat16)
    src.mkdir(), base.mkdir()
    save_file({p + "mlp.up_proj.weight": w, p + "linear_attn.in_proj_a.weight": w[:16].clone(),
               "model.visual.x": w.clone()}, src / "m.safetensors")  # fmt: skip
    save_file({"mtp.fc.weight": w.clone()}, base / "m.safetensors")
    (src / "config.json").write_text(json.dumps({"text_config": {"hidden_size": 256}}))
    (src / "tokenizer.json").write_text("{}")
    out = K.derive(src, tmp_path / "out", Q.Scheme("int4", 4, 128), mtp_from=base)
    got = K.tensors(out)
    q = Q.unpack(got[p + "mlp.up_proj.weight_packed"], 4, 256)
    w_hat = Q.dequantize(q, got[p + "mlp.up_proj.weight_scale"])
    assert Q.relative_error(w, w_hat) < 0.12
    assert torch.equal(got[p + "linear_attn.in_proj_a.weight"], w[:16])  # stays in 16 bits
    assert "mtp.fc.weight" in got and not any("visual" in k for k in got)
    config = json.loads((out / "config.json").read_text())
    assert config["quantization_config"]["config_groups"]["group_0"]["weights"]["num_bits"] == 4
    assert (out / "tokenizer.json").exists()


def _chains(seed: int = 0, v: int = 5):
    """A target and a draft that predict the next token from the last one."""
    g = torch.Generator().manual_seed(seed)
    p = torch.softmax(1.5 * torch.randn(v, v, generator=g), -1)
    q = torch.softmax(p.log() + 0.8 * torch.randn(v, v, generator=g), -1)
    return p, (lambda x: p[x].log()), (lambda x: q[x].log())


@pytest.mark.parametrize("kind", ["model", "ngram"])
def test_speculation_keeps_the_models_distribution(kind):
    p, target, small = _chains()
    draft = S.ModelDraft(small) if kind == "model" else S.NgramDraft(2, 1)
    g = torch.Generator().manual_seed(1)
    counts, steps, drafts, accepted, tokens = torch.zeros(5, 5), 0, 0, [0] * 3, 0
    for _ in range(60):
        r = S.decode(target, draft, [0], 150, 3, 1.0, g)
        text = [0, *r.tokens]
        for a, b in zip(text, text[1:], strict=False):
            counts[a, b] += 1
        steps, drafts, tokens = steps + r.steps, drafts + r.drafts, tokens + len(r.tokens)
        accepted = [a + b for a, b in zip(accepted, r.accepted, strict=True)]
    assert (counts / counts.sum(1, keepdim=True) - p).abs().max() < 0.05
    if kind == "model":
        rates = S.conditional(accepted, drafts)
        assert S.expected_tokens(rates, 3) == pytest.approx(tokens / steps, rel=0.03)


def test_greedy_speculation_writes_what_plain_decoding_writes():
    _, target, small = _chains(3)
    plain = S.decode(target, None, [0], 40, 0, 0.0)
    fast = S.decode(target, S.ModelDraft(small), [0], 40, 3, 0.0)
    assert fast.tokens == plain.tokens and plain.steps == 40 and fast.steps < 40


def test_expected_tokens():
    assert S.expected_tokens(0.5, 3) == 1.875
    assert S.expected_tokens([0.8, 0.5], 2) == pytest.approx(2.2)
    assert S.speedup(0.0, 2, lambda n: 1.0) == 1.0
    with pytest.raises(ValueError):
        S.expected_tokens([0.5], 2)


def test_the_gpu_plan_knows_an_engine_for_every_part():
    full, small = G.parts("NVIDIA H100 80GB HBM3"), G.parts("NVIDIA L40S")
    assert len(small) < len(full) and not any(p.startswith("eval") for p in small)
    engines = [p for p in full if p not in ("environment", "quantize")]
    configs = {p: G.config(p, "/m") for p in engines}
    assert configs["speed-bf16-eager"].eager and configs["speed-bf16-eager"].model == "/m/bf16"
    assert configs["speed-fp8"].quantization and configs["speed-fp8"].model == "/m/bf16"
    assert configs["eval-int4-gptq"].model == "/m/int4-gptq"
    assert configs["load-int4-128"].model == "/m/int4"
    assert configs["draft-mtp-2"].draft["num_speculative_tokens"] == 2
    assert configs["chunk-512"].max_batched_tokens == 512
    assert {c.model.removeprefix("/m/") for c in configs.values()} == set(G.FORMATS) - {"fp8"}


def test_ie_bench_may_run_on_the_l40s():
    from lab.pretrain.gpu import estimate, on_machine

    for machine, price in (
        ("gpu-l40s-a/1gpu-8vcpu-32gb", 1.55),
        ("gpu-l40s-d/1gpu-16vcpu-96gb", 1.82),
    ):
        plan = on_machine(G.PLANS["ie-bench"], machine)
        assert plan.hours == G.PLANS["ie-bench"].hours
        assert estimate(plan)["usd_per_hour"] == price


def _split(n: int = 20, transfer: float = 0.0):
    from lab.infer.disagg import run_split
    from lab.serve.blocks import BlockAllocator
    from lab.serve.scheduler import Request, Scheduler
    from lab.serve.steptime import StepTime

    model = StepTime(0.010, 1e-5, 0.0, 0.0, 0.0, 0.0)
    reqs = [Request(f"r{i}", 0.05 * i, tuple(range(100 * i, 100 * i + 500)), 20) for i in range(n)]
    reqs.append(Request("turn2", 0.0, tuple(range(600)), 5, after="r0", gap=0.5))

    def pool():
        return Scheduler(BlockAllocator(4000, 16, share=False))

    return (model, reqs, *run_split(reqs, model, pool(), pool(), lambda tokens: transfer))


def test_split_pools_serve_every_request_and_decode_without_interruption():
    model, reqs, trace, first, second = _split()
    done = {d.id: d for d in trace.done}
    assert set(done) == {r.id for r in reqs}
    assert all(d.output == len_ for d, len_ in ((done[r.id], r.output_len) for r in reqs))
    # no prefill ever shares a step with a decoder: every token takes one step of 10 ms; the
    # first may also wait for the step that runs when the cache arrives
    assert max(d.tpot for d in trace.done) < 0.010 * (20 + 1) / 19
    assert done["turn2"].arrival == pytest.approx(done["r0"].finished + 0.5)
    assert sum(s.shape.prefill_tokens for s in second.steps) == 0
    late = {d.id: d for d in _split(transfer=0.2)[2].done}
    assert late["r0"].first == done["r0"].first
    assert late["r0"].finished == pytest.approx(done["r0"].finished + 0.2)


def test_count_draft_backs_off_and_pools():
    from lab.infer.speculate import CountDraft, Counts, pooled

    draft = CountDraft([0, 1, 2, 0, 1, 2, 0, 1, 3], vocab=5, order=2)
    q = draft.predict([0, 1], temperature=1.0)
    assert torch.allclose(q, torch.tensor([0, 0, 2 / 3, 1 / 3, 0]))
    # (4, 0) was never seen, so the draft falls back to what follows 0 alone
    assert draft.predict([4, 0], temperature=1.0)[1] == 1
    assert [t for t, _ in draft([0, 1], 3, 0.0)] == [2, 0, 1]
    both = pooled([Counts(tokens=[1] * 6, steps=2), Counts(tokens=[1] * 2, steps=2)])
    assert both.tokens_per_step == 2


def test_step_needed_is_the_longest_step_that_keeps_the_tickets():
    from lab.infer.examples import step_needed, ticket_seconds

    step = step_needed(first=0.041, quantile=1.0)
    assert ticket_seconds(step, 0.041).max() == pytest.approx(10.0)
    assert (ticket_seconds(step * 1.01, 0.041) > 10.0).sum() >= 1


def test_recorded_speed_runs_read_as_steps_and_tickets():
    from lab.infer import examples as X

    for card in ("h100", "l40s"):
        steps = X.steps("bf16", card)
        assert set(steps) == {(b, c) for b in G.BATCHES for c in G.CONTEXTS}
        assert X.steps("bf16-eager", card)[1, 512] > 3 * steps[1, 512]
        assert len(X.ticket_times("bf16", card)) == 64
        assert set(X.prefills("bf16", card)) == set(G.PREFILLS)
    errors = X.layer_errors()["int4 gptq, groups of 128"]
    assert len(errors["weight"]) == len(errors["output"]) == 150
