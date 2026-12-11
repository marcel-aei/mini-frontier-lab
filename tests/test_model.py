"""Tests for lab.model: the GPT, its arithmetic, formats, generation, training and the readout."""

from __future__ import annotations

import math

import pytest
import torch

from lab.model.count import (
    activation_bytes,
    compare,
    kv_cache_bytes,
    matmul_params,
    param_count,
)
from lab.model.data import Corpus, ModularAddition, decode, encode
from lab.model.formats import FORMATS, quantized, relative_error, round_trip, running_sum
from lab.model.generate import filter_logits, generate, generation_flops, token_logprobs
from lab.model.gpt import GPT, GPTConfig, apply_rope, rope_tables
from lab.model.grokking import GROK_RUNS, grok_step, train_grok
from lab.model.interp import (
    excluded_loss,
    fourier_basis,
    frequency_norms,
    neuron_frequencies,
    patch_hook,
    restricted_loss,
)
from lab.model.sizing import CANDIDATES, finetune_gib, max_sequences, serving_gib
from lab.model.train import LM_RUNS, load_run, lr_at, train_lm

SMALL = GPTConfig(vocab=64, d_model=32, n_layers=2, n_heads=4, max_seq=24)
CONFIGS = [
    SMALL,
    GPTConfig(
        vocab=50, d_model=48, n_layers=1, n_heads=6, n_kv_heads=2, max_seq=20, tie_embeddings=True
    ),
    GPTConfig(
        vocab=30,
        d_model=32,
        n_layers=2,
        n_heads=2,
        max_seq=8,
        norm="none",
        mlp="relu",
        pos="learned",
    ),
    GPTConfig(vocab=40, d_model=24, n_layers=3, n_heads=3, max_seq=16, bias=True, d_ff=40),
]


def model(cfg: GPTConfig = SMALL, seed: int = 0) -> GPT:
    torch.manual_seed(seed)
    return GPT(cfg).eval()


# --- the GPT --------------------------------------------------------------------------------


def test_the_model_is_causal():
    m = model()
    x = torch.randint(0, 64, (2, 12))
    y = x.clone()
    y[:, 8:] = (y[:, 8:] + 1) % 64
    with torch.no_grad():
        a, b = m(x).logits, m(y).logits
    assert torch.allclose(a[:, :8], b[:, :8], atol=1e-6)
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_rope_scores_depend_only_on_the_distance():
    cos, sin = rope_tables(16, 64, 10_000.0)
    q, k = torch.randn(1, 1, 1, 16), torch.randn(1, 1, 1, 16)

    def score(i, j):
        qi = apply_rope(q, cos[i : i + 1], sin[i : i + 1])
        kj = apply_rope(k, cos[j : j + 1], sin[j : j + 1])
        return (qi * kj).sum().item()

    assert score(5, 2) == pytest.approx(score(40, 37), rel=1e-4)
    assert score(5, 2) != pytest.approx(score(5, 4), rel=1e-3)


@pytest.mark.parametrize("cfg", CONFIGS, ids=range(len(CONFIGS)))
def test_the_cache_gives_the_same_logits(cfg):
    m = model(cfg)
    x = torch.randint(0, cfg.vocab, (2, cfg.max_seq))
    with torch.no_grad():
        full = m(x).logits
        first = m(x[:, :5])
        rest = m(x[:, 5:], cache=first.cache)
    assert torch.allclose(full[:, 5:], rest.logits, atol=1e-5)
    with pytest.raises(ValueError):
        m(torch.zeros(1, cfg.max_seq + 1, dtype=torch.long))


def test_hooks_read_and_replace():
    m = model()
    x = torch.randint(0, 64, (1, 6))
    seen = {}
    with torch.no_grad():
        m(x, hooks={"block1.attn_pattern": lambda t: seen.setdefault("p", t)})
        zero = m(
            x,
            hooks={
                f"block{i}.{n}": torch.zeros_like for i in range(2) for n in ("attn_out", "mlp_out")
            },
        )
        direct = m.unembed(m.norm(m.embed(x)))
    assert seen["p"].shape == (1, 4, 6, 6)
    assert torch.allclose(seen["p"].sum(-1), torch.ones(1, 4, 6))
    assert torch.allclose(zero.logits, direct, atol=1e-6)


# --- the arithmetic -------------------------------------------------------------------------


@pytest.mark.parametrize("cfg", CONFIGS, ids=range(len(CONFIGS)))
def test_every_forecast_matches_its_measurement(cfg):
    rows = compare(cfg, batch=3, seq=cfg.max_seq - 1)
    assert {r.name: r.forecast for r in rows} == {r.name: r.measured for r in rows}


def test_the_counts_follow_the_textbook_rules():
    cfg = GPTConfig(vocab=256, d_model=512, n_layers=8, n_heads=8, max_seq=1024, mlp="relu")
    assert matmul_params(cfg) == 8 * 12 * 512**2 + 512 * 256  # 12 d^2 per layer
    assert param_count(cfg) == matmul_params(cfg) + (2 * 8 + 1) * 512 + 256 * 512
    gqa = GPTConfig(vocab=256, d_model=512, n_layers=8, n_heads=8, n_kv_heads=2, max_seq=1024)
    mha = GPTConfig(**{**gqa.to_dict(), "n_kv_heads": 0})
    assert kv_cache_bytes(gqa, 1, 1000) * 4 == kv_cache_bytes(mha, 1, 1000)
    assert param_count(mha) - param_count(gqa) == 8 * 2 * 512 * (512 - 128)  # k and v smaller
    assert activation_bytes(gqa, 2, 64) == activation_bytes(mha, 2, 64)  # repeated before use
    # activations grow with seq^2 through the pattern; double the sequence, more than double
    assert activation_bytes(cfg, 1, 2048) > 2 * activation_bytes(cfg, 1, 1024)


def test_sizing_of_the_candidates():
    small, large = CANDIDATES
    assert large.kv_bytes_per_token() == 2 * 8 * 4 * 256 * 2  # 32 KiB per token
    assert small.kv_bytes_per_token() == 2 * 6 * 2 * 256 * 2
    assert finetune_gib(large, "full") == pytest.approx(large.params * 16 / 2**30)
    assert finetune_gib(large, "qlora") < finetune_gib(large, "lora") < finetune_gib(large, "full")
    serve = serving_gib(large, context=12_000, sequences=1)
    assert serve["weights"] == pytest.approx(large.params * 2 / 2**30)
    n = max_sequences(large, 12_000, 24)
    assert (
        serving_gib(large, 12_000, n)["total"]
        <= 24 * 0.9
        < serving_gib(large, 12_000, n + 1)["total"]
    )


# --- formats --------------------------------------------------------------------------------


def test_format_properties():
    assert FORMATS["bf16"].eps == 2**-7 and FORMATS["fp16"].eps == 2**-10
    assert FORMATS["fp16"].max == 65504 and FORMATS["fp8 e4m3"].max == 448
    assert FORMATS["bf16"].max > 1e38  # the range of fp32
    assert torch.isinf(torch.tensor(70_000.0).half())
    x = torch.randn(64, 64)
    assert torch.equal(round_trip(x, "fp32"), x)
    errors = [relative_error(x, f) for f in ("bf16", "int8", "fp8 e4m3", "int4")]
    assert errors == sorted(errors)  # int8 with a scale per row beats fp8's three mantissa bits
    assert relative_error(x, "int4", 16) < relative_error(x, "int4")  # groups help


def test_a_narrow_accumulator_stops_growing():
    values = torch.full((4000,), 0.01)
    assert running_sum(values, torch.float32) == pytest.approx(40.0, rel=1e-3)
    assert running_sum(values, torch.bfloat16) < 10  # 0.01 is below half a step of the sum


def test_quantized_copy_leaves_the_original():
    m = model()
    before = m.embed.weight.clone()
    q = quantized(m, "int4")
    assert torch.equal(m.embed.weight, before)
    assert not torch.equal(q.embed.weight, before)
    assert torch.equal(q.norm.weight, m.norm.weight)


# --- generation -----------------------------------------------------------------------------


def test_filters():
    logits = torch.tensor([3.0, 2.0, 1.0, 0.0])
    assert torch.isinf(filter_logits(logits, top_k=2)[2:]).all()
    kept = filter_logits(logits, top_p=0.7)  # p = .64 .24 .09 .03: the second crosses 0.7
    assert torch.isfinite(kept[:2]).all() and torch.isinf(kept[2:]).all()
    assert filter_logits(logits, temperature=2.0)[0] == 1.5


@pytest.mark.parametrize("cache", [True, False])
def test_generation_flops_and_logprobs(cache):
    m = model()
    g = generate(m, [1, 2, 3, 4], 10, cache=cache, count_flops=True)
    assert g.flops == generation_flops(SMALL, 4, 10, cache)
    lp = token_logprobs(m, [1, 2, 3, 4, *g.tokens])[-10:]
    assert torch.allclose(lp, torch.tensor(g.logprobs), atol=1e-5)
    sampled = generate(m, [1, 2], 8, temperature=1.0, top_k=5, seed=1)
    assert sampled.tokens == generate(m, [1, 2], 8, temperature=1.0, top_k=5, seed=1).tokens


# --- data and training ----------------------------------------------------------------------


def test_data():
    assert decode(encode("Error E-656 · Fan")) == "Error E-656 · Fan"
    task = ModularAddition(p=13, train_frac=0.3)
    train, test = task.split()
    assert len(train) == int(0.3 * 169) and len(set(train.tolist()) & set(test.tolist())) == 0
    x, y = task.all_pairs()
    assert ((x[:, 0] + x[:, 1]) % 13 == y).all() and (x[:, 2] == 13).all()
    corpus = Corpus.make(1)
    assert decode(corpus.held_out[:40]).startswith("Aurel")  # the customer's own manuals


def test_schedule():
    assert lr_at(0, 100, 1.0, 10) == pytest.approx(0.1)
    assert lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert lr_at(100, 100, 1.0, 10) == pytest.approx(0.1)


def test_training_lowers_the_loss():
    _, log = train_lm(LM_RUNS["tiny"])
    assert log[-1]["held_out_loss"] < log[0]["held_out_loss"]
    _, glog = train_grok(GROK_RUNS["tiny"], steps=100)
    assert glog[-1]["train_loss"] < glog[0]["train_loss"]


def test_the_recorded_runs_replay():
    """The code still trains what was recorded: the first steps reproduce the logs. The runs
    used one thread on one CPU. Another thread count or another CPU's vector kernels add sums
    in another order; the first step agrees to rounding, but over 100 steps of a memorizing
    model the difference grows to a few tenths of a percent (0.4 percent between this machine
    and the CI runner). A change to the model or the training loop moves it far more."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rec = load_run("docs-gpt")
        _, log = train_lm(LM_RUNS["full"], steps=3)
        for mine, theirs in zip(log, rec.log):
            assert mine["train_loss"] == pytest.approx(theirs["train_loss"], rel=1e-3)
        rec = load_run("grokking")
        _, log = train_grok(GROK_RUNS["full"], steps=100)
    finally:
        torch.set_num_threads(threads)
    for mine, theirs, rel in zip(log, rec.log[:2], (1e-4, 1e-2)):
        assert mine["step"] == theirs["step"]
        assert mine["train_loss"] == pytest.approx(theirs["train_loss"], rel=rel)


# --- the readout ----------------------------------------------------------------------------


def test_fourier_basis_and_norms():
    basis = fourier_basis(11)
    assert torch.allclose(basis @ basis.T, torch.eye(11), atol=1e-5)
    a = torch.arange(11, dtype=torch.float32)
    w = torch.stack([torch.cos(2 * math.pi * 3 * a / 11), torch.sin(2 * math.pi * 3 * a / 11)], 1)
    norms = frequency_norms(w, basis)
    assert norms.argmax() == 3
    assert norms[3].item() ** 2 == pytest.approx((w**2).sum().item(), rel=1e-4)


def test_patching_everything_restores_everything():
    m = model(CONFIGS[2])
    x, y = torch.randint(0, 29, (4, 3)), torch.randint(0, 29, (4, 3))
    store = {}
    with torch.no_grad():
        m(x, hooks={"block1.resid_post": lambda t: store.setdefault("c", t.clone())})
        patched = m(y, hooks={"block1.resid_post": patch_hook(store["c"])}).logits
        clean = m(x).logits
    assert torch.allclose(patched, clean, atol=1e-6)


def test_readout_on_a_tiny_run():
    run = GROK_RUNS["tiny"]
    m, log = train_grok(run, steps=50)
    freqs = neuron_frequencies(m, run.task, share=0.0)  # dead neurons have no frequency: 0
    assert freqs.shape == (run.d_ff,) and freqs.max() <= run.task.p // 2 and (freqs >= 1).any()
    # removing nothing leaves the model's own loss on the training pairs
    assert excluded_loss(m, run.task, []) == pytest.approx(log[-1]["train_loss"], rel=1e-3)
    # keeping no frequency leaves only the bias correction: each answer's average logit
    x, y = run.task.all_pairs()
    with torch.no_grad():
        mean = m(x).logits[:, -1, : run.task.p].double().mean(0, keepdim=True)
    expected = torch.nn.functional.cross_entropy(mean.expand(len(y), -1), y).item()
    assert restricted_loss(m, run.task, []) == pytest.approx(expected, rel=1e-6)
    assert grok_step(log, key="train_acc", threshold=2.0) is None
