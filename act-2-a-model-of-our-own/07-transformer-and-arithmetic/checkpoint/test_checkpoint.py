"""Checkpoint chapter 07: Transformer and Arithmetic.

Goal 1: The memory forecast matches the measurement: for the documents model and for every
        variant the chapter uses (grouped-query attention, tied embeddings, ReLU without a
        norm, biases), parameters, weights, gradients, optimizer state and activations in bytes,
        and the FLOPs of a forward and a training step, equal what PyTorch counts.
Goal 2: The KV cache changes nothing but the cost: generation with and without it gives the same
        tokens and log-probabilities, the cache holds the bytes the formula forecasts, and the
        FLOPs of both ways equal their forecasts.
Goal 3: The documents model learned something the customer's own documents confirm: its held-out
        loss is below the best model without context, with an interval over the windows.
Goal 4: The model solves modular addition: the recorded run is right on at least 99 percent of the
        pairs it never saw, by the lower end of the interval, and every run with weight decay
        generalized while the run without stayed below half.
Goal 5: Patching finds the circuit: the answer travels through attention at the position of ``=``
        and through the MLP neurons of the key frequencies; the MLP at the positions of a and b and
        the other neurons carry nothing, and the logits restricted to the key frequencies keep the
        loss low while removing them destroys it.
Goal 6: The recorded runs are the ones the code trains: their first steps replay.

Run: ``make checkpoint CHAPTER=07``
"""

import pytest
import torch

from lab.core.stats import wilson
from lab.model import examples as ex
from lab.model.count import compare, kv_cache_bytes
from lab.model.generate import generate, generation_flops
from lab.model.gpt import GPTConfig
from lab.model.grokking import GROK_RUNS, train_grok
from lab.model.interp import key_frequencies, patching, restricted_loss
from lab.model.train import LM_RUNS, train_lm

pytestmark = pytest.mark.checkpoint

DOCS = ex.docs_model()[0].cfg
VARIANTS = {
    "documents model": DOCS,
    "grouped-query, tied": GPTConfig(
        vocab=256, d_model=96, n_layers=2, n_heads=6, n_kv_heads=2, max_seq=64, tie_embeddings=True
    ),
    "modular addition": GROK_RUNS["full"].config(),
    "biases": GPTConfig(vocab=100, d_model=64, n_layers=3, n_heads=4, max_seq=32, bias=True),
}


@pytest.mark.parametrize("name", VARIANTS)
def test_the_memory_forecast_matches_the_measurement(name):
    cfg = VARIANTS[name]
    seq = min(cfg.max_seq, 128)
    rows = compare(cfg, batch=2, seq=seq)
    assert [r.name for r in rows] == [
        "parameters",
        "forward FLOPs",
        "training FLOPs",
        "weights bytes",
        "grads bytes",
        "optimizer bytes",
        "activation bytes",
    ]
    for r in rows:
        assert r.measured == r.forecast, (r.name, r.forecast, r.measured)


def test_the_kv_cache_changes_only_the_cost():
    model = ex.docs_model()[0]
    prompt = ex.prompt_ids("Error E-")
    with_cache = generate(model, prompt, 60, cache=True, count_flops=True)
    without = generate(model, prompt, 60, cache=False, count_flops=True)
    assert with_cache.tokens == without.tokens
    assert max(abs(a - b) for a, b in zip(with_cache.logprobs, without.logprobs)) < 1e-4
    assert with_cache.flops == generation_flops(DOCS, len(prompt), 60, cache=True)
    assert without.flops == generation_flops(DOCS, len(prompt), 60, cache=False)
    assert with_cache.flops < without.flops / 5
    with torch.no_grad():
        cache = model(torch.tensor([prompt + with_cache.tokens])).cache
    held = sum(k.nbytes + v.nbytes for k, v in cache)
    assert held == kv_cache_bytes(DOCS, 1, len(prompt) + 60)


def test_the_documents_model_beats_the_model_without_context():
    losses = ex.tile_losses(ex.docs_model()[0]).tolist()
    mean, low, high = ex.bootstrap(losses)
    assert high < ex.unigram_bits()
    assert len(losses) == ex.EVAL_TILES


def test_the_model_solves_modular_addition():
    model, run, _ = ex.grok_model()
    right, n = ex.accuracy(model, run.task, "test")
    assert n == run.task.p**2 - int(run.task.train_frac * run.task.p**2)
    assert wilson(right, n)[0] >= 0.99
    assert ex.accuracy(model, run.task, "train")[0] == ex.accuracy(model, run.task, "train")[1]
    logs = ex.grok_logs()
    for name in ("grokking", "grokking-seed1", "grokking-seed2"):
        assert logs[name][-1]["test_acc"] >= 0.99, name
    assert logs["grokking-no-decay"][-1]["test_acc"] < 0.5
    assert logs["grokking-no-decay"][-1]["train_acc"] == 1.0  # it memorized


def test_patching_finds_the_circuit():
    model, run, _ = ex.grok_model()
    rows = {p.component: p for p in patching(model, run.task)}
    assert rows["attention output at ="].restored >= 0.95
    assert abs(rows["MLP output at a and b"].restored) <= 0.02
    assert rows["neurons of all key frequencies"].restored >= 0.9
    assert abs(rows["all other neurons"].restored) <= 0.1
    keys = key_frequencies(model)
    assert 2 <= len(keys) <= 8
    full = restricted_loss(model, run.task, keys=list(range(1, run.task.p // 2 + 1)))
    assert (
        restricted_loss(model, run.task, keys)
        < 0.1
        < 1.0
        < restricted_loss(model, run.task, keys, keep=False)
    )
    assert full < 0.01


def test_the_recorded_runs_replay():
    rec = ex.docs_model()[1]
    _, log = train_lm(LM_RUNS["full"], steps=2)
    assert [r["train_loss"] for r in log] == pytest.approx(
        [r["train_loss"] for r in rec.log[:2]], rel=1e-3
    )
    _, glog = train_grok(GROK_RUNS["full"], steps=1)
    assert glog[0]["train_loss"] == pytest.approx(
        ex.grok_logs()["grokking"][0]["train_loss"], rel=1e-4
    )
