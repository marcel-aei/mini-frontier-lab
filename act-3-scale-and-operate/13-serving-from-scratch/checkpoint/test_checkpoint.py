"""Checkpoint chapter 13: Serving from Scratch.

Goal 1: The paged engine computes what plain generation computes: every request's tokens equal
        greedy generation, batch by batch and continuously, with the prefix cache, and when a
        cache too small for all requests forces preemption and recomputation.
Goal 2: The prefix cache finds exactly the full blocks two prompts share, and an agent's later
        turn finds its whole history but the last, partly filled block.
Goal 3: The simulator schedules exactly as the engine: with the same clock, every request is
        admitted, served and finished at the same step.
Goal 4: The step-time model fitted on the engine's measured steps predicts them: the median
        relative error is below 10 percent, and a step costs a fixed time, a time per prefill
        and a time that grows with the context the decoders read.
Goal 5: The memory calculation holds: the measured cache of the customer's model per sequence
        lies within 15 percent of ``lab.serve.kv.bytes_per_sequence``, and blocks fit more
        than three times as many sequences as a reservation for the longest.
Goal 6: The simulator predicts the engine on the loads x1 and x8, which its step-time model was
        not fitted on: reply tokens per second within 5 percent, the 99th percentile of the
        time to the first token within 25 percent.
Goal 7: Little's law holds in the simulated peak hour: for every class the mean number in flight
        is within 5 percent of the arrival rate times the mean latency.
Goal 8: At the customer's load on one H100 the chat and the batches keep their objective for 99
        percent; the tickets cannot at any load, because more than 1 percent of the recorded ones
        write too many tokens for the bound on an idle GPU. The 99th percentile of the chat's
        first token does not fall by more than 5 percent as the load grows.

Run: ``make checkpoint CHAPTER=13``
"""

import random

import numpy as np
import pytest
import torch

from lab.hardware import roofline, specs
from lab.model.generate import generate
from lab.model.gpt import GPT, GPTConfig
from lab.serve import examples as X
from lab.serve import gpu as G
from lab.serve import kv, sim, traffic
from lab.serve.blocks import BlockAllocator, chain
from lab.serve.engine import ModelExecutor, run
from lab.serve.paged import PagedGPT
from lab.serve.scheduler import Request, Scheduler
from lab.serve.sim import ModelledExecutor
from lab.serve.steptime import StepTime, relative_errors

pytestmark = pytest.mark.checkpoint


def tick():
    t = [0.0]

    def now():
        t[0] += 0.001
        return t[0]

    return now


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(1)
    cfg = GPTConfig(vocab=89, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq=256)
    return GPT(cfg).eval()


def requests(n=10, seed=1, vocab=89, shared=20):
    rng = random.Random(seed)
    head = tuple(rng.randrange(vocab) for _ in range(shared))
    return [Request(f"r{i}", i * 0.002, head + tuple(rng.randrange(vocab) for _ in range(rng.randint(1, 30))),
                    rng.randint(1, 25)) for i in range(n)]  # fmt: skip


@pytest.mark.parametrize("policy,share,blocks", [("static", False, 40), ("continuous", True, 40),
                                                 ("continuous", True, 20)])  # fmt: skip
def test_goal1_engine_equals_generation(model, policy, share, blocks):
    reqs = requests()
    sched = Scheduler(BlockAllocator(blocks, 4, share=share), policy=policy, max_seqs=8)
    trace = run(reqs, sched, ModelExecutor(PagedGPT(model, blocks, 4), clock=tick()))
    for r in reqs:
        assert trace.outputs[r.id] == generate(model, list(r.prompt), r.output_len).tokens
    assert not trace.rejected
    if blocks == 20:
        assert trace.preemptions > 0


def test_goal2_prefix_cache_finds_the_shared_blocks():
    alloc = BlockAllocator(64, 4, share=True)
    a, b = list(range(1, 15)), list(range(1, 11)) + [99, 98, 97]
    blocks = [alloc.allocate() for _ in range(len(a) // 4)]
    for blk, h in zip(blocks, chain(a, 4), strict=True):
        alloc.register(blk, h)
    alloc.release(blocks)
    assert alloc.match(chain(b, 4)) == blocks[:2]  # 10 shared tokens: two full blocks
    conv = traffic.recorded()["agent"][0]
    (p1, r1), (p2, _) = conv.turns[0], conv.turns[1]
    hist = chain(conv.tokens[: p1 + r1].tolist(), 16)
    assert chain(conv.tokens[:p2].tolist(), 16)[: len(hist)] == hist


def test_goal3_simulator_schedules_as_the_engine(model):
    reqs = requests(seed=3)
    step = StepTime(0.001, 0, 0, 0, 0, 0)
    engine = run(reqs, Scheduler(BlockAllocator(20, 4, share=True), max_seqs=6),
                 ModelExecutor(PagedGPT(model, 20, 4), clock=tick()))  # fmt: skip
    simulated = run(
        reqs, Scheduler(BlockAllocator(20, 4, share=True), max_seqs=6), ModelledExecutor(step)
    )

    def key(tr):
        return {
            d.id: (sum(s.at < d.admitted for s in tr.steps), d.output, d.preempted) for d in tr.done
        }

    assert key(engine) == key(simulated)
    assert [s.shape for s in engine.steps] == [s.shape for s in simulated.steps]


def test_goal4_step_time_model_predicts_the_measured_steps():
    rows = X.engine_steps()
    model = X.engine_steptime()
    err = np.abs(relative_errors(model, [s for s, _, _ in rows], [t for _, t, _ in rows]))
    assert np.median(err) < 0.10
    assert model.fixed > 0 and model.per_prefill > 0 and model.per_context + model.per_padded > 0


def test_goal5_memory_calculation_holds():
    qwen = roofline.qwen35_2b()
    rows = [
        c
        for _, _, c in X.qwen_steps()
        if c["kind"] == "decode" and c.get("cache_bytes") and c["batch"] >= 8
    ]
    assert rows
    for c in rows:
        calc = kv.bytes_per_sequence(qwen, c["context"])
        assert abs(c["cache_bytes"] / c["batch"] / calc - 1) < 0.15, c
    lengths = [len(c.tokens) for cs in traffic.recorded().values() for c in cs]
    h100 = specs.ACCELERATORS["H100 80GB"]
    assert kv.concurrent_paged(h100, qwen, lengths) > 3 * kv.max_sequences(h100, qwen, G.MAX_SEQ)


def test_goal6_simulator_predicts_the_engine():
    model, vocab = X.engine_steptime(), X.gpu("engine-steps")["config"]["vocab"]
    for name, scale, _ in G.LOADS[:2]:
        body, engine = X.load(name)
        settings = dict(body["settings"])
        share = settings.pop("share")
        simulated = sim.simulate(
            G.load_requests(scale, vocab),
            model,
            body["pool_blocks"],
            G.BLOCK_SIZE,
            share=share,
            **settings,
        )

        def rate(tr):
            return sum(d.output for d in tr.done) / (
                max(d.finished for d in tr.done) - min(d.arrival for d in tr.done)
            )

        assert abs(rate(simulated) / rate(engine) - 1) < 0.05, name
        ttft = [np.percentile([d.ttft for d in tr.done], 99) for tr in (engine, simulated)]
        assert abs(ttft[1] / ttft[0] - 1) < 0.25, name


def test_goal7_littles_law():
    done = X.run_done("qwen-x8")
    start, end = (h * 3600 for h in X.simulations()["window_hours"])
    grid = np.arange(start, end, 1.0)
    for c in traffic.CLASSES:
        ds = [d for d in done if d.cls == c and start <= d.arrival < end]
        law = len(ds) / (end - start) * np.mean([d.latency for d in ds])
        arr, fin = np.sort([d.arrival for d in ds]), np.sort([d.finished for d in ds])
        measured = (
            np.searchsorted(arr, grid, "right") - np.searchsorted(fin, grid, "right")
        ).mean()
        assert abs(measured / law - 1) < 0.05, c


def test_goal8_objectives_at_the_customers_load():
    rep = X.run_summary("qwen-x1")["reports"]
    for c in ("chat", "batch"):
        assert rep[c]["met"] / rep[c]["n"] >= 0.99, c
    replies = np.array([sum(r for _, r in c.turns) for c in traffic.recorded()["agent"]])
    floor = replies * X.simulations()["models"]["qwen"]["fixed"]
    assert (floor <= X.OBJECTIVES["agent"].task).mean() < 0.99
    runs = X.simulations()["runs"]
    scales = sorted(
        r["scale"] for n, r in runs.items() if n.startswith("qwen-x") and n[6:].isdigit()
    )
    p99 = [runs[f"qwen-x{s}"]["summary"]["reports"]["chat"]["p99"]["ttft"] for s in scales]
    assert all(b >= a * 0.95 for a, b in zip(p99, p99[1:], strict=False))
