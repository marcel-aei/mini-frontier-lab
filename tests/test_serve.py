"""Chapter 13: the block allocator, the scheduler, the paged engine against plain generation, the
simulator, and the traffic generator."""

from __future__ import annotations

import random

import pytest
import torch

from lab.model.generate import generate
from lab.model.gpt import GPT, GPTConfig
from lab.serve import engine, slo, traffic
from lab.serve.blocks import BlockAllocator, chain
from lab.serve.engine import ModelExecutor, StepShape, Trace, run
from lab.serve.paged import PagedGPT
from lab.serve.scheduler import Request, Scheduler
from lab.serve.sim import ModelledExecutor, simulate
from lab.serve.steptime import StepTime, fit


def tick():
    """A clock that advances one millisecond per reading: runs are deterministic."""
    t = [0.0]

    def now():
        t[0] += 0.001
        return t[0]

    return now


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = GPTConfig(vocab=97, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq=256,
                    qk_norm=True, softcap=15.0)  # fmt: skip
    return GPT(cfg).eval()


def random_requests(n=12, seed=0, vocab=97):
    rng = random.Random(seed)
    return [Request(f"r{i}", rng.random() * 0.01,
                    tuple(rng.randrange(vocab) for _ in range(rng.randint(3, 40))),
                    rng.randint(1, 20)) for i in range(n)]  # fmt: skip


def test_chain_depends_on_the_prefix():
    a = chain([1, 2, 3, 4, 5, 6, 7, 8], 4)
    b = chain([9, 2, 3, 4, 5, 6, 7, 8], 4)
    assert len(a) == 2 and a[0] != b[0] and a[1] != b[1]  # same second block, other prefix
    assert chain([1, 2, 3], 4) == []


def test_allocator_shares_and_evicts():
    alloc = BlockAllocator(3, 2, share=True)
    h = chain([1, 2, 3, 4], 2)
    blocks = [alloc.allocate(), alloc.allocate()]
    for b, x in zip(blocks, h, strict=True):
        alloc.register(b, x)
    assert alloc.match(h) == blocks and alloc.ref[blocks[0]] == 2
    alloc.release(blocks)
    alloc.release(blocks)
    assert alloc.available == 3 and alloc.used == 0
    assert alloc.match(h) == blocks  # still cached
    alloc.release(blocks)
    taken = [alloc.allocate() for _ in range(3)]  # the free block first, then evictions
    assert None not in taken and alloc.evictions == 2 and alloc.match(h) == []


@pytest.mark.parametrize("policy", ["static", "continuous"])
@pytest.mark.parametrize("share", [False, True])
def test_engine_equals_generate(model, policy, share):
    reqs = random_requests()
    alloc = BlockAllocator(30, 4, share=share)
    sched = Scheduler(alloc, policy=policy, max_seqs=5, max_tokens=64)
    trace = run(reqs, sched, ModelExecutor(PagedGPT(model, 30, 4), clock=tick()))
    assert len(trace.done) == len(reqs) and not trace.rejected
    for r in reqs:
        assert trace.outputs[r.id] == generate(model, list(r.prompt), r.output_len).tokens
    assert alloc.used == 0


def test_decode_groups_change_nothing(model, monkeypatch):
    reqs = random_requests(seed=5)
    outs = []
    for slots in (2**18, 1):  # few padded groups, or one per sequence
        monkeypatch.setattr(engine, "GROUP_SLOTS", slots)
        sched = Scheduler(BlockAllocator(40, 4), max_seqs=8)
        outs.append(run(reqs, sched, ModelExecutor(PagedGPT(model, 40, 4), clock=tick())).outputs)
    assert outs[0] == outs[1]
    for r in reqs:
        assert outs[1][r.id] == generate(model, list(r.prompt), r.output_len).tokens


def test_decode_groups_pad_to_buckets():
    groups = engine.decode_groups([100, 300, 3000, 3100, 5000])
    assert [(len(m), b, w) for m, b, w in groups] == [
        (1, 1, 256),
        (1, 1, 512),
        (2, 2, 4352),
        (1, 1, 6656),
    ]
    big = engine.decode_groups([1000] * 300)
    assert sum(len(m) for m, _, _ in big) == 300 and all(
        b * w <= engine.GROUP_SLOTS for _, b, w in big
    )


def test_preemption_recomputes_the_same_tokens(model):
    reqs = [Request(f"r{i}", 0.0, tuple(range(i, i + 20)), 30) for i in range(4)]
    alloc = BlockAllocator(20, 4)  # 80 slots for four sequences of 50 tokens
    trace = run(reqs, Scheduler(alloc), ModelExecutor(PagedGPT(model, 20, 4), clock=tick()))
    assert trace.preemptions > 0
    for r in reqs:
        assert trace.outputs[r.id] == generate(model, list(r.prompt), r.output_len).tokens


def test_prefix_cache_skips_shared_blocks(model):
    shared = tuple(range(1, 33))
    reqs = [Request(f"r{i}", float(i), shared + (40 + i, 41 + i), 3) for i in range(3)]
    alloc = BlockAllocator(40, 4, share=True)
    trace = run(reqs, Scheduler(alloc), ModelExecutor(PagedGPT(model, 40, 4), clock=tick()))
    cached = {d.id: d.cached for d in trace.done}
    assert cached == {"r0": 0, "r1": 32, "r2": 32}
    for r in reqs:
        assert trace.outputs[r.id] == generate(model, list(r.prompt), r.output_len).tokens


def test_chunked_prefill_keeps_the_budget(model):
    reqs = [Request("long", 0.0, tuple(range(1, 90)), 4), Request("short", 0.0, (5, 6, 7), 6)]
    sched = Scheduler(BlockAllocator(40, 4), max_tokens=32, chunk=True)
    trace = run(reqs, sched, ModelExecutor(PagedGPT(model, 40, 4), clock=tick()))
    assert max(s.shape.tokens for s in trace.steps) <= 32
    for r in reqs:
        assert trace.outputs[r.id] == generate(model, list(r.prompt), r.output_len).tokens


def test_follower_arrives_after_its_predecessor():
    a = Request("a", 1.0, (1, 2, 3), 2, task="t")
    b = Request("b", 0.0, (1, 2, 3, 4, 5, 6), 2, task="t", after="a", gap=0.5)
    model = StepTime(0.1, 0, 0, 0, 0, 0)
    trace = simulate([b, a], model, num_blocks=10, block_size=4)
    done = {d.id: d for d in trace.done}
    assert done["b"].arrival == pytest.approx(done["a"].finished + 0.5)


def test_simulator_reproduces_the_engine_with_its_own_step_times(model):
    reqs = random_requests(20, seed=1)
    alloc = BlockAllocator(40, 4, share=True)
    engine = run(reqs, Scheduler(alloc, max_seqs=6),
                 ModelExecutor(PagedGPT(model, 40, 4), clock=tick()))  # fmt: skip
    # a step-time model that every step obeys exactly: 2 ms for every step (the tick clock)
    sim = simulate(reqs, StepTime(0.001, 0, 0, 0, 0, 0), 40, 4, share=True, max_seqs=6)
    assert [d.finished for d in sim.done] == pytest.approx([d.finished for d in engine.done])


def test_fit_recovers_a_linear_model():
    true = StepTime(0.005, 1e-5, 1e-4, 2e-5, 1e-8, 1e-10)
    rng = random.Random(0)
    shapes = [StepShape(p, int(p > 0), p * p // 2, d, d * rng.randint(10, 2000))
              for p in (0, 64, 512, 2048) for d in (0, 1, 8, 64, 256)]  # fmt: skip
    got = fit(shapes, [true.seconds(s) for s in shapes])
    for s in shapes:
        assert got.seconds(s) == pytest.approx(true.seconds(s), rel=1e-6)


def test_trace_round_trip(model):
    trace = simulate(random_requests(5), StepTime(0.01, 1e-4, 0, 1e-3, 0, 0), 30, 4)
    back = Trace.from_dict(trace.to_dict())
    assert [d.id for d in back.done] == [d.id for d in trace.done]
    assert [d.finished for d in back.done] == pytest.approx(
        [d.finished for d in trace.done], abs=1e-6
    )
    assert [s.shape for s in back.steps] == [s.shape for s in trace.steps]


def test_traffic_shares_only_the_common_prefix():
    reqs = traffic.day(seed=0, scale=1, hours=(9, 9.25))
    assert {r.cls for r in reqs} == {"chat", "agent", "batch"}
    by_task: dict[str, list[Request]] = {}
    for r in reqs:
        by_task.setdefault(r.task, []).append(r)
    for turns in by_task.values():  # every turn extends the one before, with its reply
        for a, b in zip(turns, turns[1:], strict=False):
            assert list(b.prompt[: len(a.prompt) + a.output_len]) == [
                *a.prompt,
                *a.reply[: a.output_len],
            ]
    agents = [t[0].prompt for t in by_task.values() if t[0].cls == "agent"]
    shared = traffic.shared_prefix(traffic.recorded()["agent"])
    assert shared > 1000
    if len(agents) > 1:
        a, b = agents[0], agents[1]
        assert list(a[:shared]) == list(b[:shared]) and list(a[shared : shared + 16]) != list(
            b[shared : shared + 16]
        )


def test_objectives():
    trace = simulate(traffic.day(seed=0, hours=(9, 9.1), classes=("chat",)),
                     StepTime(0.01, 1e-5, 0, 1e-4, 0, 0), 2000, 16)  # fmt: skip
    report = slo.check(trace.done, {"chat": slo.Objective(ttft=1.0, tpot=0.1)})["chat"]
    assert report.n == len(trace.done) and report.met == report.n and report.holds(0.99)
    assert ModelledExecutor  # the simulator's executor is importable for lessons


def test_task_counts_the_models_time_not_the_tools():
    def turn(i, arrival, finished):
        return engine.Done(f"t{i}", "agent", "t", arrival, arrival, arrival + 0.1, finished,
                           10, 5, 0, 10, 0, None)  # fmt: skip

    done = [turn(0, 0.0, 4.0), turn(1, 9.0, 13.0)]  # a tool takes 5 s between the turns
    assert slo.tasks(done) == {"t": 8.0}
    report = slo.check(done, {"agent": slo.Objective(task=10.0)})["agent"]
    assert report.n == 1 and report.met == 1
