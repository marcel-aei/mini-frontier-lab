"""13.16 · Build session: the serving engine and its simulator.

The branch ``stage/13-serving-from-scratch`` builds ``lab.serve`` in five commits. Check it out
with ``make stage CHAPTER=13``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures; the customer's requests in Qwen's tokens
   (``data/fixtures/13/prompts.json``), the GPU run and the recorded simulations. Red tests.
2. Blocks and the scheduler: the block allocator with chained hashes and a prefix cache that
   evicts the least recently used block, and the scheduler that admits, preempts by
   recomputation, and batches statically or continuously.
3. The engine: the paged model that reads keys and values through block tables, the run loop
   with its clock, and every request's tokens equal to plain greedy generation.
4. The simulator: the step-time model and its fit, its transfer to another GPU, the simulator
   that runs the engine's own scheduler with modelled steps, and the summary of a run.
5. Traffic, objectives and capacity: the customer's day as Poisson arrivals with agent turns
   that wait for their tools, the objectives per class, the memory calculation, the GPU plan and
   the readout of the recordings. The checkpoint is green.

This script is the acceptance run at the end: the engine against plain generation, the step-time
model against the measured steps, the simulator against the engine, and one GPU's capacity.

    uv run python act-3-scale-and-operate/13-serving-from-scratch/lessons/16-build-the-serving-engine.py

Everything runs on a CPU from the recordings. The GPU measurements need the workflow *Train on
GPU* with the plan ``sv-bench`` (`docs/gpu-providers.md`); the simulations are recorded again
with ``uv run python scripts/simulate_chapter13.py``.

Exercise: the scheduler preempts the sequence that came last. Predict, before running anything,
what happens to the chat's 99th percentile at the largest simulated load if it preempted the
longest sequence instead, and why the recomputed tokens would grow; then change the victim in
``Scheduler.schedule`` and simulate the engine's largest load. The reference is the docstring of
``Scheduler.schedule``; read it after your prediction.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from lab.core.stats import share
from lab.hardware import roofline, specs
from lab.model.generate import generate
from lab.model.gpt import GPT, GPTConfig
from lab.serve import examples as X
from lab.serve import gpu as G
from lab.serve import kv, sim, traffic
from lab.serve.blocks import BlockAllocator
from lab.serve.engine import ModelExecutor, run
from lab.serve.paged import PagedGPT
from lab.serve.scheduler import Request, Scheduler
from lab.serve.steptime import relative_errors


def show_engine() -> None:
    print("Steps 2 and 3: blocks, scheduler and engine against plain generation\n")
    torch.manual_seed(0)
    model = GPT(
        GPTConfig(vocab=97, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, max_seq=256)
    ).eval()
    rng = random.Random(0)
    head = tuple(rng.randrange(97) for _ in range(24))
    reqs = [Request(f"r{i}", i * 0.001, head + tuple(rng.randrange(97) for _ in range(rng.randint(1, 30))),
                    rng.randint(1, 20)) for i in range(12)]  # fmt: skip
    for blocks in (200, 22):
        trace = run(
            reqs,
            Scheduler(BlockAllocator(blocks, 4, share=True)),
            ModelExecutor(PagedGPT(model, blocks, 4)),
        )
        same = sum(
            trace.outputs[r.id] == generate(model, list(r.prompt), r.output_len).tokens
            for r in reqs
        )
        cached = sum(d.cached for d in trace.done)
        print(f"  pool of {blocks:2d} blocks: {same}/{len(reqs)} equal to generate(), "
              f"{trace.preemptions} preemptions, {cached} prompt tokens from the prefix cache")  # fmt: skip


def show_simulator() -> None:
    print("\nStep 4: the step-time model and the simulator against the engine\n")
    rows = X.engine_steps()
    model = X.engine_steptime()
    err = np.abs(relative_errors(model, [s for s, _, _ in rows], [t for _, t, _ in rows]))
    print(
        f"  {len(rows)} measured steps of the engine: median error {np.median(err):.1%}, largest {err.max():.1%}"
    )
    vocab = X.gpu("engine-steps")["config"]["vocab"]
    under_load = X.running_steptime()
    print(
        "  first token p99: engine, simulator with the grid's model, with the model fitted under load"
    )
    for name, scale, _ in G.LOADS:
        body, engine = X.load(name)
        settings = dict(body["settings"])
        share_ = settings.pop("share")
        p99 = [np.percentile([d.ttft for d in engine.done], 99)]
        for m in (model, under_load):
            simulated = sim.simulate(
                G.load_requests(scale, vocab),
                m,
                body["pool_blocks"],
                G.BLOCK_SIZE,
                share=share_,
                **settings,
            )
            p99.append(np.percentile([d.ttft for d in simulated.done], 99))
        print(f"  {name:13s} " + "  ".join(f"{t:7.3f} s" for t in p99))


def show_capacity() -> None:
    print("\nStep 5: memory, objectives and one GPU's capacity\n")
    qwen, h100 = roofline.qwen35_2b(), specs.ACCELERATORS["H100 80GB"]
    lengths = [len(c.tokens) for cs in traffic.recorded().values() for c in cs]
    print(f"  Qwen on an H100: {kv.max_sequences(h100, qwen, G.MAX_SEQ)} sequences reserved, "
          f"{kv.concurrent_paged(h100, qwen, lengths):.0f} in blocks")  # fmt: skip
    runs, tickets = X.simulations()["runs"], traffic.recorded()["agent"]
    for prefix, gpu in (("qwen-x", "H100"), ("qwen-l4-x", "L4 (calculation)")):
        scales = sorted(
            r["scale"]
            for n, r in runs.items()
            if n.startswith(prefix) and n[len(prefix) :].isdigit()
        )
        held = []
        for s in scales:
            rep = runs[f"{prefix}{s}"]["summary"]["reports"]
            if rep["chat"]["met"] / rep["chat"]["n"] >= 0.99:
                held.append(s)
        top = max(held, default=0)
        rep = runs[f"{prefix}{top}"]["summary"]["reports"]["chat"]
        print(f"  {gpu}: the chat's objective holds up to x{top} ({share(rep['met'], rep['n'])})")
        fixed = X.simulations()["models"][prefix.removesuffix("-x")]["fixed"]
        written = sum(
            sum(r for _, r in c.turns) * fixed <= X.OBJECTIVES["agent"].task for c in tickets
        )
        print(
            f"  {gpu}: tickets written within their bound on an idle GPU: {share(written, len(tickets))}"
        )


if __name__ == "__main__":
    show_engine()
    show_simulator()
    show_capacity()
