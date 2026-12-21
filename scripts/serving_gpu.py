"""Chapter 13's GPU run (``lab.serve.gpu``): ``sv-bench`` on one GPU.

Started on a machine by the workflow *Train on GPU*; every part writes one JSON file to ``--out``
and the bucket (``runs/<run id>/``), which *collect* brings to ``data/fixtures/13/gpu/<run id>``.
A part that fails is recorded with its error and the run goes on.

    python scripts/serving_gpu.py sv-bench --out /out

On a CPU, ``--tiny`` runs every part at a small size with a random small GPT, without the
customer's model unless ``--qwen`` (a download of about 5 GB).
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hardware_gpu import Out, environment, free_memory, load_qwen  # noqa: E402

from lab.serve import bench  # noqa: E402
from lab.serve import gpu as G  # noqa: E402
from lab.serve.blocks import BlockAllocator  # noqa: E402
from lab.serve.engine import ModelExecutor, run  # noqa: E402
from lab.serve.paged import PagedGPT  # noqa: E402
from lab.serve.scheduler import Scheduler  # noqa: E402


def pool_blocks(model, device: str, tiny: bool, share: float = 0.7) -> int:
    """Blocks of the paged pool: ``share`` of the memory the weights leave free."""
    cfg = model.cfg
    per_block = 2 * cfg.n_layers * cfg.kv_heads * cfg.d_head * G.BLOCK_SIZE
    per_block *= next(model.parameters()).element_size()
    if tiny or not device.startswith("cuda"):
        return 4096
    free, _ = torch.cuda.mem_get_info()
    return int(share * free // per_block)


SDPA = {  # the attention backends PyTorch may choose from (torch.backends.cuda)
    "default": {"cudnn": True, "flash": True, "mem_efficient": True, "math": True},
    "no cuDNN": {"cudnn": False, "flash": True, "mem_efficient": True, "math": True},
}


def use_sdpa(name: str) -> None:
    b = torch.backends.cuda
    for kernel, on in SDPA[name].items():
        getattr(b, f"enable_{kernel}_sdp")(on)


def engine_shapes_part(device: str, tiny: bool) -> dict:
    """Does a step cost more when its shape is new? The step grid repeats each shape and reports
    the median after a warm-up; in the engine almost every step has a new shape, because every
    decoding sequence is one token longer than in the step before. This times a decode step of 4
    sequences at about 2,048 tokens, once at the same width every call and once one token wider
    every call, with each set of attention backends, and keeps the faster set for the rest of
    the run."""
    model = G.engine_model(device, tiny=tiny)
    paged = PagedGPT(model, 2048 if tiny else 4096, G.BLOCK_SIZE)
    gen = torch.Generator().manual_seed(0)
    context, calls = (32, 4) if tiny else (2048, 24)
    rows = []
    for name in SDPA if device.startswith("cuda") else ["default"]:
        if device.startswith("cuda"):
            use_sdpa(name)
        for mode in ("same width", "growing width"):
            times = []
            for i in range(calls + 2):
                ctx = context + (i if mode == "growing width" else 0)
                works, _ = bench.works_for(
                    {"batch": 4, "context": ctx}, G.BLOCK_SIZE, model.cfg.vocab, gen
                )
                bench._sync(paged.device)
                t0 = time.perf_counter()
                paged.step(works).argmax(-1).tolist()
                bench._sync(paged.device)
                if i >= 2:
                    times.append(time.perf_counter() - t0)
            rows.append(
                {"sdpa": name, "mode": mode, "seconds": statistics.median(times), "times": times}
            )
    growing = {r["sdpa"]: r["seconds"] for r in rows if r["mode"] == "growing width"}
    chosen = min(growing, key=growing.get)
    if device.startswith("cuda"):
        use_sdpa(chosen)
    return {"rows": rows, "chosen": chosen, "backends": SDPA[chosen]}


def engine_steps_part(device: str, tiny: bool) -> dict:
    model = G.engine_model(device, tiny=tiny)
    blocks = pool_blocks(model, device, tiny)
    paged = PagedGPT(model, blocks, G.BLOCK_SIZE)
    rows = bench.step_grid(paged, bench.default_cases(tiny), repeats=3 if tiny else 5)
    return {"model": "lab GPT d20 (chapter 09's main run)" if not tiny else "tiny GPT",
            "params": sum(p.numel() for p in model.parameters()), "config": model.cfg.to_dict(),
            "dtype": str(next(model.parameters()).dtype), "block_size": G.BLOCK_SIZE,
            "pool_blocks": blocks, "pool_bytes": paged.bytes,
            "memory_total": torch.cuda.get_device_properties(0).total_memory if device.startswith("cuda") else 0,
            "rows": rows}  # fmt: skip


def engine_load_part(paged, model, tiny: bool, name: str, scale: float, settings: dict) -> dict:
    """The engine on one window of the customer's traffic (``lab.serve.gpu.LOADS``). Each load
    is a part of its own, so that a load that fails or runs out of time keeps the ones before."""
    window = (9.0, 9.0 + 0.5 / 60) if tiny else G.WINDOW
    reqs = G.load_requests(scale * (0.5 if tiny else 1), model.cfg.vocab, window)
    if tiny:  # a small CPU run: the tasks whose every turn stays short
        long = {r.task for r in reqs if len(r.prompt) + r.output_len > 3000}
        reqs = [r for r in reqs if r.task not in long][:40]
    s = {**G.SETTINGS, **settings}
    blocks = paged.k.shape[1] // G.BLOCK_SIZE
    alloc = BlockAllocator(blocks, G.BLOCK_SIZE, share=s.pop("share"))
    t0 = time.time()
    trace = run(reqs, Scheduler(alloc, **s), ModelExecutor(paged),
                max_steps=5000 if tiny else 400_000)  # fmt: skip
    print(f"   load {name}: {len(trace.done)} requests, {len(trace.steps)} steps, "
          f"wall {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    return {"scale": scale, "settings": {**G.SETTINGS, **settings}, "window": window,
            "requests": len(reqs), "wall_seconds": time.time() - t0, "pool_blocks": blocks,
            "block_size": G.BLOCK_SIZE, "trace": trace.to_dict()}  # fmt: skip


def qwen_steps_part(device: str, tiny: bool, qwen: bool) -> dict:
    """Prefill steps of the customer's model at every length (with and without a cached
    prefix), decode steps at every batch and context, and the memory of its cache per
    sequence."""
    if not qwen:
        return {"skipped": "no --qwen"}
    name = G.CUSTOMER_MODEL if not tiny else "Qwen/Qwen3.5-0.8B"
    _, model = load_qwen(name, device)
    model.eval()

    def timed(fn, repeats=5, warmup=2):
        times = []
        for i in range(warmup + repeats):
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if device.startswith("cuda"):
                torch.cuda.synchronize()
            if i >= warmup:
                times.append(time.perf_counter() - t0)
        return statistics.median(times)

    def ids(b, n):
        return torch.randint(1000, 100_000, (b, n), device=device)

    rows = []
    prefills = [16, 64] if tiny else [16, 64, 256, 1024, 2048, 4096, 8192]
    for start in (0, 32) if tiny else (0, 2048):
        for n in prefills:
            try:
                with torch.no_grad():
                    cache = None
                    if start:
                        cache = model(input_ids=ids(1, start), use_cache=True,
                                      logits_to_keep=1).past_key_values  # fmt: skip
                    x = ids(1, n)

                    def step(x=x, cache=cache, start=start):
                        import copy

                        c = copy.deepcopy(cache) if start else None
                        model(input_ids=x, past_key_values=c, use_cache=True, logits_to_keep=1)

                    seconds = timed(step, repeats=3 if tiny else 5)
                    if start:  # the copy of the cache is not part of the step: time it alone
                        import copy

                        seconds -= timed(lambda cache=cache: copy.deepcopy(cache))
                rows.append({"kind": "prefill", "start": start, "tokens": n, "seconds": seconds})
            except Exception as e:  # noqa: BLE001 -- out of memory, or a cache that cannot be copied
                rows.append({"kind": "prefill", "start": start, "tokens": n,
                             "error": f"{type(e).__name__}: {str(e)[:200]}"})  # fmt: skip
            cache = x = None
            free_memory()
    batches = [1, 4] if tiny else [1, 2, 4, 8, 16, 32, 64, 128, 256]
    for context in [32] if tiny else [512, 2048, 8192]:
        for b in batches:
            try:
                with torch.no_grad():
                    before = torch.cuda.memory_allocated() if device.startswith("cuda") else 0
                    out = model(input_ids=ids(b, context), use_cache=True, logits_to_keep=1)
                    cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
                    out = None
                    held = (
                        (torch.cuda.memory_allocated() - before) if device.startswith("cuda") else 0
                    )
                    state = {"cache": cache}

                    def step(state=state, nxt=nxt):
                        o = model(input_ids=nxt, past_key_values=state["cache"], use_cache=True)
                        state["cache"] = o.past_key_values

                    seconds = timed(step, repeats=4 if tiny else 16, warmup=3)
                rows.append({"kind": "decode", "batch": b, "context": context, "seconds": seconds,
                             "cache_bytes": held})  # fmt: skip
            except Exception as e:  # noqa: BLE001 -- out of memory above some batch
                rows.append({"kind": "decode", "batch": b, "context": context,
                             "error": f"{type(e).__name__}: {str(e)[:200]}"})  # fmt: skip
            cache = state = nxt = None
            free_memory()
    return {"model": name, "params": sum(p.numel() for p in model.parameters()), "rows": rows}


def sv_bench(args, out: Out) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.part("environment", lambda: environment(device))
    out.part("engine-shapes", engine_shapes_part, device, args.tiny)  # sets the backends
    out.part("engine-steps", engine_steps_part, device, args.tiny)
    out.part("qwen-steps", qwen_steps_part, device, args.tiny, args.qwen)
    until = args.start + args.max_seconds - 300 if args.max_seconds else 0
    loads = [x for x in G.LOADS if x[0] != "x32"] if args.tiny else G.LOADS
    if out.only is not None and "engine-load" in out.only:
        out.only |= {f"engine-load-{name}" for name, _, _ in loads}
    if out.only is not None and not any(f"engine-load-{n}" in out.only for n, _, _ in loads):
        return
    model = G.engine_model(device, tiny=args.tiny)
    paged = PagedGPT(model, pool_blocks(model, device, args.tiny), G.BLOCK_SIZE)
    for name, scale, settings in loads:
        if until and time.time() > until:
            print(f"   load {name}: skipped, time limit", flush=True)
            continue
        out.part(
            f"engine-load-{name}", engine_load_part, paged, model, args.tiny, name, scale, settings
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=sorted(G.PLANS))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--data", default="")  # the launcher passes it; nothing here reads data
    ap.add_argument("--remote", default="")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--qwen", action="store_true", help="measure the customer's model")
    ap.add_argument("--parts", default="", help="comma-separated parts to run (default: all)")
    args = ap.parse_args()
    if torch.cuda.is_available():
        args.qwen = True
    out = Out(Path(args.out), args.remote, only=args.parts, kind="chapter 13 GPU measurement")
    t0 = args.start = time.time()
    sv_bench(args, out)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
