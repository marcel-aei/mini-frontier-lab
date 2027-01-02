"""Chapter 14's GPU run (``lab.infer.gpu``): ``ie-bench`` on one GPU.

Started on a machine by the workflow *Train on GPU*; every part writes one JSON file to ``--out``
and the bucket (``runs/<run id>/``), which *collect* brings to ``data/fixtures/14/gpu/<run id>``.
Every part runs in a process of its own, so that an engine's memory is free when the next one
starts; a part that fails is recorded with its error and the run goes on.

    python scripts/inference_gpu.py ie-bench --out /out --data /data

On a CPU, ``--tiny`` runs every part at a small size with the 0.8B model of the same family
(a download of about 2 GB), in an environment that has the engine's CPU build.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import faulthandler
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hardware_gpu import Out, environment, free_memory  # noqa: E402

from lab.infer import checkpoint as K  # noqa: E402
from lab.infer import gpu as G  # noqa: E402
from lab.infer import quant as Q  # noqa: E402
from lab.infer.production import Engine, columns  # noqa: E402

KIND = "chapter 14 GPU measurement"
TINY = "Qwen/Qwen3.5-0.8B"


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def fetch(name: str) -> Path:
    from huggingface_hub import snapshot_download

    from lab.posttrain.gpu import REVISIONS

    return Path(snapshot_download(name, revision=REVISIONS.get(name)))


def environment_part(tiny: bool) -> dict:
    from importlib import metadata

    return {**environment(device()), "vllm": metadata.version("vllm"),
            "memory_total": torch.cuda.get_device_properties(0).total_memory if device() == "cuda" else 0,
            "model": TINY if tiny else G.MODEL}  # fmt: skip


# --- quantize ------------------------------------------------------------------------------------


class Inputs:
    """The second moment of every quantized layer's inputs over the calibration data, and the
    magnitudes that decide how an input survives rounding."""

    def __init__(self, model):
        self.moment: dict[str, torch.Tensor] = {}
        self.count: dict[str, int] = {}
        self.stats: dict[str, dict[str, float]] = {}
        self.hooks = [m.register_forward_pre_hook(self.hook(K.module(f"{n}.weight")))
                      for n, m in model.named_modules() if K.is_quantized(f"{n}.weight")]  # fmt: skip

    def hook(self, name: str):
        def run(_, args):
            x = args[0].detach().float().reshape(-1, args[0].shape[-1])
            h = x.T @ x
            if name in self.moment:
                self.moment[name] += h
            else:
                self.moment[name] = h
            self.count[name] = self.count.get(name, 0) + len(x)
            channel = x.abs().amax(0)
            s = self.stats.setdefault(
                name, {"rows": 0, "max_over_rms": 0.0, "fp8": 0.0, "int8": 0.0}
            )
            rms = x.square().mean(-1).sqrt().clamp_min(1e-9)
            s["max_over_rms"] += float((x.abs().amax(-1) / rms).sum())
            s["fp8"] += float(
                (
                    (Q.input_rounded(x, "fp8") - x).norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-9)
                ).sum()
            )
            s["int8"] += float(
                (
                    (Q.input_rounded(x, "int8") - x).norm(dim=-1) / x.norm(dim=-1).clamp_min(1e-9)
                ).sum()
            )
            s["rows"] += len(x)
            s["largest_channel"] = max(s.get("largest_channel", 0.0), float(channel.max()))
            s["median_channel"] = float(channel.median())

        return run  # fmt: skip

    def close(self) -> None:
        for h in self.hooks:
            h.remove()

    def hessian(self, name: str) -> torch.Tensor:
        return self.moment[name] / self.count[name]


@torch.no_grad()
def predictions(model, samples, dev: str):
    """Log-probabilities at every token of the replies, one conversation at a time."""
    for tokens, spans in samples:
        logits = model(input_ids=torch.tensor([tokens], device=dev), use_cache=False).logits[0]
        at = torch.cat([torch.arange(a - 1, b - 1) for a, b in spans]).to(dev)
        yield torch.log_softmax(logits[at].float(), -1)


def compare(reference, other, targets) -> dict:
    """Per token of the replies: the KL divergence from the bf16 model's prediction, whether the
    most likely token is the same, and the loss on the recorded token."""
    kl, same, nll, per_conversation = [], 0, [], []
    for p, q, t in zip(reference, other, targets, strict=True):
        d = (p.exp() * (p - q)).sum(-1)
        kl.append(d)
        same += int((p.argmax(-1) == q.argmax(-1)).sum())
        nll.append(-q.gather(1, t[:, None])[:, 0])
        per_conversation.append(float(d.mean()))
    kl = torch.cat(kl)
    return {"tokens": len(kl), "kl": float(kl.mean()), "kl_p99": float(kl.quantile(0.99)),
            "same_top": same, "nll": float(torch.cat(nll).mean()),
            "kl_per_conversation": per_conversation}  # fmt: skip


def quantize_part(models: Path, tiny: bool) -> dict:
    """Calibrate on the frontier teachers' turns (requests of other customers), round, compare
    on the recorded tickets of the course's customer, write the engine's checkpoints."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from lab.posttrain.agent import frontier_examples
    from lab.serve import traffic

    dev, src = device(), fetch(TINY if tiny else G.MODEL)
    base = src if tiny else fetch(G.BASE)
    plain = K.derive(src, models / "bf16", mtp_from=base)
    stored = {n: s for n, s in G.FORMATS.items() if s is not None and s.method != "fp8"}

    def store(names, hessians=None) -> dict[str, int]:
        paths = {n: K.derive(plain, models / n, stored[n], hessians, device=dev) for n in names}
        return {n: (p / K.WEIGHTS).stat().st_size for n, p in paths.items()}

    # what needs no calibration first: the engine's parts can load it whatever happens below
    sizes = {"bf16": (plain / K.WEIGHTS).stat().st_size}
    sizes |= store([n for n in stored if stored[n].method != "gptq"])
    tok = AutoTokenizer.from_pretrained(plain)
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(plain, dtype=dtype).to(dev).eval()
    examples = [e for e, _ in frontier_examples(tok)]
    step = max(1, len(examples) // (2 if tiny else 96))
    calibration = [(e.prompt + e.completion)[: 200 if tiny else 4096] for e in examples[::step]]
    inputs = Inputs(model)
    with torch.no_grad():
        for row in calibration:  # one at a time: no padding in the moments
            model(input_ids=torch.tensor([row], device=dev), use_cache=False, logits_to_keep=1)
    inputs.close()

    pools = traffic.recorded()
    samples = []
    for conv in pools["agent"][: 1 if tiny else 64]:
        tokens = [int(t) for t in conv.tokens]
        samples.append((tokens, [(p, p + r) for p, r in conv.turns]))
        if tiny:
            p, r = conv.turns[0]
            samples[-1] = (tokens[: p + 20], [(p, p + 20)])
    targets = [torch.cat([torch.tensor(t[a:b]) for a, b in spans]).to(dev) for t, spans in samples]
    reference = list(predictions(model, samples, dev))
    layers = {n: m for n, m in model.named_modules() if K.is_quantized(f"{n}.weight")}
    kept = {n: m.weight.data.clone() for n, m in layers.items()}
    fakes = dict(list(G.FAKE.items())[::3]) if tiny else G.FAKE
    rows, distance = [], {"bf16": compare(reference, reference, targets)}
    for label, (scheme, activation) in fakes.items():
        t0, hooks = time.time(), []
        for n, m in layers.items():
            name = K.module(f"{n}.weight")
            h = inputs.hessian(name)
            w_hat = Q.rounded(kept[n], scheme, h)
            if not activation:
                rows.append({"format": label, "layer": name, "shape": list(m.weight.shape),
                             "weight_error": Q.relative_error(kept[n], w_hat),
                             "output_error": Q.output_error(kept[n], w_hat, h)})  # fmt: skip
            m.weight.data = w_hat.to(kept[n].dtype)
            if activation:
                hooks.append(m.register_forward_pre_hook(
                    lambda _, a, kind=activation: (Q.input_rounded(a[0], kind).to(a[0].dtype), *a[1:])))  # fmt: skip
        distance[label] = compare(reference, predictions(model, samples, dev), targets)
        for hook in hooks:
            hook.remove()
        print(f"   {label}: KL {distance[label]['kl']:.4f}, {time.time() - t0:.0f} s", flush=True)
    del model, layers, kept, reference
    free_memory()
    sizes |= store([n for n in stored if stored[n].method == "gptq"], inputs.hessian)
    stats = {n: {k: (v / s["rows"] if k in ("max_over_rms", "fp8", "int8") else v)
                 for k, v in s.items()} for n, s in inputs.stats.items()}  # fmt: skip
    return {"calibration_sequences": len(calibration),
            "calibration_tokens": sum(map(len, calibration)), "layers": columns(rows),
            "inputs": stats, "predictions": distance, "checkpoint_bytes": sizes}  # fmt: skip


# --- the engine's parts --------------------------------------------------------------------------


async def speed(e: Engine, tiny: bool) -> dict:
    from dataclasses import asdict

    rows = []
    batches, contexts = ((1, 4), (64,)) if tiny else (G.BATCHES, G.CONTEXTS)
    for context in contexts:
        for batch in batches:
            rows.append(await e.decode_probe(batch, context, 8 if tiny else 64))
            print("   ", rows[-1], flush=True)
    for n in (64, 256) if tiny else G.PREFILLS:
        rows.append(await e.prefill_probe(n, 2 if tiny else 5))
    e.take()
    done = await e.serve(G.tickets(2 if tiny else 0), limit=1)
    steps, _, _ = e.take()
    return {"rows": rows, "tickets": columns([asdict(d) for d in done]), "steps": columns(steps),
            "clock_offset": e.offset}  # fmt: skip


async def load(e: Engine, tiny: bool, scale: float) -> dict:
    from dataclasses import asdict

    window = (10.0, 10.0 + 10 / 3600) if tiny else G.WINDOW
    reqs = G.load_requests(scale, window)
    if tiny:
        reqs = [r for r in reqs if r.after is None][:4]
    t0 = time.time()
    done = await e.serve(reqs, origin=window[0] * 3600)
    steps, _, preempted = e.take()
    return {"scale": scale, "window": window, "requests": len(reqs), "preempted": preempted,
            "clock_offset": e.offset,
            "wall_seconds": time.time() - t0, "done": columns([asdict(d) for d in done]),
            "steps": columns(steps)}  # fmt: skip


async def draft(e: Engine, tiny: bool) -> dict:
    """The model's own answers to the customer's prompts, sampled as in use and greedily, at
    several numbers of requests in flight: tokens per second and the drafts it accepted."""
    rows = []
    for temperature in (G.EVAL_TEMPERATURE, 0.0):
        for flight in (1, 2) if tiny else G.IN_FLIGHT:
            prompts = G.draft_prompts(2 if tiny else 32 if flight == 1 else 4 * flight + 64)
            if tiny:
                prompts = [p[-300:] for p in prompts]
            gate = asyncio.Semaphore(flight)

            async def one(i, p, gate=gate, temperature=temperature):
                async with gate:
                    return await e.generate(p, 16 if tiny else 512, temperature=temperature,
                                            top_k=G.EVAL_TOP_K if temperature else 0, seed=i)  # fmt: skip

            e.take()
            t0 = time.perf_counter()
            got = await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))
            seconds = time.perf_counter() - t0
            steps, drafts, _ = e.take()
            tpot = [(g["end"] - g["first"]) / (len(g["tokens"]) - 1) for g in got if len(g["tokens"]) > 1]  # fmt: skip
            pure = [s["seconds"] for s in steps if not s["prefill_seqs"] and s["seconds"]]
            rows.append({"temperature": temperature, "in_flight": flight, "requests": len(got),
                         "seconds": seconds, "tokens": sum(len(g["tokens"]) for g in got),
                         "output": [len(g["tokens"]) for g in got], "tpot": tpot,
                         "decode_steps": len(pure),
                         "decode_step_seconds": sum(pure) / len(pure) if pure else None, **drafts})  # fmt: skip
            print("   ", {k: v for k, v in rows[-1].items() if k not in ("output", "tpot")}, flush=True)  # fmt: skip
    return {"rows": rows}


class ThreadClient:
    """The engine as chapter 05's ``LLMClient``: called from a rollout's thread, answered by the
    engine's event loop. One per episode. ``record``: a list that receives every turn's prompt,
    reply and log-probabilities, for training."""

    provider = "local"

    def __init__(self, engine: Engine, loop, tokenizer, seed: int, temperature=G.EVAL_TEMPERATURE,
                 top_k=G.EVAL_TOP_K, record: list | None = None):  # fmt: skip
        self.temperature, self.top_k, self.record = temperature, top_k, record
        self.engine, self.loop, self.tok, self.seed = engine, loop, tokenizer, seed
        self.name, self.turns = engine.config.name, 0

    def complete(self, messages, *, system=None, tools=(), max_tokens=1024):
        from lab.clients.base import Response, Text, Usage
        from lab.posttrain.agent import render
        from lab.posttrain.hf import parse_calls

        prompt = render(self.tok, messages, system, tools, generation=True)
        self.turns += 1
        if len(prompt) >= self.engine.config.max_len:  # the engine would refuse it
            return Response(self.provider, self.name, (), "context", Usage(len(prompt), 0))
        got = asyncio.run_coroutine_threadsafe(
            self.engine.generate(prompt, max_tokens, temperature=self.temperature, top_k=self.top_k,
                                 seed=self.seed * 100 + self.turns, logprobs=self.record is not None),
            self.loop,
        ).result()  # fmt: skip
        if self.record is not None:
            self.record.append({"prompt": prompt, "reply": got["tokens"], "lp": got["logprobs"]})
        text = self.tok.decode(got["tokens"], skip_special_tokens=True)
        head, calls = parse_calls(text, start=100 * self.turns)
        cut = len(got["tokens"]) >= max_tokens
        stop = "tool_use" if calls else ("max_tokens" if cut else "end_turn")
        return Response(self.provider, self.name, tuple(([Text(head)] if head else []) + list(calls)),
                        stop, Usage(len(prompt), len(got["tokens"])), latency_s=got["end"] - got["sent"])  # fmt: skip


async def evaluate(e: Engine, tiny: bool) -> dict:
    from transformers import AutoTokenizer

    from lab.decision.features import calls_of
    from lab.evals import examples as E
    from lab.evals.env import rollout

    tok = AutoTokenizer.from_pretrained(e.config.model)
    loop = asyncio.get_running_loop()
    tasks = E.tasks()[:2] if tiny else E.tasks()
    trials = 1 if tiny else G.TRIALS
    jobs = [(trial, i, t) for trial in range(trials) for i, t in enumerate(tasks)]
    lock, finished = threading.Lock(), [0, 0]

    def episode(job) -> dict:
        trial, i, task = job
        try:
            return play(trial, i, task)
        except Exception as e:  # noqa: BLE001 -- a fault of the harness is not a failed task
            traceback.print_exc()
            return {"task": task.id, "level": task.level, "trial": trial,
                    "error": f"{type(e).__name__}: {str(e)[:300]}"}  # fmt: skip

    def play(trial, i, task) -> dict:
        client = ThreadClient(e, loop, tok, seed=1 + trial * len(tasks) + i)
        run = rollout(client, task, E.customer(), max_tokens=64 if tiny else 4096)
        with lock:
            finished[0] += 1
            finished[1] += run.passed
            if finished[0] % 256 == 0:
                print(f"   {finished[1]}/{finished[0]} passed", flush=True)
        return {"task": task.id, "level": task.level, "trial": trial, "passed": run.passed,
                "modes": run.verdict.modes, "steps": run.steps,
                "input_tokens": run.usage.input_tokens, "output_tokens": run.usage.output_tokens,
                "reply": run.reply if trial < 2 else "", "writes": [list(w) for w in run.writes],
                "calls": [[c.name, c.args, c.result, c.error] for c in calls_of(run.messages)]
                         if trial < 2 else [], "stopped": run.stopped_by}  # fmt: skip

    t0 = time.time()
    # not a ``with`` block: leaving one waits for its threads, and they wait for this event loop
    pool = ThreadPoolExecutor(96)
    try:
        rows = await asyncio.gather(*(loop.run_in_executor(pool, episode, j) for j in jobs))
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    errors = [r for r in rows if "error" in r]
    rows = [r for r in rows if "error" not in r]
    return {"temperature": G.EVAL_TEMPERATURE, "top_k": G.EVAL_TOP_K, "tasks": len(tasks),
            "trials": trials, "passed": sum(r["passed"] for r in rows),
            "wall_seconds": time.time() - t0, "episodes": rows, "errors": errors}  # fmt: skip


def engine_part(name: str, models: Path, tiny: bool) -> dict:
    kind, _, rest = name.partition("-")
    cfg = G.config(name, models)
    extra: dict = {}
    if tiny:
        cfg = replace(cfg, max_len=4096, max_seqs=8, max_batched_tokens=1024, eager=True)
        extra = {"gpu_memory_utilization": 0.3}

    async def go() -> dict:
        e = Engine(cfg, **extra)
        try:
            await e.warm_up()
            e.take()
            if kind in ("load", "chunk"):
                scale = 8 if tiny else G.CHUNK_SCALE if kind == "chunk" else float(rest.rpartition("-")[2])  # fmt: skip
                body = await load(e, tiny, scale)
            else:
                body = await {"speed": speed, "draft": draft, "eval": evaluate}[kind](e, tiny)
            return {"engine": e.describe(), **body}
        finally:
            e.close()

    return asyncio.run(go())


def work(name: str, args) -> dict:
    models = Path(args.data) / "models"
    if name == "environment":
        return environment_part(args.tiny)
    if name == "quantize":
        return quantize_part(models, args.tiny)
    return engine_part(name, models, args.tiny)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=sorted(G.PLANS))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--data", default="/data")
    ap.add_argument("--remote", default="")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--parts", default="", help="comma-separated parts to run (default: all)")
    ap.add_argument("--worker", default="", help="the one part this process computes")
    args = ap.parse_args()
    out = Out(Path(args.out), args.remote, kind=KIND)
    if args.worker:
        # a part that hangs says where before the time limit ends it
        faulthandler.dump_traceback_later(G.part_seconds(args.worker) - 60)
        body = out.part(args.worker, work, args.worker, args)
        os._exit(1 if "error" in body else 0)  # not held up by an engine that will not stop
    t0 = time.time()
    names = G.parts(torch.cuda.get_device_name() if device() == "cuda" else "")
    if args.parts:
        names = args.parts.split(",")
    stored = [n for n in names if n not in ("environment", "quantize")]
    if stored and "quantize" not in names and not (Path(args.data) / "models" / "bf16").exists():
        names = ["quantize", *names]  # the engine's parts load what it writes
    for name in names:
        left = args.max_seconds - (time.time() - t0) if args.max_seconds else 10**6
        if left < 120:
            print(f"== {name}: skipped, time limit", flush=True)
            continue
        command = [sys.executable, __file__, args.plan, "--worker", name, "--out", args.out,
                   "--data", args.data, "--remote", args.remote] + ["--tiny"] * args.tiny  # fmt: skip
        process = subprocess.Popen(command, start_new_session=True)
        try:
            code = process.wait(timeout=min(left, G.part_seconds(name)))
        except subprocess.TimeoutExpired:
            code = "time limit"
        stop_group(process.pid)
        if not (Path(args.out) / f"{name}.json").exists():
            out.part(name, lambda code=code: _failed(code))
    print(f"done in {time.time() - t0:.0f} s", flush=True)
    print(json.dumps({"parts": sorted(p.stem for p in Path(args.out).glob("*.json"))}))


def stop_group(group: int) -> None:
    """End what is left of a part: an engine's own processes would keep the GPU's memory."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(group, signal.SIGKILL)
    for _ in range(60):  # until the driver has given the memory back
        if device() != "cuda" or torch.cuda.mem_get_info()[0] > 0.95 * torch.cuda.mem_get_info()[1]:
            return
        time.sleep(1)


def _failed(code) -> dict:
    raise RuntimeError(f"the part's process ended without a result ({code})")


if __name__ == "__main__":
    main()
