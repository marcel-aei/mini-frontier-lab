"""Chapter 12's GPU runs (``lab.hardware.gpu``): ``hw-bench`` on one GPU, ``hw-multi`` on eight.

Started on a machine by the workflow *Train on GPU*; every part writes one JSON file to ``--out``
and the bucket (``runs/<run id>/``), which *collect* brings to ``data/fixtures/12/gpu/<run id>``.
A part that fails is recorded with its error and the run goes on, so that one crash does not
cost the other measurements.

    python scripts/hardware_gpu.py hw-bench --out /out
    torchrun --nproc_per_node 8 scripts/hardware_gpu.py hw-multi --out /out

On a CPU, ``--tiny`` runs every part at a small size (``hw-multi`` under torchrun with gloo),
without the customer's model unless ``--qwen`` (a download of about 5 GB).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lab.hardware import bench, memory
from lab.hardware import gpu as H
from lab.model.gpt import GPT, GPTConfig
from lab.pretrain import gpu as P
from lab.pretrain.scaling import flops_per_token

sys.path.insert(0, str(Path(__file__).resolve().parent))


def environment(device: str) -> dict:
    from importlib import metadata

    def version(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return ""

    gpu = torch.cuda.get_device_name() if device.startswith("cuda") else platform.processor()
    return {"gpu": gpu, "gpus": torch.cuda.device_count(), "torch": torch.__version__,
            "cuda": torch.version.cuda, "triton": version("triton"),
            "transformers": version("transformers"), "python": platform.python_version(),
            "commit": os.popen("git rev-parse HEAD").read().strip()}  # fmt: skip


def free_memory() -> None:
    """Drop what a finished or failed part left: an exception's traceback keeps its frames, and
    with them the model and the caches, in a reference cycle until the collector runs."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Out:
    def __init__(self, out: Path, remote: str, main: bool = True, only: str = ""):
        self.out, self.remote, self.main = out, remote, main
        self.only = set(only.split(",")) if only else None
        out.mkdir(parents=True, exist_ok=True)

    def part(self, name: str, fn, *args, **kw):
        """Run one measurement, write ``<name>.json`` whatever happens."""
        if self.only is not None and name not in self.only:
            return
        t0 = time.time()
        held = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
        try:
            body = {
                "synthetic": False,
                "kind": f"chapter 12 GPU measurement: {name}",
                **fn(*args, **kw),
            }
        except Exception as e:  # noqa: BLE001 -- record it and go on
            traceback.print_exc()
            body = {"synthetic": False, "kind": f"chapter 12 GPU measurement: {name}",
                    "error": f"{type(e).__name__}: {str(e)[:500]}"}  # fmt: skip
        body["part_seconds"] = round(time.time() - t0, 1)  # the whole part, loading included
        body["memory_held_before"] = held  # bytes another part left on the GPU (should be ~0)
        if self.main:
            path = self.out / f"{name}.json"
            path.write_text(json.dumps(body, indent=1) + "\n")
            if self.remote:
                P.upload(path, f"{self.remote}/{name}.json")
            print(
                f"== {name}: {body['part_seconds']} s{' ERROR ' + body['error'] if 'error' in body else ''}",
                flush=True,
            )
        free_memory()
        return body


# --- hw-bench ------------------------------------------------------------------------------------


def roofline_part(device: str, tiny: bool) -> dict:
    squares = [128, 256, 512] if tiny else [256, 512, 1024, 2048, 4096, 8192, 16384]
    k = 256 if tiny else 8192
    skinny = [1, 4, 16, 64] if tiny else [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    shapes = [(n, n, n) for n in squares] + [(m, k, k) for m in skinny]
    sizes = [2**p for p in (range(16, 22) if tiny else range(20, 34))]
    body = {"matmul": bench.matmul(device, shapes), "copy": bench.copy(device, sizes)}
    if device.startswith("cuda"):
        body["matmul_fp8"] = bench.matmul_fp8(device, [s for s in shapes if s[0] >= 16])
    return body


def kernels_part(device: str, tiny: bool) -> dict:
    norm_shapes = (
        [(256, 512)] if tiny else [(r, 2048) for r in (1024, 4096, 16384, 65536)] + [(16384, 8192)]
    )
    seqs = [64, 128] if tiny else [512, 1024, 2048, 4096, 8192, 16384]
    batch, heads, d = (1, 2, 32) if tiny else (4, 16, 128)
    return {"norm": bench.norm(device, norm_shapes, compiled=not tiny),
            "attention": bench.attention(device, seqs, batch, heads, d),
            "attention_shape": {"batch": batch, "heads": heads, "d": d}}  # fmt: skip


def load_qwen(name: str, device: str):
    import posttrain_gpu

    return posttrain_gpu.load(name, device)


def decode_part(device: str, tiny: bool, qwen: bool) -> dict:
    """Time per decode step of the customer's model at each batch size: a forward pass of one
    token per sequence on a cache prefilled with ``context`` tokens; and the same through
    ``generate``, the path chapter 10's rollouts took."""
    if not qwen:
        return {"skipped": "no --qwen"}
    name = H.CUSTOMER_MODEL if not tiny else "Qwen/Qwen3.5-0.8B"
    tok, model = load_qwen(name, device)
    model.eval()
    text = model.model.language_model if hasattr(model.model, "language_model") else model.model
    params = {"text": sum(p.numel() for p in text.parameters()),
              "all": sum(p.numel() for p in model.parameters())}  # fmt: skip
    rows = []
    batches = [1, 2, 4] if tiny else [1, 2, 4, 8, 16, 32, 64, 128, 256]
    contexts = [32] if tiny else [512, 2048]
    steps = 4 if tiny else 16
    for context in contexts:
        for b in batches:
            try:
                ids = torch.randint(1000, 100_000, (b, context), device=device)
                with torch.no_grad():
                    out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
                    cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
                    for _ in range(3):
                        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                        cache = out.past_key_values
                    times = []
                    for _ in range(steps):
                        bench.sync(device)
                        t0 = time.perf_counter()
                        out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                        cache = out.past_key_values
                        nxt = out.logits[:, -1:].argmax(-1)
                        bench.sync(device)
                        times.append(time.perf_counter() - t0)
                rows.append({"path": "forward", "batch": b, "context": context,
                             "seconds": statistics.median(times)})  # fmt: skip
                del cache, out
            except torch.OutOfMemoryError:
                rows.append({"path": "forward", "batch": b, "context": context, "oom": True})
            ids = out = cache = nxt = None  # noqa: F841 -- release the GPU tensors
            free_memory()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    new = 8 if tiny else 128
    # generate computes the logits of every prompt token in its prefill (batch x 512 x 248,320
    # numbers): at batch 128 that alone exceeds the GPU, so the path stops at 64
    for b in [1, 8] if tiny else [1, 8, 32, 64]:
        try:
            ids = torch.randint(1000, 100_000, (b, 512 if not tiny else 32), device=device)
            with torch.no_grad():
                model.generate(input_ids=ids, max_new_tokens=4, min_new_tokens=4, do_sample=False,
                               pad_token_id=pad)  # fmt: skip
                bench.sync(device)
                t0 = time.perf_counter()
                model.generate(input_ids=ids, max_new_tokens=new, min_new_tokens=new,
                               do_sample=False, pad_token_id=pad)  # fmt: skip
                bench.sync(device)
            rows.append({"path": "generate", "batch": b, "context": ids.shape[1], "new_tokens": new,
                         "seconds": (time.perf_counter() - t0) / new})  # fmt: skip
        except torch.OutOfMemoryError:
            rows.append({"path": "generate", "batch": b, "context": 512, "oom": True})
        ids = None
        free_memory()
    prof = (
        profile_decode(model, device, 8 if tiny else 32, 32 if tiny else 2048)
        if device.startswith("cuda")
        else {}
    )
    return {"model": name, "params": params, "rows": rows, "profile": prof}


def categorize(name: str) -> str:
    n = name.lower()
    if "nccl" in n:
        return "communication"
    if any(s in n for s in ("gemm", "cutlass", "xmma", "nvjet", "matmul", "cublas", "_mm")):
        return "matmul"
    if any(
        s in n
        for s in (
            "flash",
            "fmha",
            "attention",
            "attn",
            "chunk_gated_delta",
            "fused_recurrent",
            "delta",
        )
    ):
        return "attention"
    if "memcpy" in n or "memset" in n:
        return "copy"
    return "elementwise and other"


def kernel_table(prof, wall: float) -> dict:
    """GPU time per category of kernel, and the share of the wall time the GPU was busy."""
    cats: dict[str, float] = {}
    kernels = []
    for e in prof.key_averages():
        t = getattr(e, "self_device_time_total", 0) or getattr(e, "self_cuda_time_total", 0)
        if (
            t <= 0
            or getattr(e, "device_type", None) is not None
            and str(e.device_type) != "DeviceType.CUDA"
            or getattr(e, "is_user_annotation", False)
            or "#" in e.key  # the optimizer's annotation spans its kernels: counted twice otherwise
        ):
            continue
        cats[categorize(e.key)] = cats.get(categorize(e.key), 0.0) + t / 1e6
        kernels.append({"name": e.key[:120], "seconds": t / 1e6, "calls": e.count})
    kernels.sort(key=lambda k: -k["seconds"])
    busy = sum(cats.values())
    return {"wall_seconds": wall, "gpu_seconds": busy, "categories": cats,
            "kernels": len(kernels), "launches": sum(k["calls"] for k in kernels), "top": kernels[:25]}  # fmt: skip


def profile_decode(model, device: str, batch: int, context: int, steps: int = 8) -> dict:
    from torch.profiler import ProfilerActivity, profile

    ids = torch.randint(1000, 100_000, (batch, context), device=device)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)
        cache, nxt = out.past_key_values, out.logits[:, -1:].argmax(-1)
        for _ in range(2):
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
        bench.sync(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            for _ in range(steps):
                out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
            bench.sync(device)
            wall = time.perf_counter() - t0
    return {"batch": batch, "context": context, "steps": steps, **kernel_table(prof, wall)}


def replay_part(device: str, tiny: bool, qwen: bool) -> dict:
    """One task of chapter 10's GRPO sampling, eight episodes in lockstep, with the GRPO model:
    the tokens generated and the time, turn by turn."""
    if not qwen:
        return {"skipped": "no --qwen"}
    from lab.customer import make_customer
    from lab.posttrain import agent as A
    from lab.posttrain import gpu as G

    name = H.GRPO_MODEL if not tiny else "Qwen/Qwen3.5-0.8B"
    tok, model = load_qwen(name, device)
    model.eval()
    task, seed = A.train_tasks(1)[0]
    group, max_tokens = (2, 32) if tiny else (8, 512)
    envs = G.episode_envs(task, make_customer(seed), group)
    bench.sync(device)
    t0 = time.perf_counter()
    runs, turns = G.rollout_group(
        model, tok, envs, [task.prompt] * group, task.max_steps, 1.0, max_tokens
    )
    bench.sync(device)
    seconds = time.perf_counter() - t0
    rows = [{"episode": i, "turn": j, "prompt_tokens": len(t.prompt_ids), "reply_tokens": len(t.reply_ids)}
            for i, ts in enumerate(turns) for j, t in enumerate(ts)]  # fmt: skip
    return {"model": name, "task": task.id, "group": group, "max_tokens": max_tokens,
            "seconds": seconds, "turns": rows, "rounds": max(len(t) for t in turns),
            "passed": sum(r.passed for r in runs)}  # fmt: skip


def train_profile_part(device: str, tiny: bool) -> dict:
    """One training step of chapter 09's main model on one GPU (bf16 autocast, Muon) in three
    settings: plain fp32 for what autocast leaves in fp32 (Muon's Newton-Schulz products), TF32
    for those, and TF32 with ``torch.compile`` as in chapter 09's run: time, MFU, and where the
    GPU time goes."""
    from torch.profiler import ProfilerActivity, profile

    from lab.pretrain.muon import make_optimizer

    cfg = (
        GPTConfig(vocab=512, d_model=64, n_layers=2, n_heads=2, max_seq=64, sdpa=True)
        if tiny
        else H.main_model()
    )
    batch, seq = (2, 64) if tiny else (16, 2048)
    dev = device.split(":")[0]
    body = {"model": cfg.to_dict(), "batch": batch, "seq": seq,
            "flops_per_token": flops_per_token(cfg, seq), "tokens": batch * seq, "settings": []}  # fmt: skip
    for name, tf32, compiled in (("fp32", False, False), ("tf32", True, False), ("tf32+compile", True, True)):  # fmt: skip
        if compiled and dev != "cuda":
            continue
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.set_float32_matmul_precision("high" if tf32 else "highest")
        torch.manual_seed(0)
        model = GPT(cfg).to(device)
        opt = make_optimizer(model, "muon", 0.02)
        fwd = torch.compile(model) if compiled else model
        x = torch.randint(0, cfg.vocab, (batch, seq), device=device)

        def step(fwd=fwd, opt=opt, x=x):
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                logits = fwd(x).logits  # the model's own forward, as in chapter 09's loop
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), x.reshape(-1))
            opt.zero_grad()
            loss.backward()
            opt.step()

        row = {"name": name, "tf32": tf32, "compile": compiled,
               "seconds": bench.timed(step, device, reps=3 if tiny else 10, warmup=3)}  # fmt: skip
        if device.startswith("cuda"):
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                bench.sync(device)
                t0 = time.perf_counter()
                for _ in range(3):
                    step()
                bench.sync(device)
                wall = time.perf_counter() - t0
            row["profile"] = {"steps": 3, **kernel_table(prof, wall)}
            t0 = time.perf_counter()
            for _ in range(3):
                opt.step()
            bench.sync(device)
            row["optimizer_seconds"] = (time.perf_counter() - t0) / 3
        body["settings"].append(row)
        del model, opt, fwd, step
        free_memory()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    return body


def sft_part(device: str, tiny: bool, qwen: bool) -> dict:
    """Chapter 10's SFT step on the customer's model (LoRA rank 16, 16 examples in micro-batches
    of two, activation checkpointing): seconds, tokens and the profile."""
    if not qwen:
        return {"skipped": "no --qwen"}
    import posttrain_gpu as PT
    from torch.profiler import ProfilerActivity, profile

    from lab.posttrain import agent as A

    name = H.CUSTOMER_MODEL if not tiny else "Qwen/Qwen3.5-0.8B"
    tok, model = load_qwen(name, device)
    params, _ = PT.with_lora(model, 16)
    opt = torch.optim.AdamW(params, lr=1e-4)
    data = [e for e, _ in A.frontier_examples(tok)]
    if tiny:  # a CPU check of the code path: short episodes fit a laptop's memory
        data = [A.Example(e.prompt[-128:], e.completion[:32]) for e in data]
    import random

    rng = random.Random(0)
    batch = 2 if tiny else 16
    model.train()

    def step(part):
        total = sum(len(e.completion) for e in part)
        opt.zero_grad()
        for i in range(len(part)):  # one episode at a time: its logits are 248,320 per token
            lp, _ = PT.logprobs(model, part[i : i + 1])
            (-lp.sum() / total).backward()
        opt.step()

    parts = [[rng.choice(data) for _ in range(batch)] for _ in range(5)]
    step(parts[0])
    times, tokens = [], []
    for part in parts[1:4]:
        bench.sync(device)
        t0 = time.perf_counter()
        step(part)
        bench.sync(device)
        times.append(time.perf_counter() - t0)
        tokens.append(sum(len(e.prompt) + len(e.completion) for e in part))
    body = {"model": name, "lora_rank": 16, "batch": batch, "seconds": times, "tokens": tokens,
            "completion_tokens": [sum(len(e.completion) for e in p) for p in parts[1:4]]}  # fmt: skip
    if device.startswith("cuda"):
        bench.sync(device)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            t0 = time.perf_counter()
            step(parts[4])
            bench.sync(device)
            wall = time.perf_counter() - t0
        body["profile"] = {"steps": 1, "tokens": sum(len(e.prompt) + len(e.completion) for e in parts[4]),
                           **kernel_table(prof, wall)}  # fmt: skip
    return body


def gpt_memory_part(device: str, tiny: bool) -> dict:
    """Peak memory of training steps of the lab's GPT against ``lab.hardware.memory.gpt_step``."""
    from lab.pretrain.muon import make_optimizer

    if tiny:
        cfg = GPTConfig(
            vocab=512,
            d_model=64,
            n_layers=2,
            n_heads=2,
            max_seq=64,
            sdpa=True,
            qk_norm=True,
            softcap=15.0,
        )
        cases = [
            ("tiny", cfg, b, ck, o)
            for b in (1, 2)
            for ck in (False, True)
            for o in ("muon", "adamw")
        ]
    else:
        cases = [(name, cfg, b, ck, "muon") for name, cfg in H.memory_models().items()
                 for b in (4, 16) for ck in (False, True)]  # fmt: skip
        cases += [(name, cfg, 4, False, "adamw") for name, cfg in H.memory_models().items()]
    rows = []
    dev = device.split(":")[0]
    for name, cfg, batch, ck, opt_kind in cases:
        seq = 64 if tiny else 2048
        try:
            torch.manual_seed(0)
            model = GPT(cfg).to(device)
            opt = make_optimizer(model, opt_kind, 0.02 if opt_kind == "muon" else 1e-4)
            x = torch.randint(0, cfg.vocab, (batch, seq), device=device)

            def loss_fn(model=model, x=x, ck=ck):
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=True):
                    return memory.forward_loss(model, x, x, ck)

            base = 0
            for _ in range(2):  # the second step: the optimizer's state exists
                if device.startswith("cuda"):
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                loss = loss_fn()
                opt.zero_grad()
                loss.backward()
                opt.step()
                del loss
            peak = torch.cuda.max_memory_allocated() if device.startswith("cuda") else 0
            state = sum(v.numel() * v.element_size() for o in opt.opts for s in o.state.values() for v in s.values()
                        if torch.is_tensor(v) and v.dim() > 0)  # fmt: skip
            saved = memory.saved_bytes(model, loss_fn)
            plan = memory.gpt_step(cfg, batch, seq, opt_kind, ck)
            rows.append({"model": name, "params": sum(p.numel() for p in model.parameters()), "batch": batch,
                         "seq": seq, "checkpointing": ck, "optimizer": opt_kind, "peak": peak,
                         "before_step": base, "optimizer_state": state,
                         "saved": saved, "plan": plan.gib(), "plan_peak": plan.peak})  # fmt: skip
            del model, opt, x
        except torch.OutOfMemoryError:
            rows.append(
                {
                    "model": name,
                    "batch": batch,
                    "checkpointing": ck,
                    "optimizer": opt_kind,
                    "oom": True,
                }
            )
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
    return {"rows": rows}


def qwen_memory_part(device: str, tiny: bool, qwen: bool) -> dict:
    """Peak memory of a fine-tuning step of the customer's model: LoRA with and without
    activation checkpointing, and full fine-tuning (fp32 master, bf16 autocast, AdamW, with
    checkpointing), at several lengths; and the saved bytes per token (the planner's input).
    Each case runs in a process of its own: in one process, every case left several GB on the
    GPU that no collection freed, and the later cases measured the earlier ones' memory too."""
    if not qwen or not device.startswith("cuda"):
        return {"skipped": "needs --qwen and a GPU"}
    rows = []
    for method, ck in (("lora", True), ("lora", False), ("full", True)):
        for seq in (1024, 2048, 4096):
            cmd = [sys.executable, __file__, "memory-case", method, str(int(ck)), str(seq)]
            run = subprocess.run(cmd, capture_output=True, text=True)
            lines = [x for x in run.stdout.splitlines() if x.startswith(CASE)]
            if lines:
                rows.append(json.loads(lines[-1][len(CASE) :]))
            else:
                rows.append({"method": method, "checkpointing": ck, "seq": seq,
                             "error": f"exit {run.returncode}: {run.stderr[-300:]}"})  # fmt: skip
            print(f"qwen-memory {method} checkpointing={ck} seq={seq}: {rows[-1]}", flush=True)
    return {"model": H.CUSTOMER_MODEL, "rows": rows}


CASE = "memory-case: "


def memory_case_main(method: str, ck: str, seq: str) -> None:
    """One case of ``qwen_memory_part``, in its own process; prints one line with the result."""
    ck_, seq_ = bool(int(ck)), int(seq)
    held = torch.cuda.memory_allocated()
    try:
        row = _qwen_memory_case(method, ck_, seq_, "cuda")
    except torch.OutOfMemoryError:
        row = {"method": method, "checkpointing": ck_, "seq": seq_, "oom": True}
    except Exception as e:  # noqa: BLE001 -- record the case
        row = {"method": method, "checkpointing": ck_, "seq": seq_,
               "error": f"{type(e).__name__}: {str(e)[:200]}"}  # fmt: skip
    row["memory_held_before"] = held
    print(CASE + json.dumps(row), flush=True)


def _qwen_memory_case(method: str, ck: bool, seq: int, device: str) -> dict:
    import posttrain_gpu as PT

    from lab.posttrain.lora import add_lora, lora_parameters

    _, model = load_qwen(H.CUSTOMER_MODEL, device)
    if method == "lora":
        add_lora(model, 16, 32.0, targets=PT.A.QWEN_TARGETS)
        params = lora_parameters(model)
    else:
        model = model.float()
        for p in model.parameters():
            p.requires_grad_(True)
        params = list(model.parameters())
    if ck:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model.train()
    opt = torch.optim.AdamW(params, lr=1e-5)
    ids = torch.randint(1000, 100_000, (1, seq), device=device)

    def loss_fn():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=ids).logits
            return torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, 1:])

    for _ in range(2):
        torch.cuda.reset_peak_memory_stats()
        loss = loss_fn()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        del loss
    peak = torch.cuda.max_memory_allocated()
    opt.zero_grad(set_to_none=True)
    saved = memory.saved_bytes(model, loss_fn)
    return {"method": method, "checkpointing": ck, "seq": seq, "peak": peak, "saved": saved,
            "params": sum(p.numel() for p in model.parameters()),
            "trainable": sum(p.numel() for p in params)}  # fmt: skip


def hw_bench(args, out: Out) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out.part("environment", lambda: environment(device))
    out.part("roofline", roofline_part, device, args.tiny)
    out.part("kernels", kernels_part, device, args.tiny)
    out.part("train-profile", train_profile_part, device, args.tiny)
    out.part("gpt-memory", gpt_memory_part, device, args.tiny)
    out.part("decode", decode_part, device, args.tiny, args.qwen)
    out.part("replay", replay_part, device, args.tiny, args.qwen)
    out.part("sft", sft_part, device, args.tiny, args.qwen)
    out.part("qwen-memory", qwen_memory_part, device, args.tiny, args.qwen)


# --- hw-multi ------------------------------------------------------------------------------------


def groups(world: int) -> dict[int, object]:
    """One process group per power of two up to the world size; every rank must create all."""
    out, w = {}, 2
    while w <= world:
        out[w] = dist.new_group(list(range(w)))
        w *= 2
    return out


def collectives_part(device: str, tiny: bool, gs: dict) -> dict:
    from lab.hardware import collectives as C

    rank = dist.get_rank()
    rows = []
    sizes = [2**p for p in (range(10, 18, 2) if tiny else range(10, 32))]
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    for w, g in gs.items():
        for size in sizes:
            for op in ("all_reduce", "reduce_scatter", "all_gather"):
                if rank < w:
                    n = size // torch.tensor([], dtype=dtype).element_size()
                    n -= n % w
                    x = torch.ones(n, device=device, dtype=dtype)
                    part = torch.empty(n // w, device=device, dtype=dtype)

                    def run(op=op, x=x, part=part, g=g):
                        if op == "all_reduce":
                            dist.all_reduce(x, group=g)
                        elif op == "reduce_scatter":
                            dist.reduce_scatter_tensor(part, x, group=g)
                        else:
                            dist.all_gather_into_tensor(x, part, group=g)

                    s = bench.timed(run, device, reps=5 if tiny else 10, warmup=3)
                    rows.append({"op": op, "world": w, "bytes": n * x.element_size(), "seconds": s})
                dist.barrier()
    ring = []
    w = max(gs)
    for size in [2**p for p in (range(10, 16, 2) if tiny else range(20, 31, 2))]:
        if rank < w:
            n = size // 2
            n -= n % w
            x = torch.ones(n, device=device, dtype=dtype)
            s = bench.timed(
                lambda x=x: C.ring_all_reduce(x, gs[w]), device, reps=3 if tiny else 5, warmup=2
            )
            ring.append({"world": w, "bytes": n * x.element_size(), "seconds": s})
        dist.barrier()
    return {"rows": rows, "ring": ring}


def ddp_part(device: str, tiny: bool, gs: dict, local: int) -> dict:
    """Tokens per second of chapter 09's model at 1 to 8 GPUs: PyTorch's DDP, the course's with
    overlapping buckets, and the course's with all buckets at the end."""
    from torch.nn.parallel import DistributedDataParallel

    from lab.hardware.parallel import DataParallel

    rank = dist.get_rank()
    cfg = (
        GPTConfig(vocab=512, d_model=64, n_layers=2, n_heads=2, max_seq=64, sdpa=True)
        if tiny
        else H.main_model()
    )
    batch, seq = (2, 64) if tiny else (8, 2048)
    dev = device.split(":")[0]
    rows = []
    worlds = {1: None, **gs}
    for w, g in worlds.items():
        for kind in ("torch", "ours", "ours-no-overlap"):
            if w == 1 and kind != "torch":
                continue
            if rank < w:
                torch.manual_seed(0)
                net = _Loss(GPT(cfg)).to(device)
                ours = None
                if w > 1 and kind == "torch":
                    net = DistributedDataParallel(
                        net, process_group=g, device_ids=[local] if dev == "cuda" else None
                    )
                elif w > 1:
                    ours = DataParallel(net, bucket_mb=25, overlap=kind == "ours", group=g)
                opt = torch.optim.AdamW(net.parameters(), lr=1e-4, fused=dev == "cuda")
                x = torch.randint(0, cfg.vocab, (batch, seq), device=device)

                def step(net=net, ours=ours, opt=opt, x=x):
                    with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                        loss = net(x)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if ours is not None:
                        ours.finish()
                    opt.step()

                s = bench.timed(step, device, reps=3 if tiny else 10, warmup=2)
                rows.append({"world": w, "kind": kind, "seconds": s, "tokens_per_gpu": batch * seq,
                             "tokens_per_second": w * batch * seq / s})  # fmt: skip
                del net, opt, ours, step
                free_memory()
            dist.barrier()
    return {"model": cfg.to_dict(), "batch_per_gpu": batch, "seq": seq, "rows": rows}


class _Loss(torch.nn.Module):
    """The GPT with its loss as the output: what DDP wraps (it needs a module that returns tensors)."""

    def __init__(self, gpt):
        super().__init__()
        self.gpt = gpt

    def forward(self, x):
        return memory.forward_loss(self.gpt, x, x)


def zero_part(device: str, tiny: bool, world: int) -> dict:
    """Memory per GPU and seconds per step of the course's ZeRO-3 against data parallelism with
    every state on every GPU, on the d26 model with AdamW, and the planner's numbers for both."""
    from lab.hardware.parallel import DataParallel, Sharded

    cfg = GPTConfig(vocab=512, d_model=64, n_layers=2, n_heads=2, max_seq=64, sdpa=True,
                    qk_norm=True, softcap=15.0) if tiny else H.memory_models()["d26"]  # fmt: skip
    batch, seq = (2, 64) if tiny else (4, 2048)
    dev = device.split(":")[0]
    rows = []
    for kind in ("data parallel", "zero-3"):
        torch.manual_seed(0)
        model = GPT(cfg).to(device)
        x = torch.randint(0, cfg.vocab, (batch, seq), device=device)
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        if kind == "data parallel":
            dp = DataParallel(model, bucket_mb=25)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

            def step(model=model, dp=dp, opt=opt, x=x):
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    loss = memory.forward_loss(model, x, x)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                dp.finish()
                opt.step()
        else:
            units = [m for b in model.blocks for m in (b.attn, b.mlp)]
            sh = Sharded(model, units, lambda ps: torch.optim.AdamW(ps, lr=1e-4))

            def step(model=model, sh=sh, x=x):
                sh.begin()
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                    loss = memory.forward_loss(model, x, x)
                loss.backward()
                sh.step()

        try:
            s = bench.timed(step, device, reps=3 if tiny else 5, warmup=2)
            peak = torch.cuda.max_memory_allocated() if dev == "cuda" else 0
            rows.append({"kind": kind, "seconds": s, "peak": peak})
        except torch.OutOfMemoryError:
            rows.append({"kind": kind, "oom": True})
        del model
        if dev == "cuda":
            torch.cuda.empty_cache()
        dist.barrier()
    plan = memory.gpt_step(cfg, batch, seq, "adamw")
    return {"model": cfg.to_dict(), "batch_per_gpu": batch, "seq": seq, "world": world, "rows": rows,
            "plan": plan.gib(), "plan_zero3": memory.zero(plan, world, 3).gib()}  # fmt: skip


def hw_multi(args, out: Out) -> None:
    d, device = P.init_dist()
    out.main = d.main
    gs = groups(d.world)
    out.part("environment-multi", lambda: environment(device))
    out.part("collectives", collectives_part, device, args.tiny, gs)
    out.part("ddp", ddp_part, device, args.tiny, gs, d.local)
    out.part("zero", zero_part, device, args.tiny, d.world)
    dist.destroy_process_group()


def main() -> None:
    if sys.argv[1:2] == ["memory-case"]:
        memory_case_main(*sys.argv[2:5])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=sorted(H.PLANS))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--data", default="")  # the launcher passes it; nothing here reads data
    ap.add_argument("--remote", default="")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument(
        "--qwen", action="store_true", help="measure the customer's model (on a GPU always)"
    )
    ap.add_argument("--parts", default="", help="comma-separated parts to run (default: all)")
    args = ap.parse_args()
    if torch.cuda.is_available():
        args.qwen = True
    out = Out(Path(args.out), args.remote, only=args.parts)
    t0 = time.time()
    {"hw-bench": hw_bench, "hw-multi": hw_multi}[args.plan](args, out)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
