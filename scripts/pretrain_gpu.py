"""Chapter 09's GPU runs: prep, smoke, sweep and main (``lab.pretrain.gpu``).

Runs on a GPU machine that ``scripts/gpu/ctl.py`` started (``lab.core.compute``); its startup
script installs the GPU build of PyTorch and calls this script. Every result goes to the bucket under
``runs/<run id>/`` and comes into the repository through the workflow "Train on GPU"
(action ``collect``), as ``data/fixtures/09/gpu/*.json``.

    python scripts/pretrain_gpu.py prep  --data /data --remote s3://bucket/data
    python scripts/pretrain_gpu.py smoke --data /data --out /out
    python scripts/pretrain_gpu.py sweep --data /data --out /out --max-seconds 2400
    torchrun --nproc_per_node 8 scripts/pretrain_gpu.py main --depth 20 --ratio 10 ...

On a CPU, ``--tiny`` runs every step with a small model and data of its own (a test of the
code path, including two processes under torchrun with gloo).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from lab.pretrain import gpu as G
from lab.pretrain.data import REVISION
from lab.pretrain.scaling import flops_per_token, size
from lab.pretrain.train import Guard, Run


def load_enc(data: Path):
    with open(data / "tokenizer.pkl", "rb") as f:
        return pickle.load(f)


def fineweb_texts(n_shards: int, cache: Path):
    import pyarrow.parquet as pq

    for i in range(n_shards):
        path = cache / f"shard_{i:05d}.parquet"
        if not path.exists():
            url = G.FINEWEB_SHARDS.format(rev=REVISION, i=i)
            subprocess.run(["curl", "-sSfL", "-o", str(path), url], check=True)
        yield pq.read_table(path).column("text").to_pylist()


def prep(args) -> None:
    """Tokenizer on the first 2 billion characters, then every shard as tokens; the first
    shard is the validation set (the tokenizer has seen it, the model never)."""
    data = Path(args.data)
    cache = data / "parquet"
    cache.mkdir(parents=True, exist_ok=True)
    n = 2 if args.tiny else G.PLANS["prep"].shards
    vocab = 1024 if args.tiny else G.GPU_VOCAB

    def chars(limit: float):
        seen = 0
        for texts in fineweb_texts(n, cache):
            for t in texts:
                yield t
                seen += len(t)
                if seen > limit:
                    return

    t0 = time.time()
    enc = G.train_tokenizer(chars(2e7 if args.tiny else 2e9), vocab)
    with open(data / "tokenizer.pkl", "wb") as f:
        pickle.dump(enc, f)
    print(f"tokenizer: {enc.n_vocab} tokens in {time.time() - t0:.0f} s", flush=True)
    # one parquet file at a time: the texts of all of them do not fit in memory
    texts = fineweb_texts(n, cache)
    G.write_shards(next(texts), enc, data / "val", "val")  # the first file is the validation set
    writer = G.ShardWriter(enc, data / "train", "train")
    for i, docs in enumerate(texts, 1):
        writer.add(docs)
        print(f"  parquet {i}/{n - 1}: {writer.total:,} tokens", flush=True)
    paths = writer.close()
    total = sum(p.stat().st_size // 2 for p in paths)
    print(f"train: {total:,} tokens in {len(paths)} files, {time.time() - t0:.0f} s", flush=True)
    G.upload(data / "tokenizer.pkl", args.remote and f"{args.remote}/tokenizer.pkl")
    G.upload(data / "train", args.remote and f"{args.remote}/")
    G.upload(data / "val", args.remote and f"{args.remote}/")


def loaders(data: Path, seq: int, rank: int = 0, world: int = 1):
    train = G.ShardLoader(sorted((data / "train").glob("*.bin")), seq, rank, world)
    val = G.ShardLoader(sorted((data / "val").glob("*.bin")), seq)
    return train, val


def customer_eval(model, enc, seq: int, device: str) -> dict:
    """Bits per byte on the customer's documents, the facts (tokens with a digit) separately."""
    from lab.data.web import customer_texts

    bos = enc.encode_single_token(G.BOS)
    ids = []
    for t in customer_texts():
        ids += [bos, *enc.encode_ordinary(t)]
    nb = G.token_bytes_of(enc)
    digit = torch.tensor(
        [
            any(48 <= b <= 57 for b in enc.decode_single_token_bytes(i)) if nb[i] else False
            for i in range(enc.n_vocab)
        ]
    )
    n = (len(ids) - 1) // seq
    x = torch.tensor(ids[: n * seq]).view(n, seq)
    y = torch.tensor(ids[1 : n * seq + 1]).view(n, seq)
    model.eval()
    bits = []
    with torch.no_grad():
        for i in range(0, n, 4):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled="cuda" in device):
                logits = model(x[i : i + 4].to(device)).logits.float()
            nats = torch.nn.functional.cross_entropy(
                logits.transpose(1, 2), y[i : i + 4].to(device), reduction="none"
            )
            bits.append((nats / math.log(2)).flatten().cpu())
    bits = torch.cat(bits)
    yt = y.flatten()
    d = digit[yt]
    return {
        "customer_bpb": round(float(bits.sum() / nb[yt].sum()), 5),
        "digit_bpb": round(float(bits[d].sum() / nb[yt][d].sum()), 5),
        "other_bpb": round(float(bits[~d].sum() / nb[yt][~d].sum()), 5),
        "tokens": int(yt.numel()),
    }


def context_eval(model, enc, val, lengths: tuple[int, ...], n: int) -> dict:
    """Chapter 02's recall test and the copy test on the trained model (lesson 09.12 measures
    them on the CPU models, which are too small to copy)."""
    from lab.pretrain import context

    bos = enc.encode_single_token(G.BOS)
    filler = [int(t) for t in val.data[0][: 1 << 18] if t != bos]
    out = {"recall": [], "repeat": {}}
    with (
        torch.no_grad(),
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()),
    ):
        for length in lengths:
            r = context.recall(model, filler, length, n=n, tok=enc)
            out["recall"].append(r.__dict__)
            bits = context.repeat(model, filler, length, n=n)
            out["repeat"][str(length)] = bits.round(4).tolist()
            print(
                f"  recall at {length}: {r.hits}/{r.n}; repeat {bits[:, 0].mean():.2f} vs {bits[:, 1].mean():.2f} bits",
                flush=True,
            )
    return out


def core_eval(model, enc, max_seq: int, limit: int) -> dict:
    from lab.pretrain.core import evaluate

    bos = enc.encode_single_token(G.BOS)
    t0 = time.time()
    out = evaluate(
        model,
        lambda s: [bos, *enc.encode_ordinary(s)],
        max_seq,
        limit,
        report=lambda label, acc: print(f"  {label}: {acc:.4f}", flush=True),
    )
    out["seconds"] = round(time.time() - t0, 1)
    return out


def write_result(out: Path, name: str, body: dict, remote: str | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.json"
    body = {"synthetic": False, "kind": "GPU training run", **body}
    path.write_text(json.dumps(body, indent=1) + "\n")
    G.upload(path, remote and f"{remote}/{name}.json")
    print("wrote", path, flush=True)


def machine() -> dict:
    gpus = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    return {"gpus": gpus, "torch": torch.__version__, "recorded": time.strftime("%Y-%m-%d")}


def smoke(args) -> None:
    """GPT-2 small through the lab's CORE (published 0.1139), then a short run of our own
    with a checkpoint, a resume and a guard stop."""
    out, data = Path(args.out), Path(args.data)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result: dict = {"machine": machine()}
    if not args.tiny:
        from transformers import GPT2LMHeadModel, GPT2TokenizerFast

        rev = "607a30d783dfa663caf39e06633721c8d4cfcd7e"  # as scripts/check_core_gpt2.py
        hf = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", revision=rev)
        hf = hf.to(device).eval()
        tok = GPT2TokenizerFast.from_pretrained("openai-community/gpt2", revision=rev)

        class Wrap(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m

            def forward(self, x):
                return self.m(x)

        from lab.pretrain.core import evaluate

        t0 = time.time()
        res = evaluate(Wrap(hf), lambda s: [50256, *tok.encode(s)], 1024, args.core_limit)
        res["seconds"] = round(time.time() - t0, 1)
        result["gpt2_core"] = res
        print(f"GPT-2 small CORE {res['core']:.4f} (published 0.1139)", flush=True)
    enc = load_enc(data)
    nb = G.token_bytes_of(enc)
    train, val = loaders(data, 512 if args.tiny else G.SEQ)
    depth = 2 if args.tiny else 8
    cfg = G.gpu_model(depth, vocab=enc.n_vocab, seq=train.seq)
    run = Run(
        cfg,
        steps=40 if args.tiny else 200,
        batch=8 if args.tiny else 32,
        seq=train.seq,
        warmup=5,
        eval_every=20 if args.tiny else 100,
        eval_rows=8 if args.tiny else 64,
    )
    t0 = time.time()
    model, log, s = G.train_gpu(
        run,
        train,
        val,
        nb,
        out / "smoke",
        args.remote,
        batch_per_rank=run.batch,
        compile_model=not args.tiny,
        stop_at=run.steps // 2,
    )
    state = torch.load(out / "smoke" / "checkpoint.pt", weights_only=False)
    train2, _ = loaders(data, train.seq)
    model, log2, s2 = G.train_gpu(
        run,
        train2,
        val,
        nb,
        out / "smoke",
        args.remote,
        batch_per_rank=run.batch,
        resume=state,
        compile_model=not args.tiny,
    )
    tokens = run.steps * run.batch * run.seq
    seconds = time.time() - t0
    flops = flops_per_token(cfg, run.seq) * tokens
    result["run"] = {
        "config": run.to_dict(),
        "log": log + log2,
        "tokens_per_second": tokens / seconds,
        "model_flops_per_second": flops / seconds,
        "resumed_at": state["step"],
    }
    # the guard: a time limit of one second must stop the next run at once
    _, _, s3 = G.train_gpu(
        run,
        train2,
        val,
        nb,
        out / "guard",
        None,
        Guard(max_seconds=1.0),
        batch_per_rank=run.batch,
        compile_model=False,
    )
    result["guard"] = s3["status"]
    print(f"guard: {s3['status']}; {tokens / seconds:,.0f} tokens/s", flush=True)
    write_result(out, "smoke", result, args.remote)


def sweep(args) -> None:
    """One run per GPU at a time: a process per GPU, each taking the next run of the plan."""
    runs = G.sweep_runs()
    if args.tiny:
        runs = dict(list(runs.items())[:2])
    if args.only:
        runs = {k: v for k, v in runs.items() if k == args.only}
        return single(args, args.only, runs[args.only])
    gpus = max(1, torch.cuda.device_count())
    queue = sorted(runs, key=lambda k: -runs[k].steps * size(runs[k].model))
    procs: dict[int, subprocess.Popen] = {}
    start = time.time()
    while queue or procs:
        for g in range(gpus):
            p = procs.get(g)
            if p is not None and p.poll() is not None:
                procs.pop(g)
            if g not in procs and queue:
                name = queue.pop(0)
                left = args.max_seconds - (time.time() - start)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g)}
                cmd = [
                    sys.executable,
                    __file__,
                    "sweep",
                    "--only",
                    name,
                    "--data",
                    args.data,
                    "--out",
                    args.out,
                    "--max-seconds",
                    str(max(60, left)),
                    *(["--tiny"] if args.tiny else []),
                ]
                if args.remote:
                    cmd += ["--remote", args.remote]
                procs[g] = subprocess.Popen(cmd, env=env)
        time.sleep(5)


def single(args, name: str, run: Run) -> None:
    data, out = Path(args.data), Path(args.out)
    enc = load_enc(data)
    if args.tiny:
        run = replace(
            run,
            model=G.gpu_model(2, vocab=enc.n_vocab, seq=512),
            seq=512,
            steps=10,
            batch=4,
            eval_every=5,
            eval_rows=4,
        )
    else:
        run = replace(run, model=replace(run.model, vocab=enc.n_vocab))
    train, val = loaders(data, run.seq)
    nb = G.token_bytes_of(enc)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, log, s = G.train_gpu(
        run,
        train,
        val,
        nb,
        out / name,
        args.remote,
        Guard(max_seconds=args.max_seconds),
        batch_per_rank=min(run.batch, 32),
        compile_model=not args.tiny,
    )
    final = {
        "val_bpb": G.val_bpb(model, val, nb, max(run.eval_rows, 4 if args.tiny else 512), device)
    }
    final.update(customer_eval(model, enc, run.seq, device))
    tokens = (log[-1]["step"] if log else 0) * run.batch * run.seq
    meta = {
        **machine(),
        "status": s["status"],
        "seconds": s["seconds"],
        "tokens": tokens,
        "size": size(run.model),
        "flops": flops_per_token(run.model, run.seq) * tokens,
    }
    write_result(
        out, name, {"config": run.to_dict(), "log": log, "final": final, "meta": meta}, args.remote
    )


def final_evals(model, enc, run: Run, val, nb, device: str, tiny: bool) -> dict:
    """The main run's evals: validation bits per byte, the customer's text, context, CORE."""
    final = {"val_bpb": G.val_bpb(model, val, nb, 8 if tiny else 1024, device)}
    final.update(customer_eval(model, enc, run.seq, device))
    lengths = (128, 256) if tiny else (256, 512, 1024, 2048)
    final["context"] = context_eval(model, enc, val, lengths, 4 if tiny else 64)
    final["core"] = core_eval(model, enc, run.seq, 16 if tiny else -1)
    return final


def evaluate(args) -> None:
    """The main run's evals again, from its last checkpoint in the store, on one GPU: for a run
    whose training finished but whose evals did not. Writes main.json next to the main run's
    other results, so that collect and publish find it under the main run's id."""
    from lab.core import store

    _, device = G.init_dist()
    data, out = Path(args.data), Path(args.out) / "evaluate"
    enc = load_enc(data)
    bucket = args.remote.split("/runs/")[0]
    store.fetch(f"{bucket}/checkpoints/{args.of}/checkpoint.pt", out / "checkpoint.pt")
    store.fetch(f"{bucket}/runs/{args.of}/log.json", out / "log.json")
    record = json.loads((out / "log.json").read_text())
    run, log = Run.from_dict(record["config"]), record["log"]
    model = G.GPT(run.model).to(device)
    state = torch.load(out / "checkpoint.pt", map_location=device, weights_only=False)
    model.load_state_dict(G.weights(state["model"]))
    model.eval()
    _, val = loaders(data, run.seq)
    final = final_evals(model, enc, run, val, G.token_bytes_of(enc), device, args.tiny)
    tokens = (log[-1]["step"] if log else 0) * run.batch * run.seq
    meta = {
        **machine(),
        "status": "finished; evals from the last checkpoint",
        "train_seconds": log[-1].get("seconds") if log else None,  # since the last resume
        "world": 8,
        "tokens": tokens,
        "size": size(run.model),
        "flops": flops_per_token(run.model, run.seq) * tokens,
        "evaluated_by": args.remote.rsplit("/", 1)[-1],
    }
    body = {"config": run.to_dict(), "log": log, "final": final, "meta": meta}
    write_result(out, "main", body, f"{bucket}/runs/{args.of}")


def main_run(args) -> None:
    d, device = G.init_dist()
    data, out = Path(args.data), Path(args.out)
    enc = load_enc(data)
    if args.tiny:
        cfg = G.gpu_model(2, vocab=enc.n_vocab, seq=512)
        steps, batch = 12, 8
    else:
        cfg = G.gpu_model(args.depth, vocab=enc.n_vocab)
        batch = args.batch_rows
        steps = round(args.ratio * size(cfg) / (batch * cfg.max_seq))
    run = Run(
        cfg,
        steps=steps,
        batch=batch,
        seq=cfg.max_seq,
        warmup=40,
        decay=args.decay,
        eval_every=max(5, steps // 20),
        eval_rows=8 if args.tiny else 256,
        domain_share=0.0,
    )
    train, val = loaders(data, run.seq, d.rank, d.world)
    nb = G.token_bytes_of(enc)
    per_rank = 4 if args.tiny else args.batch_per_rank
    t0 = time.time()
    model, log, s = G.train_gpu(
        run,
        train,
        val,
        nb,
        out / "main",
        args.remote,
        Guard(max_seconds=args.max_seconds),
        batch_per_rank=per_rank,
        compile_model=not args.tiny,
    )
    if d.main:
        train_seconds = time.time() - t0
        final = final_evals(model, enc, run, val, nb, device, args.tiny)
        tokens = (log[-1]["step"] if log else 0) * run.batch * run.seq
        meta = {
            **machine(),
            "status": s["status"],
            "train_seconds": round(train_seconds, 1),
            "world": d.world,
            "tokens": tokens,
            "size": size(cfg),
            "flops": flops_per_token(cfg, run.seq) * tokens,
        }
        write_result(
            out,
            "main",
            {"config": run.to_dict(), "log": log, "final": final, "meta": meta},
            args.remote,
        )
    if d.world > 1:
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("plan", choices=["prep", "smoke", "sweep", "main", "evaluate"])
    p.add_argument("--data", default="/data")
    p.add_argument("--out", default="/out")
    p.add_argument(
        "--remote",
        default=None,
        help="store prefix (s3://...) for results and checkpoints, lab.core.store",
    )
    p.add_argument("--max-seconds", type=float, default=3600.0)
    p.add_argument("--tiny", action="store_true")
    p.add_argument("--only", default=None)
    p.add_argument("--core-limit", type=int, default=500)
    p.add_argument("--depth", type=int, default=20)
    p.add_argument("--ratio", type=float, default=10.0)
    p.add_argument("--of", default="", help="evaluate: the run id of the main run")
    p.add_argument("--decay", type=float, default=0.4)
    p.add_argument("--batch-rows", type=int, default=256)  # 256 x 2,048 = 524,288 tokens
    p.add_argument("--batch-per-rank", type=int, default=16)
    args = p.parse_args()
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    np.random.seed(0)
    plans = {"prep": prep, "smoke": smoke, "sweep": sweep, "main": main_run, "evaluate": evaluate}
    plans[args.plan](args)


if __name__ == "__main__":
    main()
