"""Chapter 09 on GPUs: tokenizer and token shards, the sweep and the main run, each under a guard.

The CPU runs of the lessons and the GPU runs use the same model (``lab.model.gpt``), the same
optimizer (``lab.pretrain.muon``) and the same schedule (``lab.pretrain.schedule``). What
changes at scale is around them:

- **Tokenizer**: 32,768 tokens trained by rustbpe on FineWeb-Edu (chapter 08: equal to the
  lab's own trainer merge for merge), encoded with tiktoken for speed, with a beginning-of-
  sequence token in front of every document, as in nanochat.
- **Data**: shards of ``uint16`` tokens written once (``prep``), read in order; every rank of a
  multi-GPU run reads its own rows.
- **Model**: nanochat's shapes: width 64 times depth, heads of 128, context 2,048.
- **Precision and speed**: bfloat16 autocast, PyTorch's fused attention, ``torch.compile``.
- **Several GPUs**: DistributedDataParallel; every rank applies Muon to the averaged gradient.
- **Guard**: the loop stops on a loss that is not finite or jumps, and at a time limit derived
  from the money the run may spend; checkpoints go to the object store every ``save_every`` seconds,
  so a preempted Spot VM loses at most that much.

Plans (``PLANS``) name a machine, a time limit and what runs; ``estimate`` prices them from
``lab.core.cost.MACHINES``, at GCP or at another provider (``at``). Nothing here starts a
machine: ``scripts/gpu/ctl.py`` does (``lab.core.compute``), and only from the workflow that
the owner of the project starts by hand.
"""

from __future__ import annotations

import datetime
import json
import math
import os
import pickle
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lab.core import store
from lab.core.cost import MACHINES, machine_price
from lab.model.gpt import GPT, GPTConfig
from lab.pretrain.muon import make_optimizer
from lab.pretrain.schedule import factor
from lab.pretrain.train import Guard, Run

GPU_VOCAB = 32_768
BOS = "<|bos|>"
SEQ = 2_048
SHARD_TOKENS = 1 << 27  # 128 M tokens per shard file, 256 MB
FINEWEB_SHARDS = "https://huggingface.co/datasets/karpathy/fineweb-edu-100b-shuffle/resolve/{rev}/shard_{i:05d}.parquet"


def gpu_model(depth: int, vocab: int = GPU_VOCAB, seq: int = SEQ, **kw) -> GPTConfig:
    """nanochat's shape: width ``64 * depth`` rounded up to heads of 128."""
    width = 128 * math.ceil(64 * depth / 128)
    return GPTConfig(
        vocab=vocab,
        d_model=width,
        n_layers=depth,
        n_heads=width // 128,
        max_seq=seq,
        qk_norm=True,
        softcap=15.0,
        sdpa=True,
        rope_base=100_000.0,
        **kw,
    )


@dataclass(frozen=True)
class Plan:
    name: str
    machine: str
    hours: float  # the VM deletes itself after this long, whatever happens
    description: str
    shards: int = 0  # FineWeb-Edu shards the plan needs (prep downloads them)
    # the machine at providers other than GCP, as (where, machine); where is the key of the
    # provider's prices in lab.core.cost.MACHINES
    elsewhere: tuple[tuple[str, str], ...] = ()


PLANS = {
    "prep": Plan(  # no GPU needed: 8 CPUs, no GPU quota, fits a new project's 12 CPUs
        "prep",
        "n2-standard-8",
        2.0,
        "download FineWeb-Edu shards, train the 32,768-token tokenizer, write token shards",
        shards=121,
    ),
    "smoke": Plan(
        "smoke",
        "g2-standard-8",
        1.5,
        "CORE of GPT-2 small against its published value; 200 steps of a depth-8 model with a "
        "checkpoint, a resume and a provoked guard stop",
        elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),),
    ),
    "sweep": Plan(
        "sweep",
        "a3-highgpu-8g",
        0.75,
        "IsoFLOP sweep: five depths at three budgets, one run per GPU",
        elsewhere=(("nebius", "gpu-h100-sxm/8gpu-128vcpu-1600gb"),),
    ),
    "main": Plan(
        "main",
        "a3-highgpu-8g",
        2.5,
        "the main run on eight GPUs, size and tokens from the sweep's fit, CORE at the end",
        elsewhere=(("nebius", "gpu-h100-sxm/8gpu-128vcpu-1600gb"),),
    ),
    "evaluate": Plan(  # args: --of <main run id>
        "evaluate",
        "g2-standard-8",
        1.5,
        "the main run's evals again from its last checkpoint, on one GPU",
        elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),),
    ),
}


def at(plan: Plan, where: str) -> Plan:
    """The plan at a provider's prices: ``where`` is a GCP region or another provider's key
    in ``lab.core.cost.MACHINES``. The time limit
    stays, because the machine has as many GPUs of the same kind or faster ones."""
    if (plan.machine, where) in MACHINES:
        return plan
    machine = dict(plan.elsewhere).get(where)
    if machine is None:
        raise ValueError(f"the plan {plan.name} has no machine at {where}")
    return replace(plan, machine=machine)


def estimate(plan: Plan, region: str, spot: bool = True) -> dict:
    """The most the plan can cost: its time limit times the machine's price (a calculation)."""
    per_hour = machine_price(plan.machine, region, spot)
    return {
        "plan": plan.name,
        "machine": plan.machine,
        "region": region,
        "spot": spot,
        "usd_per_hour": per_hour,
        "max_hours": plan.hours,
        "max_usd": round(per_hour * plan.hours, 2),
    }


# a GPU that runs everything the first one runs, at least as fast (same chip, more memory)
AT_LEAST_AS_GOOD = {"H100 80GB": ("H200 141GB",)}


def on_machine(plan: Plan, machine: str, region: str) -> Plan:
    """The plan on another machine of the same GPU, or of one at least as good: the time limit
    scales with the GPUs, so that the same work fits (two H100 instead of eight: four times as
    long, the same cost; eight H200 instead of eight H100: as long, at the H200's price)."""
    if machine == plan.machine:
        return plan
    if (machine, region) not in MACHINES:
        machine_price(machine, region)  # refuses a machine without a price, with the reason
    have, want = MACHINES[(plan.machine, region)], MACHINES[(machine, region)]
    if want.gpu != have.gpu and want.gpu not in AT_LEAST_AS_GOOD.get(have.gpu, ()):
        raise ValueError(f"{machine} has {want.gpu}, the plan {plan.name} needs {have.gpu}")
    return replace(plan, machine=machine, hours=plan.hours * have.gpus / want.gpus)


def seconds_for(
    max_usd: float, plan: Plan, region: str, margin: float = 0.1, spot: bool = True
) -> float:
    """The wall-clock time a run may take so that the machine costs at most ``max_usd``."""
    per_hour = machine_price(plan.machine, region, spot)
    return max(0.0, (1 - margin) * min(plan.hours, max_usd / per_hour) * 3600)


# --- tokenizer and shards ----------------------------------------------------------------------


def train_tokenizer(texts, vocab: int = GPU_VOCAB):
    """rustbpe for training, tiktoken for encoding; ``<|bos|>`` is the last id."""
    import rustbpe
    import tiktoken

    from lab.data.bpe import SPLIT_PATTERN

    trainer = rustbpe.Tokenizer()
    trainer.train_from_iterator(texts, vocab - 1, pattern=SPLIT_PATTERN)
    ranks = {bytes(k): v for k, v in trainer.get_mergeable_ranks()}
    return tiktoken.Encoding(
        name="lab", pat_str=SPLIT_PATTERN, mergeable_ranks=ranks, special_tokens={BOS: len(ranks)}
    )


def token_bytes_of(enc) -> torch.Tensor:
    """Bytes of every token, 0 for the special one (it covers no text)."""
    out = []
    for i in range(enc.n_vocab):
        try:
            out.append(len(enc.decode_single_token_bytes(i)))
        except KeyError:
            out.append(0)
    return torch.tensor(out)


def write_shards(docs, enc, out: Path, prefix: str) -> list[Path]:
    """Documents, each after ``<|bos|>``, into files of ``SHARD_TOKENS`` uint16 tokens."""
    bos = enc.encode_single_token(BOS)
    out.mkdir(parents=True, exist_ok=True)
    paths, buf, n = [], [], 0
    for ids in enc.encode_ordinary_batch(docs, num_threads=os.cpu_count() or 8):
        buf.append(np.array([bos, *ids], dtype=np.uint16))
        n += len(ids) + 1
        if n >= SHARD_TOKENS:
            paths.append(_flush(buf, out / f"{prefix}_{len(paths):04d}.bin"))
            buf, n = [], 0
    if buf:
        paths.append(_flush(buf, out / f"{prefix}_{len(paths):04d}.bin"))
    return paths


class ShardWriter:
    """``write_shards`` for a stream of document batches, one batch in memory at a time."""

    def __init__(self, enc, out: Path, prefix: str):
        self.enc, self.out, self.prefix = enc, out, prefix
        self.bos = enc.encode_single_token(BOS)
        self.buf: list[np.ndarray] = []
        self.n = self.total = 0
        self.paths: list[Path] = []
        out.mkdir(parents=True, exist_ok=True)

    def add(self, docs: list[str]) -> None:
        for ids in self.enc.encode_ordinary_batch(docs, num_threads=os.cpu_count() or 8):
            self.buf.append(np.array([self.bos, *ids], dtype=np.uint16))
            self.n += len(ids) + 1
            self.total += len(ids) + 1
            if self.n >= SHARD_TOKENS:
                self._write()

    def _write(self) -> None:
        self.paths.append(_flush(self.buf, self.out / f"{self.prefix}_{len(self.paths):04d}.bin"))
        self.buf, self.n = [], 0

    def close(self) -> list[Path]:
        if self.buf:
            self._write()
        return self.paths


def _flush(buf: list[np.ndarray], path: Path) -> Path:
    np.concatenate(buf).tofile(path)
    return path


class ShardLoader:
    """Rows of ``seq + 1`` tokens read in order across shard files; rank ``r`` of ``w`` takes
    every ``w``-th row, so the ranks never read the same tokens."""

    def __init__(self, paths: list[Path], seq: int, rank: int = 0, world: int = 1):
        self.data = [np.memmap(p, dtype=np.uint16, mode="r") for p in paths]
        self.seq, self.rank, self.world = seq, rank, world
        self.row = 0  # global row index, shared by all ranks
        self.rows_per = [len(d) // (seq + 1) for d in self.data]

    def total_rows(self) -> int:
        return sum(self.rows_per)

    def _get(self, i: int) -> np.ndarray:
        for d, n in zip(self.data, self.rows_per, strict=True):
            if i < n:
                return d[i * (self.seq + 1) : (i + 1) * (self.seq + 1)]
            i -= n
        raise IndexError("the data are used up")

    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows = [self._get(self.row + self.rank + self.world * j) for j in range(n)]
        self.row += self.world * n
        t = torch.from_numpy(np.stack(rows).astype(np.int64))
        return t[:, :-1], t[:, 1:]

    def state(self) -> dict:
        return {"row": self.row}


# --- the distributed training loop ---------------------------------------------------------------


@dataclass
class Dist:
    rank: int = 0
    world: int = 1
    local: int = 0

    @property
    def main(self) -> bool:
        return self.rank == 0


def init_dist() -> tuple[Dist, str]:
    """Rank and device from torchrun's environment; NCCL on GPUs, gloo on a CPU (for tests)."""
    import torch.distributed as dist

    if "RANK" not in os.environ:
        return Dist(), "cuda" if torch.cuda.is_available() else "cpu"
    d = Dist(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ["LOCAL_RANK"]))
    # the ranks wait for rank 0 while it alone runs the final evals: CORE takes longer than
    # the default of ten minutes
    timeout = datetime.timedelta(hours=3)
    if torch.cuda.is_available():
        torch.cuda.set_device(d.local)
        dist.init_process_group("nccl", device_id=torch.device("cuda", d.local), timeout=timeout)
        return d, f"cuda:{d.local}"
    dist.init_process_group("gloo", timeout=timeout)
    return d, "cpu"


def upload(local: Path, remote: str | None) -> None:
    """Copy to the object store (``lab.core.store``, on any provider); without one, keep it."""
    store.upload(local, remote)


@torch.no_grad()
def val_bpb(model, loader: ShardLoader, token_bytes: torch.Tensor, rows: int, device: str) -> float:
    """Bits per byte over the first ``rows`` validation rows (the same rows every time)."""
    loader.row = 0
    x, y = loader.batch(rows)
    model.eval()
    bits, nbytes = 0.0, 0
    for i in range(0, rows, 8):
        xb, yb = x[i : i + 8].to(device), y[i : i + 8].to(device)
        with torch.autocast(device.split(":")[0], dtype=torch.bfloat16, enabled="cuda" in device):
            logits = model(xb).logits.float()
        nats = F.cross_entropy(logits.transpose(1, 2), yb, reduction="none")
        bits += float(nats.sum()) / math.log(2)
        nbytes += int(token_bytes[yb.cpu()].sum())
    model.train()
    return bits / max(1, nbytes)


def train_gpu(
    run: Run,
    train: ShardLoader,
    val: ShardLoader,
    token_bytes: torch.Tensor,
    out: Path,
    remote: str | None = None,
    guard: Guard | None = None,
    batch_per_rank: int = 16,
    save_every: float = 600.0,
    resume: dict | None = None,
    compile_model: bool = True,
    report=print,
    stop_at: int | None = None,
) -> tuple[GPT, list[dict], dict]:
    """Train ``run`` on one or more GPUs. ``run.batch`` is the global batch in rows; each rank
    computes ``batch_per_rank`` rows per micro-step and accumulates to it. ``stop_at`` ends
    early under the full run's schedule (the smoke test resumes from there)."""
    import torch.distributed as dist

    d, device = Dist(), "cuda" if torch.cuda.is_available() else "cpu"
    if dist.is_initialized():
        d = Dist(dist.get_rank(), dist.get_world_size(), int(os.environ.get("LOCAL_RANK", 0)))
        device = f"cuda:{d.local}" if torch.cuda.is_available() else "cpu"
    accum = run.batch // (batch_per_rank * d.world)
    if accum * batch_per_rank * d.world != run.batch:
        raise ValueError("the global batch must split into ranks and micro-batches")
    torch.manual_seed(run.seed)
    model = GPT(run.model).to(device)
    opt = make_optimizer(model, run.optimizer, run.lr, run.adam_lr, run.weight_decay)
    first = 0
    if resume:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        train.row, first = resume["row"], resume["step"]
    net = model
    if d.world > 1:
        net = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[d.local] if "cuda" in device else None
        )
    fwd = torch.compile(net) if compile_model and "cuda" in device else net
    guard = guard or Guard()
    amp = dict(device_type="cuda", dtype=torch.bfloat16) if "cuda" in device else None
    log, recent, best, status = [], [], math.inf, "finished"
    start = last_save = time.time()
    for step in range(first, stop_at or run.steps):
        opt.scale(factor(run.schedule, step, run.steps, run.warmup, run.decay))
        total = 0.0
        for micro in range(accum):
            x, y = train.batch(batch_per_rank)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            sync = micro == accum - 1 or d.world == 1
            ctx = net.no_sync() if (d.world > 1 and not sync) else _null()
            with ctx, torch.autocast(**amp) if amp else _null():
                logits = fwd(x).logits
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
            (loss / accum).backward()
            total += loss.item() / accum
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), run.clip)
        opt.step()
        opt.zero_grad()
        if d.world > 1:  # every rank decides on the same mean loss
            t = torch.tensor([total], device=device)
            dist.all_reduce(t)
            total = t.item() / d.world
        row = {"step": step + 1, "train_loss": round(total, 5), "lr": opt.param_groups[0]["lr"]}
        row["grad_norm"] = round(float(norm), 4)
        row["seconds"] = round(time.time() - start, 1)
        if (step + 1) % run.eval_every == 0 or step + 1 == run.steps:
            row["val_bpb"] = round(val_bpb(model, val, token_bytes, run.eval_rows, device), 5)
        if d.main:
            log.append(row)
            if "val_bpb" in row or step % 50 == 0:
                report(json.dumps(row))
        recent = (recent + [total])[-guard.window :]
        mean = sum(recent) / len(recent)
        if len(recent) == guard.window:
            best = min(best, mean)
        if not math.isfinite(total) or (step > run.warmup and mean > best + guard.spike):
            status = "diverged"
        elif guard.max_seconds and time.time() - start > guard.max_seconds:
            status = "stopped at the time limit"
        if status != "finished" or time.time() - last_save > save_every:
            if d.main:
                save_checkpoint(out, model, opt, train, step + 1, run, log, remote)
            last_save = time.time()
        if status != "finished":
            break
    summary = {"status": status, "seconds": round(time.time() - start, 1), "world": d.world}
    if d.main:
        save_checkpoint(out, model, opt, train, log[-1]["step"] if log else 0, run, log, remote)
    return model, log, summary


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def weights(state: dict) -> dict:
    """A checkpoint's weights without the prefixes of torch.compile and DistributedDataParallel."""
    out = {}
    for k, v in state.items():
        for prefix in ("_orig_mod.", "module."):
            k = k.removeprefix(prefix)
        out[k] = v
    return out


# The main run's model as published by scripts/gpu/publish.py (the revision pins the upload).
PUBLISHED = {
    "repo": "MarcelDeSutter/mini-frontier-lab-base",
    "revision": "faa10e73e0ff08fcd65bb2fff099e4514030b121",
}


class _TokenizerUnpickler(pickle.Unpickler):
    """A pickle can run any code it names. The tokenizer needs exactly one class, so every
    other name is refused: a file swapped on the hub fails instead of running."""

    def find_class(self, module: str, name: str):
        if (module, name) == ("tiktoken.core", "Encoding"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused: {module}.{name}")


def load_published(repo: str = PUBLISHED["repo"], revision: str | None = PUBLISHED["revision"]):
    """The main run's model and tokenizer as published by scripts/gpu/publish.py: ``repo`` is a
    Hugging Face model id or a local folder with the same files. Returns (model, encoding)."""
    from safetensors.torch import load_file

    folder = Path(repo)
    if not folder.is_dir():
        from huggingface_hub import snapshot_download

        folder = Path(snapshot_download(repo, revision=revision))
    cfg = GPTConfig(**json.loads((folder / "config.json").read_text()))
    model = GPT(cfg)
    model.load_state_dict(load_file(folder / "model.safetensors"))
    with open(folder / "tokenizer.pkl", "rb") as f:
        enc = _TokenizerUnpickler(f).load()
    return model.eval(), enc


def save_checkpoint(out: Path, model, opt, train: ShardLoader, step: int, run: Run, log, remote):
    out.mkdir(parents=True, exist_ok=True)
    state = {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step}
    state["row"] = train.row
    torch.save(state, out / "checkpoint.pt")
    (out / "log.json").write_text(json.dumps({"config": run.to_dict(), "log": log}))
    if remote:
        upload(out / "log.json", f"{remote}/log.json")
        upload(out / "checkpoint.pt", f"{remote.replace('/runs/', '/checkpoints/')}/checkpoint.pt")


def sweep_runs(budgets=(3e16, 1e17, 3e17), depths=(6, 8, 10, 12, 14)) -> dict[str, Run]:
    """The GPU IsoFLOP sweep: one run per GPU, global batch 128 rows of 2,048 tokens."""
    from lab.pretrain.scaling import flops_per_token

    out = {}
    for budget in budgets:
        for depth in depths:
            cfg = gpu_model(depth)
            tokens_per_step = 128 * SEQ
            steps = round(budget / (flops_per_token(cfg, SEQ) * tokens_per_step))
            run = Run(cfg, steps=max(50, steps), batch=128, seq=SEQ, warmup=40)
            out[f"gpu-iso-{budget:.0e}-d{depth}"] = replace(
                run, eval_every=max(25, steps // 8), eval_rows=256, domain_share=0.0
            )
    return out


# --- the act number ------------------------------------------------------------------------------

# The last leaderboard entry trained on FineWeb-Edu, the lab's data; later entries moved to a
# ClimbMix-based mixture (docs/state-of-the-art.md), and data change CORE at equal compute.
NANOCHAT = {
    "core": 0.2602,
    "hours": 2.76,
    "machine": "a3-highgpu-8g",
    "source": "nanochat README, time-to-GPT-2 leaderboard, entry 3 (commit 2c062aa), FineWeb-Edu",
}


def act_number(core: float, hours: float, machine: str, region: str, spot: bool = True) -> dict:
    """CORE per dollar of training: the machine hours of the training loop at the price of
    ``lab.core.cost`` (a calculation from measured hours). nanochat's entry is priced the same
    way, at the same machine and region, so that only the runs differ, not the prices."""
    per_hour = machine_price(machine, region, spot)
    ref = NANOCHAT["hours"] * machine_price(NANOCHAT["machine"], region, spot)
    usd = hours * per_hour
    return {
        "core": core,
        "usd": round(usd, 2),
        "core_per_usd": core / usd,
        "nanochat_usd": round(ref, 2),
        "nanochat_core_per_usd": NANOCHAT["core"] / ref,
        "ratio": (core / usd) / (NANOCHAT["core"] / ref),
    }


# --- pretrain or post-train: the customer's question at the end of the act --------------------

H100_BF16_FLOPS = 989e12  # dense bfloat16 peak of one H100 SXM, without sparsity
OPEN_WEIGHT = {  # predecessor of the Qwen3.5 candidates; its report states the tokens
    "name": "Qwen3-4B",
    "params": 4.0e9,
    "tokens": 36e12,
    "license": "Apache-2.0",
    "source": "Qwen3 Technical Report (arXiv 2505.09388), section 3.1 and table 7",
}


def pretraining_cost(
    params: float,
    tokens: float,
    machine: str = "a3-highgpu-8g",
    region: str = "europe-west4",
    utilization: float = 0.4,
    spot: bool = True,
) -> dict:
    """What pretraining ``params`` on ``tokens`` would cost the lab: 6 N D FLOPs, machine hours at
    ``utilization`` of the GPUs' peak, at the price of ``lab.core.cost``. A calculation, not a
    measurement: the utilization is an assumption, and attention's FLOPs are left out."""
    flops = 6 * params * tokens
    per_second = MACHINES[(machine, region)].gpus * H100_BF16_FLOPS * utilization
    hours = flops / per_second / 3600
    return {
        "flops": flops,
        "machine_hours": hours,
        "usd": hours * machine_price(machine, region, spot),
    }
