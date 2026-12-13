"""The measurements of chapter 09's lessons, from the recorded runs in ``data/fixtures/09``.

Comparisons between two runs are paired: both runs are scored on the same 256 validation
windows, and the 95 percent interval of the difference in bits per byte comes from resampling
the windows (bootstrap, 2,000 draws). That interval covers the noise of the data a model is
measured on. The noise of training itself (another seed) is measured where two seeds exist and
reported next to it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab.core import viz
from lab.pretrain import runs as R
from lab.pretrain import scaling
from lab.pretrain import train as T


def record(name: str) -> T.Record:
    return T.load(name)


def final_bpb(rec: T.Record) -> float:
    return rec.final.get("val_bpb", float("nan"))


@dataclass(frozen=True)
class Difference:
    """``a - b`` in bits per byte on the same windows, with a bootstrap interval."""

    a: str
    b: str
    diff: float
    low: float
    high: float

    @property
    def clear(self) -> bool:
        """The interval excludes zero."""
        return self.low > 0 or self.high < 0

    def __str__(self) -> str:
        return f"{self.diff:+.4f} ({self.low:+.4f} to {self.high:+.4f})"


def paired(a: T.Record, b: T.Record, draws: int = 2000, seed: int = 0) -> Difference:
    bits_a = np.array(a.final["val_window_bits"])
    bits_b = np.array(b.final["val_window_bits"])
    nbytes = np.array(a.final["val_window_bytes"])
    if not np.array_equal(nbytes, np.array(b.final["val_window_bytes"])):
        raise ValueError("the two runs were not scored on the same windows")
    diff = (bits_a.sum() - bits_b.sum()) / nbytes.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nbytes), (draws, len(nbytes)))
    boots = (bits_a[idx].sum(1) - bits_b[idx].sum(1)) / nbytes[idx].sum(1)
    low, high = np.percentile(boots, [2.5, 97.5])
    return Difference(a.name, b.name, float(diff), float(low), float(high))


# --- 09.1 optimizers ---------------------------------------------------------------------------


def optimizer_sweep() -> dict[str, list[tuple[float, T.Record]]]:
    return {
        "Muon": [(lr, record(f"opt-muon-{lr}")) for lr in R.MUON_LRS],
        "AdamW": [(lr, record(f"opt-adamw-{lr}")) for lr in R.ADAMW_LRS],
    }


def best(rows: list[tuple[float, T.Record]]) -> tuple[float, T.Record]:
    return min(rows, key=lambda r: final_bpb(r[1]))


# --- 09.2 stability and schedules ------------------------------------------------------------


def stability_sweep() -> dict[str, list[tuple[float, T.Record]]]:
    return {
        kind: [(lr, record(f"stab-{kind}-{lr}")) for lr in R.STABILITY_LRS]
        for kind in ("qk", "plain")
    }


def schedule_runs() -> dict[str, dict[int, T.Record]]:
    return {
        kind: {n: record(f"sched-{kind}-{n}") for n in R.SCHEDULE_LENGTHS}
        for kind in ("cosine", "wsd")
    }


def wsd_curve(n: int) -> tuple[list[int], list[float]]:
    """A WSD branch's validation curve: the long run up to the branch, then the branch."""
    longest = max(R.SCHEDULE_LENGTHS)
    long_rec = record(f"sched-wsd-{longest}")
    if n == longest:
        return long_rec.evals("val_bpb")
    branch = record(f"sched-wsd-{n}")
    at = branch.meta["snapshot"]
    s1, v1 = long_rec.evals("val_bpb")
    s2, v2 = branch.evals("val_bpb")
    keep = [i for i, s in enumerate(s1) if s <= at]
    return [s1[i] for i in keep] + s2, [v1[i] for i in keep] + v2


# --- 09.3 scaling ------------------------------------------------------------------------------


def iso_points(budget: float) -> list[scaling.Point]:
    out = []
    for layers, width in R.SHAPES_AT[budget]:
        rec = record(f"iso-{budget:.0e}-{layers}x{width}")
        out.append(
            scaling.Point(
                rec.name, rec.meta["size"], rec.meta["tokens"], rec.meta["flops"], final_bpb(rec)
            )
        )
    return out


def valleys(budgets=R.BUDGETS) -> list[scaling.Valley]:
    return [scaling.isoflop_valley(iso_points(b), b) for b in budgets]


def colors() -> list[str]:
    return viz.CATEGORICAL


# --- 09.1 the shape of an update -------------------------------------------------------------


def gradient_spectra(model, x, y, name: str = "blocks.1.mlp.up.weight") -> dict[str, np.ndarray]:
    """The singular values (largest first, divided by the largest) of one block matrix's
    gradient on a batch, and of the update AdamW and Muon would make from it on a first step:
    AdamW's first step is the sign of the gradient, Muon's the orthogonalized gradient."""
    import torch

    from lab.pretrain.muon import newton_schulz

    model.zero_grad(set_to_none=True)
    T._loss(model, x, y).backward()
    g = dict(model.named_parameters())[name].grad.detach().float()
    out = {}
    for label, m in (("gradient", g), ("AdamW", torch.sign(g)), ("Muon", newton_schulz(g))):
        s = torch.linalg.svdvals(m).numpy()
        out[label] = s / s[0]
    return out


# --- 09.4 experts ------------------------------------------------------------------------------


def expert_loads(rec: T.Record, tokens, seq: int = 256, rows: int = 32) -> np.ndarray:
    """The share of routed tokens each expert receives, per layer ``(layers, experts)``, over
    the first ``rows`` windows of ``tokens``."""
    import torch

    from lab.model.moe import experts

    model = rec.model()
    x = torch.as_tensor(np.asarray(tokens[: rows * seq]), dtype=torch.long).view(rows, seq)
    with torch.no_grad():
        model(x)
    loads = np.stack([m.load.numpy() for m in experts(model)])
    return loads / loads.sum(1, keepdims=True)


# --- 09.6 context ------------------------------------------------------------------------------


def recall_table() -> dict[str, list[dict]]:
    """Recorded recall per model and length (``scripts/record_chapter09.py``)."""
    import json

    return json.loads((T.RUNS_DIR / "recall.json").read_text())["models"]


def context_table() -> dict[str, dict]:
    """Recorded copy test and loss by position per model (``scripts/record_chapter09.py``)."""
    import json

    return json.loads((T.RUNS_DIR / "context.json").read_text())["models"]


def mean_interval(values, draws: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of ``values`` (one per window or trial) with a 95 percent bootstrap interval."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (draws, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def core_gpt2() -> dict:
    """The lab's CORE port on GPT-2 against nanochat's numbers (``scripts/check_core_gpt2.py``)."""
    import json

    return json.loads((T.RUNS_DIR / "core-gpt2.json").read_text())


def core_cpu() -> dict[str, dict]:
    """CORE of four CPU models on the same items (``scripts/record_chapter09.py``)."""
    import json

    return json.loads((T.RUNS_DIR / "core-cpu.json").read_text())["models"]


def position_curve(name: str, length: int = 1024) -> np.ndarray:
    """Bits per token at each eighth of the recorded windows: rows of mean, low, high."""
    p = np.array(context_table()[name]["positions"][str(length)])
    return np.array([mean_interval(p[:, j]) for j in range(p.shape[1])])


def position_rise(
    name: str, length: int = 1024, other: str | None = None
) -> tuple[float, float, float]:
    """Last quarter minus first quarter of the window, per window, with a bootstrap interval;
    with ``other``, the difference of the two models' whole-window loss on the same windows."""
    table = context_table()
    p = np.array(table[name]["positions"][str(length)])
    if other:
        return mean_interval(p.mean(1) - np.array(table[other]["positions"][str(length)]).mean(1))
    return mean_interval(p[:, -2:].mean(1) - p[:, :2].mean(1))


def contamination(path=None) -> tuple[str, dict[str, tuple[int, int]]]:
    """13-gram overlap of every CORE item with the shard's training documents: the share of items
    that share at least one 13-gram, with its 95 percent interval, and per task with any such
    item, how many share one and how many share at least half of theirs."""
    import json

    from lab.core.stats import wilson

    tasks = json.loads((path or T.RUNS_DIR / "contamination.json").read_text())["tasks"]
    k = sum(t["any"] for t in tasks.values())
    n = sum(t["with_grams"] for t in tasks.values())
    low, high = wilson(k, n)
    touched = {name: (t["any"], t["half"]) for name, t in tasks.items() if t["any"]}
    return f"{k / n:.2%} ({k}/{n}, {low:.2%} to {high:.2%})", touched


T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776}  # Student's t, two-sided 95 percent


def across_seeds(a: str, b: str, seeds=(0, 1, 2), key: str = "val_bpb") -> tuple[float, ...]:
    """``a`` minus ``b`` on the final ``key``, paired by seed: the mean over the seeds and its
    95 percent t-interval. With three seeds the interval is wide; it is honest about that."""
    diffs = np.array([_final(f"{a}-s{s}", key) - _final(f"{b}-s{s}", key) for s in seeds])
    half = T_975[len(diffs) - 1] * diffs.std(ddof=1) / np.sqrt(len(diffs))
    return float(diffs.mean()), float(diffs.mean() - half), float(diffs.mean() + half)


def _final(name: str, key: str) -> float:
    final = record(name).final
    return final["customer_digits"]["digit_bpb"] if key == "digit_bpb" else final[key]


# --- 09.8 the GPU runs -------------------------------------------------------------------------

GPU_DIR = T.RUNS_DIR / "gpu"


def gpu_run(kind: str) -> dict:
    """The recorded result of the last GPU run of a plan (``smoke`` or ``main``), as the
    workflow's collect step put it into ``data/fixtures/09/gpu/<run id>/``."""
    import json

    folder = sorted(GPU_DIR.glob(f"{kind}-*"))[-1]
    return json.loads((folder / f"{kind}.json").read_text())


def gpu_sweep() -> dict[float, list[scaling.Point]]:
    """The 15 runs of the GPU IsoFLOP sweep, grouped by budget: size as nanochat counts it
    (matrices and unembedding), tokens, compute and the final validation bits per byte."""
    import json
    import re

    out: dict[float, list[scaling.Point]] = {}
    folder = sorted(GPU_DIR.glob("sweep-*"))[-1]
    for path in sorted(folder.glob("gpu-iso-*.json")):
        budget, depth = re.search(r"iso-(.+)-d(\d+)\.json", path.name).groups()
        rec = json.loads(path.read_text())
        meta = rec["meta"]
        point = scaling.Point(
            f"d{depth}", meta["size"], meta["tokens"], meta["flops"], rec["final"]["val_bpb"]
        )
        out.setdefault(float(budget), []).append(point)
    return {b: sorted(p, key=lambda q: q.n) for b, p in sorted(out.items())}


def gpu_contamination() -> tuple[str, dict[str, tuple[int, int]]]:
    """The 13-gram check of every CORE item against all training shards of the GPU runs."""
    return contamination(GPU_DIR / "contamination.json")


def generations() -> dict:
    """Continuations of the published main-run model, recorded by
    ``scripts/record_chapter09.py --only generations``."""
    import json

    return json.loads((GPU_DIR / "generations.json").read_text())


def demo_prompts() -> dict[str, str]:
    """Four prompts for the main-run model: general knowledge from the web, the start of a
    customer manual it never saw, the same manual with a fact to copy from the context, and a
    customer's question, which a base model continues instead of answering."""
    from lab.data.web import customer_texts

    manual = customer_texts()[0]
    head = manual[: manual.index("Specifications")]
    with_error = manual[: manual.index("Error E-558")]
    return {
        "web": "An air-to-water heat pump works by",
        "manual": head + "Specifications\nRated output:",
        "copy": with_error + "Summary of the error codes\nE-656 ·",
        "question": "Customer: My Aurel HP 6 shows error E-656. What should I do?\nSupport:",
    }


def continue_prompts(model, enc, new_tokens: int = 48, **sampling) -> dict[str, str]:
    """Continuations of ``demo_prompts``: greedy by default (the most likely token each step),
    or sampled with ``temperature``, ``top_p`` and ``seed`` as in chapter 07."""
    from lab.model.generate import generate

    bos = enc.encode_single_token("<|bos|>")
    out = {}
    for name, prompt in demo_prompts().items():
        gen = generate(model, [bos, *enc.encode_ordinary(prompt)], new_tokens, **sampling)
        out[name] = enc.decode(gen.tokens)
    return out


def core_on_items(result: dict, like: dict) -> dict:
    """``result`` cut to the items ``like`` was scored on. Both runs shuffle every task with
    nanochat's seed, so a run on the first 500 items of a task is paired with the first 500 of a
    run on all of them."""
    from lab.pretrain import core

    hits = {k: v[: len(like["hits"][k])] for k, v in result["hits"].items()}
    centered = {
        k: (float(np.mean(v)) - core.chance(k) / 100) / (1 - core.chance(k) / 100)
        for k, v in hits.items()
    }
    return {"hits": hits, "centered": centered, "core": float(np.mean(list(centered.values())))}


def contamination_effect(result: dict, least: int = 30) -> tuple[dict, dict]:
    """Does reading a test help? For each task with at least ``least`` items that share half of
    their 13-grams with the GPU training data: the accuracy on those items and on the items that
    share none, each with its Wilson interval; and ``result`` cut to the clean items, for CORE."""
    import json

    from lab.core.stats import wilson

    touched = json.loads((GPU_DIR / "contamination.json").read_text())["touched"]
    rows, clean = {}, {}
    for task, hits in result["hits"].items():
        cover = dict((i, c) for i, c in touched.get(task, []))
        clean[task] = [h for i, h in enumerate(hits) if i not in cover]
        half = [h for i, h in enumerate(hits) if cover.get(i, 0) >= 0.5]
        if len(half) >= least:
            rows[task] = {
                "half": (sum(half), len(half), *wilson(sum(half), len(half))),
                "clean": (
                    sum(clean[task]),
                    len(clean[task]),
                    *wilson(sum(clean[task]), len(clean[task])),
                ),
            }
    return rows, core_on_items({"hits": clean}, {"hits": clean})


def context_compare() -> dict[str, dict]:
    """Recall rows and copy costs (mean bits per token of a passage seen before and of a new
    one, by context length) for the main run and for the CPU model continued at 1,024 tokens."""
    main = gpu_run("main")["final"]["context"]
    cpu = context_table()["ctx-base"]["repeat"]
    return {
        "main run": {
            "recall": main["recall"],
            "copy": {int(k): np.mean(v, 0) for k, v in main["repeat"].items()},
        },
        "CPU model": {
            "recall": recall_table()["ctx-base"],
            "copy": {int(k): np.mean(v, 0) for k, v in cpu.items()},
        },
    }
