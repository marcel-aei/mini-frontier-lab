"""Chapter 14's GPU run: what the workflow *Train on GPU* can start (``PLANS``) and what it
measures. Nothing here starts a machine; ``scripts/inference_gpu.py`` runs on it.

``ie-bench``, on one H100 and, shorter, on one L40S (``GROUPS``):

* ``quantize``: the customer's model rounded to every format of ``FAKE``, its error per layer
  and the distance of its predictions from the bf16 model's; writes the checkpoints of
  ``FORMATS`` for the engine;
* ``speed-<format>``: decode and prefill steps of the production engine, and the 64 recorded
  tickets one after the other on the idle GPU;
* ``eval-<format>``: chapter 05's 64 tasks, ``TRIALS`` times each;
* ``load-<format>-<scale>``: a window of the customer's traffic in real time;
* ``draft-<name>``: speculative decoding at several numbers of requests in flight;
* ``chunk-<budget>``: the same load with other token budgets per step.
"""

from __future__ import annotations

from dataclasses import replace

from lab.core.cost import H100_X1
from lab.infer.production import Config
from lab.infer.quant import Scheme
from lab.posttrain.gpu import REVISIONS
from lab.pretrain.gpu import Plan

PLANS = {
    "ie-bench": Plan("ie-bench", H100_X1, 4.0,
                     "the customer's model in a production engine: formats, drafts, loads, evals",
                     also_on=("L40S 48GB",)),
}  # fmt: skip

MODEL = "MarcelDeSutter/mini-frontier-lab-qwen-grpo"  # chapter 10's model, the customer's
BASE = "Qwen/Qwen3.5-2B"  # its base model, which has the draft head chapter 10 did not keep
REVISION = {m: REVISIONS[m] for m in (MODEL, BASE)}

# the formats the engine serves; fp8 is rounded by the engine as it loads the bf16 checkpoint
FORMATS: dict[str, Scheme | None] = {
    "bf16": None,
    "fp8": Scheme("fp8", bits=8, group=0, method="fp8"),
    "int8": Scheme("int8", bits=8, group=0),
    "int4": Scheme("int4", bits=4, group=128),
    "int4-gptq": Scheme("int4-gptq", bits=4, group=128, method="gptq"),
}
# what the quantize part rounds in memory: (weights, activations), activations with one scale per
# token as the engine's fp8 kernels take them on both GPUs
FAKE: dict[str, tuple[Scheme, str]] = {
    "int8": (Scheme("int8", 8, 0), ""),
    "int4, one scale per row": (Scheme("int4-row", 4, 0), ""),
    "int4, groups of 128": (Scheme("int4", 4, 128), ""),
    "int4, groups of 32": (Scheme("int4-32", 4, 32), ""),
    "int4 gptq, one scale per row": (Scheme("int4-row-gptq", 4, 0, "gptq"), ""),
    "int4 gptq, groups of 128": (Scheme("int4-gptq", 4, 128, "gptq"), ""),
    "fp8 weights": (Scheme("fp8", 8, 0, "fp8"), ""),
    "fp8 weights and inputs": (Scheme("fp8", 8, 0, "fp8"), "fp8"),
    "int8 weights and inputs": (Scheme("int8", 8, 0), "int8"),
}

BATCHES = (1, 4, 16, 64, 256)
CONTEXTS = (512, 4096)
PREFILLS = (64, 256, 1024, 2048, 4096, 8192)
SCALES = (8, 32, 64, 128, 256)
WINDOW = (10.0, 10.0 + 5 / 60)  # five minutes of the peak hour
LOAD_SEED = 14
TRIALS = 32
EVAL_TEMPERATURE, EVAL_TOP_K = 0.7, 50  # chapter 10's sampling (top_k: its library's default)
IN_FLIGHT = (1, 8, 64)  # requests at once in the draft parts
EVAL_LEN = 131_072  # an episode that repeats itself fills a long context, and a few of those pass
CHUNKS = (512, 2048, 16_384)  # besides the default of Config
CHUNK_SCALE = 64
DRAFTS: dict[str, dict] = {
    "none": {},
    "ngram-3": {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 4,
                "prompt_lookup_min": 2},
    "mtp-1": {"method": "mtp", "num_speculative_tokens": 1},
    "mtp-2": {"method": "mtp", "num_speculative_tokens": 2},
    "mtp-3": {"method": "mtp", "num_speculative_tokens": 3},
}  # fmt: skip


def parts(gpu: str = "") -> list[str]:
    """The parts in the order they run, the ones the lessons need most first. The L40S measures
    speed and load only: a format's answers do not depend on the card."""
    small = "L40S" in gpu
    formats = ["bf16", "fp8", "int4"] if small else ["bf16", "fp8", "int8", "int4"]
    out = ["environment", "quantize"]
    out += [f"speed-{f}" for f in [*formats, "bf16-eager"]]
    if not small:
        out += [f"eval-{f}" for f in FORMATS]
    scales = SCALES[:3] if small else SCALES
    out += [f"load-bf16-{s}" for s in scales] + [f"load-{f}-{scales[-2]}" for f in formats[1:]]
    if not small:
        out += [f"draft-{d}" for d in DRAFTS] + [f"chunk-{c}" for c in CHUNKS]
    return out


def part_seconds(part: str) -> float:
    """The time after which a part counts as hung (measured: 100 to 550 seconds). An evaluation
    waits for its longest episode, up to ``EVAL_LEN`` tokens written one after the other."""
    return 2700 if part.startswith("eval") else 1500


def config(part: str, models) -> Config:
    """The engine a part starts; ``models`` is the directory ``quantize`` wrote."""
    kind, _, rest = part.partition("-")
    fmt = "bf16"
    if kind in ("speed", "eval"):
        fmt = rest.removesuffix("-eager")
    elif kind == "load":
        fmt = rest.rpartition("-")[0]
    stored = "bf16" if fmt == "fp8" else fmt
    cfg = Config(part, f"{models}/{stored}", quantization="fp8_per_tensor" if fmt == "fp8" else "")
    if part.endswith("-eager"):
        cfg = replace(cfg, eager=True)
    if kind == "eval":
        cfg = replace(cfg, max_len=EVAL_LEN)
    if kind == "draft":
        cfg = replace(cfg, draft=DRAFTS[rest])
    if kind == "chunk":
        cfg = replace(cfg, max_batched_tokens=int(rest))
    return cfg


def load_requests(scale: float, window: tuple[float, float] = WINDOW):
    """The requests of a load part; the simulator replays the same ones."""
    from lab.serve import traffic

    return traffic.day(seed=LOAD_SEED, scale=scale, hours=window)


def tickets(n: int = 0):
    """The recorded one-ticket episodes, one after the other without the time of the tools: what
    a ticket takes on an idle GPU."""
    from lab.serve import traffic

    pools = traffic.recorded()
    shared = traffic.shared_prefix(pools["agent"])
    out = []
    for i, conv in enumerate(pools["agent"][: n or None]):
        reqs = traffic.requests_of(conv, f"agent-{i}", float(i), 1 + 977 * i, shared)
        out += [replace(r, gap=0.0) for r in reqs]
    return out


def draft_prompts(n: int, seed: int = 0) -> list[list[int]]:
    """Prompts of the customer's recorded requests, agents' turns and staff's questions in the
    proportion of one day's traffic: the model writes its own answers to them."""
    import random

    from lab.serve import traffic

    reqs = [r for r in traffic.day(seed=LOAD_SEED + 1, scale=8, hours=(10.0, 11.0))]
    random.Random(seed).shuffle(reqs)
    return [[int(t) for t in r.prompt] for r in reqs[:n]]
