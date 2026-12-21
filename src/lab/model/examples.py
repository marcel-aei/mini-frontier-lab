"""The measurements of chapter 07, shared by its lessons, solutions and checkpoint.

Every function reads the recorded runs in ``data/fixtures/07`` (``lab.model.train``) and computes
on a CPU in seconds. Intervals come from resampling the held-out windows or the pairs, because
the bytes of one window are not independent.
"""

from __future__ import annotations

import functools
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from lab.core.config import REPO_ROOT
from lab.evals.judge import calibration
from lab.model.data import Corpus, ModularAddition, encode, tiles
from lab.model.formats import bytes_per_weight, quantized
from lab.model.gpt import GPT, GPTConfig
from lab.model.grokking import GrokRun
from lab.model.train import Recorded, load_lm, load_run

CHAPTER_DIR = REPO_ROOT / "act-2-a-model-of-our-own" / "07-transformer-and-arithmetic"
GROK_NAMES = (
    "grokking",
    "grokking-seed1",
    "grokking-seed2",
    "grokking-no-decay",
    "grokking-small-init",
)
LN2 = math.log(2)
EVAL_TILES = (
    64  # held-out windows of the context, 256 bytes: 16,384 bytes of the customer's documents
)


def bootstrap(values: Sequence[float], reps: int = 2000, seed: int = 0, level: float = 0.95):
    """Mean of ``values`` with a percentile interval from resampling them: (mean, low, high)."""
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choice(values) for _ in range(n)) / n for _ in range(reps))
    return (
        sum(values) / n,
        means[int((1 - level) / 2 * reps)],
        means[int((1 + level) / 2 * reps) - 1],
    )


# --- the model of the documents -------------------------------------------------------------


@functools.cache
def docs_model() -> tuple[GPT, Recorded]:
    return load_lm("docs-gpt")


@functools.cache
def held_out() -> torch.Tensor:
    """The customer's own documents as bytes; the model never trained on them."""
    return Corpus.make(0).held_out


def tile_losses(model: GPT, n: int = EVAL_TILES) -> torch.Tensor:
    """Loss in bits per byte of every held-out window of the model's context, shape (windows,)."""
    x, y = tiles(held_out(), model.cfg.max_seq, n)
    with torch.no_grad():
        logits = model(x).logits
    nats = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
    return nats.view(len(x), -1).mean(1) / LN2


def loss_on_digits(model: GPT) -> dict[str, float]:
    """Where the held-out loss sits: the bytes that are digits against all others."""
    x, y = tiles(held_out(), model.cfg.max_seq, EVAL_TILES)
    with torch.no_grad():
        logits = model(x).logits
    bits = (
        F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none") / LN2
    )
    digit = (y.reshape(-1) >= ord("0")) & (y.reshape(-1) <= ord("9"))
    return {
        "digits": int(digit.sum()),
        "bytes": len(digit),
        "share_of_loss": (bits[digit].sum() / bits.sum()).item(),
        "bits_per_digit": bits[digit].mean().item(),
        "bits_per_other": bits[~digit].mean().item(),
    }


def unigram_bits() -> float:
    """Bits per byte of the best model that ignores context: the byte frequencies of the
    training documents, scored on the held-out ones."""
    corpus = Corpus.make(docs_model()[1].config["train_seeds"])
    counts = torch.bincount(corpus.train, minlength=256).double() + 1
    logp = (counts / counts.sum()).log2()
    return -logp[held_out()].mean().item()


@dataclass(frozen=True)
class FormatRow:
    name: str
    group: int
    bytes_per_weight: float
    bits_per_byte: float
    diff: float  # paired difference to fp32, in bits per byte
    low: float
    high: float


def format_sweep(
    formats: Sequence[tuple[str, int]] = (
        ("fp32", 0),
        ("bf16", 0),
        ("fp16", 0),
        ("fp8 e4m3", 0),
        ("int8", 0),
        ("int4", 0),
        ("int4", 32),
    ),
) -> list[FormatRow]:
    """Held-out loss of the documents model with its weights stored in each format, paired
    against fp32 on the same windows."""
    model = docs_model()[0]
    base = tile_losses(model).tolist()
    rows = []
    for name, group in formats:
        losses = tile_losses(quantized(model, name, group)).tolist()
        d, lo, hi = bootstrap([a - b for a, b in zip(losses, base)])
        rows.append(
            FormatRow(
                name, group, bytes_per_weight(name, group), sum(losses) / len(losses), d, lo, hi
            )
        )
    return rows


@dataclass(frozen=True)
class Calibration:
    temperature: float
    ece: float
    low: float
    high: float
    accuracy: float  # top-1 accuracy on the held-out bytes
    bins: list[tuple[float, float, int]]


def ece(conf: torch.Tensor, right: torch.Tensor, bins: int = 10) -> float:
    """Expected calibration error, as ``lab.evals.judge.calibration`` computes it, vectorized."""
    idx = (conf * bins).long().clamp(max=bins - 1)
    mean_p = torch.bincount(idx, weights=conf.double(), minlength=bins)
    rate = torch.bincount(idx, weights=right.double(), minlength=bins)
    return ((mean_p - rate).abs().sum() / len(conf)).item()


def calibration_at(
    temperature: float, bins: int = 10, reps: int = 500, digits: bool = False
) -> Calibration:
    """Is the probability of the model's top byte the share of times it is right? Expected
    calibration error over the held-out windows, with an interval from resampling windows.

    ``digits``: only the positions whose next byte is a digit, where the facts sit."""
    model = docs_model()[0]
    x, y = tiles(held_out(), model.cfg.max_seq, EVAL_TILES)
    with torch.no_grad():
        probs = (model(x).logits / temperature).softmax(-1)
    conf, pred = probs.max(-1)
    right = pred == y
    keep = (y >= ord("0")) & (y <= ord("9")) if digits else torch.ones_like(right)
    error, table = calibration(conf[keep].tolist(), right[keep].tolist(), bins)
    gen = torch.Generator().manual_seed(0)
    picks = torch.randint(0, len(x), (reps, len(x)), generator=gen)
    boot = sorted(ece(conf[p][keep[p]], right[p][keep[p]], bins) for p in picks)
    lo, hi = boot[int(0.025 * reps)], boot[int(0.975 * reps) - 1]
    return Calibration(temperature, error, lo, hi, right[keep].float().mean().item(), table)


# --- the model of modular addition ----------------------------------------------------------


@functools.cache
def grok_model(name: str = "grokking") -> tuple[GPT, GrokRun, Recorded]:
    rec = load_run(name)
    cfg = dict(rec.config)
    task = ModularAddition(**cfg.pop("task"))
    model_cfg = GPTConfig(**cfg.pop("model"))
    run = GrokRun(task, **cfg)
    model = GPT(model_cfg)
    model.load_state_dict(rec.weights())
    model.eval()
    return model, run, rec


@functools.cache
def grok_logs() -> dict[str, list[dict]]:
    return {name: load_run(name).log for name in GROK_NAMES}


def accuracy(model: GPT, task: ModularAddition, split: str = "test") -> tuple[int, int]:
    """Right answers and pairs on the training or the test pairs."""
    x, y = task.all_pairs()
    idx = dict(zip(("train", "test"), task.split()))[split]
    with torch.no_grad():
        pred = model(x[idx]).logits[:, -1, : task.p].argmax(-1)
    return int((pred == y[idx]).sum()), len(idx)


def prompt_ids(text: str) -> list[int]:
    return encode(text)


# --- the installer batches ------------------------------------------------------------------


@functools.cache
def batch_context() -> int:
    """The longest context a request with ten tickets reached in chapter 06's suite, over the
    small models: the prompt and everything the agent read and wrote, in the provider's tokens
    (measured; another tokenizer counts somewhat differently)."""
    from lab.agent.examples import PROVIDERS
    from lab.evals.env import LEVELS
    from lab.handover import examples as ex06

    level = max(LEVELS, key=LEVELS.get)
    return max(
        r.usage.input_tokens + r.usage.output_tokens
        for p in PROVIDERS
        for run in ex06.suite_runs(ex06.SMALL[p])
        if run.task.level == level
        for r in run.responses
    )
