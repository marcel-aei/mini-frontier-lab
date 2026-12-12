"""The CORE score (DCLM): 22 tasks of few-shot prompting, centered against chance, averaged.

nanochat's act number, and so the lab's, is the CORE score per dollar. The score comes from
the DCLM paper: 22 tasks (HellaSwag, ARC, PIQA, Winograd, LAMBADA, SQuAD and others), each
asked with a fixed number of examples in the prompt. A multiple-choice item is right when the
correct answer has the lowest mean loss among the choices; a language-modeling item is right
when greedy decoding reproduces the continuation exactly. Each task's accuracy is centered
against its random baseline, ``(acc - chance) / (1 - chance)``, and CORE is the mean of the 22
centered accuracies: 0 is chance, GPT-2 (1.5 billion parameters) scores 0.2565.

This is a port of nanochat's ``core_eval.py`` without jinja: the prompts are the same strings,
the few-shot examples are drawn with the same seeds, the subsample per task the same. The lab's
tokenizer has no beginning-of-sequence token, so prompts start with their first word.
The eval data (``eval_bundle.zip``, 26 MB) are downloaded once into the cache; they are not part
of the repository.

>>> centered(0.25, 25.0)
0.0
>>> round(centered(0.5, 25.0), 3)
0.333
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from lab.pretrain.data import cache_dir

BUNDLE_URL = "https://karpathy-public.s3.us-west-2.amazonaws.com/eval_bundle.zip"
BUNDLE_SHA256 = "90a7c19e28ee7a52b4f6e1f87658deb9fde7f63deba2379045bdb1fe9ea5d200"
GPT2_CORE = 0.256525  # GPT-2 1.5B, nanochat's target (eval_bundle/openai-community-gpt2-xl.csv)
GPT2_SMALL_CORE = 0.113891  # GPT-2 124M (openai-community-gpt2.csv)

MC, SCHEMA, LM = "multiple_choice", "schema", "language_modeling"
ANSWER = "\nAnswer: "


@dataclass(frozen=True)
class Task:
    label: str
    uri: str
    shots: int
    kind: str
    delimiter: str = " "


TASKS = (
    Task("hellaswag_zeroshot", "language_understanding/hellaswag.jsonl", 0, MC),
    Task("jeopardy", "world_knowledge/jeopardy_all.jsonl", 10, LM, ANSWER),
    Task("bigbench_qa_wikidata", "world_knowledge/bigbench_qa_wikidata.jsonl", 10, LM),
    Task("arc_easy", "world_knowledge/arc_easy.jsonl", 10, MC, ANSWER),
    Task("arc_challenge", "world_knowledge/arc_challenge.jsonl", 10, MC, ANSWER),
    Task("copa", "commonsense_reasoning/copa.jsonl", 0, MC),
    Task("commonsense_qa", "commonsense_reasoning/commonsense_qa.jsonl", 10, MC),
    Task("piqa", "commonsense_reasoning/piqa.jsonl", 10, MC, ANSWER),
    Task("openbook_qa", "commonsense_reasoning/openbook_qa.jsonl", 0, MC),
    Task("lambada_openai", "language_understanding/lambada_openai.jsonl", 0, LM),
    Task("hellaswag", "language_understanding/hellaswag.jsonl", 10, MC),
    Task("winograd", "language_understanding/winograd_wsc.jsonl", 0, SCHEMA),
    Task("winogrande", "language_understanding/winogrande.jsonl", 0, SCHEMA),
    Task(
        "bigbench_dyck_languages", "symbolic_problem_solving/bigbench_dyck_languages.jsonl", 10, LM
    ),
    Task("agi_eval_lsat_ar", "symbolic_problem_solving/agi_eval_lsat_ar.jsonl", 3, MC),
    Task("bigbench_cs_algorithms", "symbolic_problem_solving/bigbench_cs_algorithms.jsonl", 10, LM),
    Task("bigbench_operators", "symbolic_problem_solving/bigbench_operators.jsonl", 10, LM),
    Task(
        "bigbench_repeat_copy_logic",
        "symbolic_problem_solving/bigbench_repeat_copy_logic.jsonl",
        10,
        LM,
    ),
    Task("squad", "reading_comprehension/squad.jsonl", 10, LM),
    Task("coqa", "reading_comprehension/coqa.jsonl", 0, LM),
    Task("boolq", "reading_comprehension/boolq.jsonl", 10, MC, ANSWER),
    Task(
        "bigbench_language_identification",
        "language_understanding/bigbench_language_identification.jsonl",
        10,
        MC,
    ),
)


def centered(accuracy: float, chance_percent: float) -> float:
    """Accuracy rescaled so that chance is 0 and perfect is 1."""
    chance = chance_percent / 100
    return (accuracy - chance) / (1 - chance)


def bundle_dir() -> Path:
    """The eval bundle, downloaded and checked on first use."""
    root = cache_dir() / "eval_bundle"
    if not root.exists():
        zpath = cache_dir() / "eval_bundle.zip"
        zpath.parent.mkdir(parents=True, exist_ok=True)
        if not zpath.exists():
            urllib.request.urlretrieve(BUNDLE_URL, zpath)
        digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
        if digest != BUNDLE_SHA256:
            raise RuntimeError(f"eval bundle SHA-256 {digest}, expected {BUNDLE_SHA256}")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(cache_dir())
    return root


def chance(label: str) -> float:
    with open(bundle_dir() / "eval_meta_data.csv", encoding="utf-8") as f:
        return {r["Eval Task"]: float(r["Random baseline"]) for r in csv.DictReader(f)}[label]


def items(task: Task, limit: int = -1) -> list[dict]:
    """The task's items, shuffled with nanochat's seed and cut to ``limit``."""
    path = bundle_dir() / "eval_data" / task.uri
    with open(path, encoding="utf-8") as f:
        data = [json.loads(line) for line in f]
    random.Random(1337).shuffle(data)
    return data[:limit] if limit > 0 else data


# --- prompts: the strings nanochat's templates render ------------------------------------------


def prompts(task: Task, data: list[dict], idx: int) -> list[str]:
    item, d = data[idx], task.delimiter
    shots = []
    if task.shots:
        rng = random.Random(1234 + idx)
        shots = [data[i] for i in rng.sample([i for i in range(len(data)) if i != idx], task.shots)]
    if task.kind == MC:
        head = "".join(f"{s['query']}{d}{s['choices'][s['gold']]}\n\n" for s in shots)
        return [f"{head}{item['query']}{d}{c}" for c in item["choices"]]
    if task.kind == SCHEMA:
        head = "".join(
            f"{s['context_options'][s['gold']]}{d}{s['continuation']}\n\n" for s in shots
        )
        return [f"{head}{c}{d}{item['continuation']}" for c in item["context_options"]]
    head = "".join(f"{s['context'].strip()}{d}{s['continuation']}\n\n" for s in shots)
    without = f"{head}{item['context'].strip()}{d}"
    return [without.strip(), without + item["continuation"]]


def common_length(seqs: list[list[int]], right: bool = False) -> int:
    n = min(len(s) for s in seqs)
    for i in range(n):
        j = -1 - i if right else i
        if any(s[j] != seqs[0][j] for s in seqs):
            return i
    return n


def spans(task: Task, tokens: list[list[int]]) -> tuple[list[list[int]], list[int], list[int]]:
    """Token sequences and the start and end of the part that is scored in each."""
    ends = [len(t) for t in tokens]
    if task.kind == MC:  # same question, different answers: score after the common prefix
        start = common_length(tokens)
        return tokens, [start] * len(tokens), ends
    if task.kind == SCHEMA:  # different contexts, same continuation: score the common suffix
        n = common_length(tokens, right=True)
        return tokens, [e - n for e in ends], ends
    without, full = tokens
    if full[: len(without)] != without:
        raise ValueError("the prompt without the continuation must be a prefix")
    return [full], [len(without)], [len(full)]


@torch.no_grad()
def correct(model, encode, task: Task, data: list[dict], idx: int, max_seq: int) -> bool:
    tokens, starts, ends = spans(task, [encode(p) for p in prompts(task, data, idx)])
    starts = [max(1, s) for s in starts]  # no beginning-of-sequence token: the first is given
    crop = [max(0, len(t) - max_seq) for t in tokens]  # keep the end, as nanochat does
    tokens = [t[c:] for t, c in zip(tokens, crop, strict=True)]
    starts = [s - c for s, c in zip(starts, crop, strict=True)]
    ends = [e - c for e, c in zip(ends, crop, strict=True)]
    width = max(len(t) for t in tokens)
    x = torch.zeros(len(tokens), width, dtype=torch.long)
    for i, t in enumerate(tokens):
        x[i, : len(t)] = torch.tensor(t)
    device = next(model.parameters()).device
    logits = model(x.to(device)).logits.float()
    if task.kind == LM:
        s, e = starts[0], ends[0]
        return bool((logits[0, s - 1 : e - 1].argmax(-1).cpu() == x[0, s:e]).all())
    losses = F.cross_entropy(logits[:, :-1].transpose(1, 2), x[:, 1:].to(device), reduction="none")
    means = [float(losses[i, s - 1 : e - 1].mean()) for i, (s, e) in enumerate(zip(starts, ends))]
    return means.index(min(means)) == data[idx]["gold"]


def evaluate(model, encode, max_seq: int, limit: int = -1, tasks=TASKS, report=None) -> dict:
    """Accuracy and centered accuracy per task and the CORE score. ``limit``: items per task
    (nanochat uses 500 during training and all of them at the end)."""
    model.eval()
    out = {"accuracy": {}, "centered": {}, "n": {}, "hits": {}}
    for task in tasks:
        data = items(task, limit)
        right = [int(correct(model, encode, task, data, i, max_seq)) for i in range(len(data))]
        out["hits"][task.label] = right
        acc = sum(right) / len(data)
        out["accuracy"][task.label] = acc
        out["centered"][task.label] = centered(acc, chance(task.label))
        out["n"][task.label] = len(data)
        if report:
            report(task.label, acc)
    out["core"] = sum(out["centered"].values()) / len(out["centered"])
    return out


def interval(
    result: dict, other: dict | None = None, draws: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """CORE (or CORE of ``result`` minus CORE of ``other`` on the same items) with a 95 percent
    bootstrap interval: the items of every task are drawn again with replacement, the same draw
    for both models."""
    import numpy as np

    rng = np.random.default_rng(seed)
    labels = list(result["hits"])
    samples = np.zeros(draws)
    for label in labels:
        a = np.asarray(result["hits"][label], dtype=float)
        b = np.asarray(other["hits"][label], dtype=float) if other else np.zeros_like(a)
        c = chance(label) / 100
        idx = rng.integers(0, len(a), (draws, len(a)))
        samples += ((a[idx].mean(1) - c) - (b[idx].mean(1) - c if other else 0)) / (1 - c)
    samples /= len(labels)
    point = result["core"] - (other["core"] if other else 0.0)
    return point, float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))
