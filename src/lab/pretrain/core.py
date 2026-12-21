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
    raise NotImplementedError


def bundle_dir() -> Path:
    """The eval bundle, downloaded and checked on first use."""
    raise NotImplementedError


def chance(label: str) -> float:
    raise NotImplementedError


def items(task: Task, limit: int = -1) -> list[dict]:
    """The task's items, shuffled with nanochat's seed and cut to ``limit``."""
    raise NotImplementedError


# --- prompts: the strings nanochat's templates render ------------------------------------------


def prompts(task: Task, data: list[dict], idx: int) -> list[str]:
    raise NotImplementedError


def common_length(seqs: list[list[int]], right: bool = False) -> int:
    raise NotImplementedError


def spans(task: Task, tokens: list[list[int]]) -> tuple[list[list[int]], list[int], list[int]]:
    """Token sequences and the start and end of the part that is scored in each."""
    raise NotImplementedError


@torch.no_grad()
def correct(model, encode, task: Task, data: list[dict], idx: int, max_seq: int) -> bool:
    raise NotImplementedError


def evaluate(model, encode, max_seq: int, limit: int = -1, tasks=TASKS, report=None) -> dict:
    """Accuracy and centered accuracy per task and the CORE score. ``limit``: items per task
    (nanochat uses 500 during training and all of them at the end)."""
    raise NotImplementedError


def interval(
    result: dict, other: dict | None = None, draws: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """CORE (or CORE of ``result`` minus CORE of ``other`` on the same items) with a 95 percent
    bootstrap interval: the items of every task are drawn again with replacement, the same draw
    for both models."""
    raise NotImplementedError
