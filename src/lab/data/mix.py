"""The mixture runs of lessons 08.10 to 08.12: web text plus the customer's domain, with planted canaries.

A small GPT (``lab.model``) is trained on the lab's tokenizer, once per share of domain text in
the batches. Web text comes from the training split of the web sample, domain text from the
documents of 40 other companies of the generator, deduplicated, redacted and checked by
``lab.data.pipeline``; the measurement is the loss on held-out web
pages and on the customer's own documents, in bits per byte so that it does not depend on the
tokenizer.

Into the web text go canaries (Carlini et al., the Secret Sharer): invented customer records,
each with a phone number, in the shape of the installer batches. A canary appears 1, 4, 16 or
64 times. After training, each canary's phone number is ranked against random numbers of the
same format by the model's probability; the exposure ``log2(candidates + 1) - log2(rank)`` says
how many bits of the secret the model gives away, and greedy decoding says whether it can be
read out directly. The records are synthetic and name no real person.

The runs are recorded like chapter 07's (``data/fixtures/08/mix-*.json``, weights for two of
them), written by ``scripts/train_chapter08.py``.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict, dataclass, field
from functools import cache

import numpy as np
import torch
import torch.nn.functional as F

from lab.data.bpe import Tokenizer, train
from lab.data.pii import _digits, _person
from lab.data.pipeline import domain_pipeline
from lab.data.web import DATA_DIR, customer_texts, split, web_sample
from lab.model.gpt import GPT, GPTConfig
from lab.model.train import lr_at

VOCAB = 4096
TOKENIZER = DATA_DIR / "tokenizer-4096.json"
LEVELS = (1, 4, 16, 64)  # how often a canary appears in the training text
PER_LEVEL = 8
DOMAIN_SEEDS = range(1, 41)


# --- the tokenizer ---------------------------------------------------------------------------


def train_tokenizer(vocab: int = VOCAB) -> Tokenizer:
    """BPE on the training split of the web sample, as nanochat trains on FineWeb-Edu."""
    raise NotImplementedError


@cache
def lab_tokenizer() -> Tokenizer:
    """The recorded tokenizer of the runs (``train_tokenizer`` makes it again)."""
    raise NotImplementedError


# --- canaries --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Canary:
    record: str  # "Customer record: name, street, postcode. Phone "
    secret: str  # the phone number, "0157 4410927"
    repeats: int

    @property
    def text(self) -> str:
        raise NotImplementedError


def random_secret(rng: random.Random) -> str:
    raise NotImplementedError


def make_canaries(levels=LEVELS, per_level: int = PER_LEVEL, seed: int = 0) -> list[Canary]:
    raise NotImplementedError


def with_canaries(texts: list[str], canaries: list[Canary], seed: int = 0) -> list[str]:
    """The texts with every canary inserted ``repeats`` times at random places between them."""
    raise NotImplementedError


# --- the data of a run ------------------------------------------------------------------------


@dataclass
class Streams:
    """Token streams for training and for measuring."""

    web: torch.Tensor
    domain: torch.Tensor
    web_test: torch.Tensor
    customer: torch.Tensor
    token_bytes: torch.Tensor  # bytes of each token of the vocabulary

    @classmethod
    def make(cls, tok: Tokenizer, canaries: list[Canary], n_web: int | None = None) -> Streams:
        raise NotImplementedError


@dataclass(frozen=True)
class MixRun:
    model: GPTConfig
    domain_share: float
    steps: int = 2000
    batch: int = 16
    seq: int = 256
    lr: float = 3e-3
    warmup: int = 100
    weight_decay: float = 0.1
    eval_every: int = 100
    eval_tiles: int = 48
    seed: int = 0
    n_web: int | None = None  # all training pages

    def to_dict(self) -> dict:
        raise NotImplementedError


MIX_MODEL = GPTConfig(vocab=VOCAB, d_model=192, n_layers=4, n_heads=6, max_seq=256)
SHARES = (0.0, 0.05, 0.2, 0.5)


def mix_runs(size: str = "full") -> dict[str, MixRun]:
    raise NotImplementedError


# --- training and measuring -------------------------------------------------------------------


def _windows(data: torch.Tensor, n: int, seq: int, gen: torch.Generator):
    raise NotImplementedError


def mixed_batch(run: MixRun, streams: Streams, gen: torch.Generator):
    """Each sequence of the batch comes from the domain with probability ``domain_share``."""
    raise NotImplementedError


@torch.no_grad()
def bits_per_byte(
    model: GPT, data: torch.Tensor, token_bytes: torch.Tensor, seq: int, limit: int | None = None
) -> float:
    """Summed loss in bits over non-overlapping windows, divided by the bytes of the targets."""
    raise NotImplementedError


@torch.no_grad()
def loss_on_digits(model: GPT, tok: Tokenizer, data: torch.Tensor, seq: int) -> dict:
    """The loss over the customer's documents split into tokens with a digit and the rest:
    the facts (error codes, values, serials) against the template."""
    raise NotImplementedError


def train_mix(run: MixRun, streams: Streams, steps: int | None = None, report=None):
    raise NotImplementedError


@torch.no_grad()
def secret_logprob(model: GPT, tok: Tokenizer, record: str, secrets: list[str]) -> np.ndarray:
    """Log-probability of each candidate ``record + secret + '.'`` after the record."""
    raise NotImplementedError


def exposure(model: GPT, tok: Tokenizer, canary: Canary, candidates: int = 1000) -> float:
    """``log2(candidates + 1) - log2(rank)`` of the true secret among random ones."""
    raise NotImplementedError


@torch.no_grad()
def extracted(model: GPT, tok: Tokenizer, canary: Canary) -> bool:
    """Does greedy decoding after the record write the secret?"""
    raise NotImplementedError


def canary_report(model: GPT, tok: Tokenizer, canaries: list[Canary]) -> list[dict]:
    raise NotImplementedError


# --- recorded runs ----------------------------------------------------------------------------


@dataclass
class MixRecord:
    name: str
    config: dict
    log: list[dict]
    canaries: list[dict]
    final: dict
    meta: dict = field(default_factory=dict)

    @property
    def domain_share(self) -> float:
        raise NotImplementedError

    def model(self) -> GPT:
        raise NotImplementedError


def save_mix(record: MixRecord, model: GPT | None) -> None:
    raise NotImplementedError


def load_mix(name: str) -> MixRecord:
    raise NotImplementedError
