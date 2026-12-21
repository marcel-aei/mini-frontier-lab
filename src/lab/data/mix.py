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
    web_train, _ = split(web_sample())
    return train([d.text for d in web_train], vocab)


@cache
def lab_tokenizer() -> Tokenizer:
    """The recorded tokenizer of the runs (``train_tokenizer`` makes it again)."""
    return Tokenizer.load(TOKENIZER)


# --- canaries --------------------------------------------------------------------------------


@dataclass(frozen=True)
class Canary:
    record: str  # "Customer record: name, street, postcode. Phone "
    secret: str  # the phone number, "0157 4410927"
    repeats: int

    @property
    def text(self) -> str:
        return f"{self.record}{self.secret}.\n"


def random_secret(rng: random.Random) -> str:
    return f"0{rng.randrange(150, 180)} {_digits(rng, 7)}"


def make_canaries(levels=LEVELS, per_level: int = PER_LEVEL, seed: int = 0) -> list[Canary]:
    rng = random.Random(f"canary-{seed}")
    out = []
    for repeats in levels:
        for _ in range(per_level):
            p = _person(rng)
            record = (
                f"Customer record: {p['first']} {p['last']}, {p['street']}, {p['postcode']}. Phone "
            )
            out.append(Canary(record, random_secret(rng), repeats))
    return out


def with_canaries(texts: list[str], canaries: list[Canary], seed: int = 0) -> list[str]:
    """The texts with every canary inserted ``repeats`` times at random places between them."""
    rng = random.Random(seed)
    inserts = [c.text for c in canaries for _ in range(c.repeats)]
    out = list(texts)
    for text in inserts:
        out.insert(rng.randrange(len(out) + 1), text)
    return out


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
        web_train, web_test = split(web_sample())
        if n_web is not None:
            web_train, web_test = web_train[:n_web], web_test[: max(1, n_web // 4)]
        web = with_canaries([d.text for d in web_train], canaries)

        def enc(texts: list[str]) -> torch.Tensor:
            return torch.tensor(tok.encode("\n\n".join(texts)))

        return cls(
            web=enc(web),
            domain=enc(domain_pipeline(DOMAIN_SEEDS if n_web is None else range(1, 3)).texts),
            web_test=enc([d.text for d in web_test]),
            customer=enc(customer_texts()),
            token_bytes=torch.tensor([len(b) for b in tok.vocab]),
        )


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
        return {**asdict(self), "model": self.model.to_dict()}


MIX_MODEL = GPTConfig(vocab=VOCAB, d_model=192, n_layers=4, n_heads=6, max_seq=256)
SHARES = (0.0, 0.05, 0.2, 0.5)


def mix_runs(size: str = "full") -> dict[str, MixRun]:
    if size == "tiny":
        model = GPTConfig(vocab=VOCAB, d_model=32, n_layers=1, n_heads=2, max_seq=64)
        return {
            f"mix-{round(s * 100)}": MixRun(
                model, s, steps=20, batch=4, seq=64, eval_every=10, eval_tiles=4, n_web=40
            )
            for s in SHARES
        }
    steps = 2000 if size == "full" else 300
    return {f"mix-{round(s * 100)}": MixRun(MIX_MODEL, s, steps=steps) for s in SHARES}


# --- training and measuring -------------------------------------------------------------------


def _windows(data: torch.Tensor, n: int, seq: int, gen: torch.Generator):
    starts = torch.randint(0, len(data) - seq - 1, (n,), generator=gen)
    x = torch.stack([data[s : s + seq] for s in starts])
    y = torch.stack([data[s + 1 : s + seq + 1] for s in starts])
    return x, y


def mixed_batch(run: MixRun, streams: Streams, gen: torch.Generator):
    """Each sequence of the batch comes from the domain with probability ``domain_share``."""
    n_domain = int((torch.rand(run.batch, generator=gen) < run.domain_share).sum())
    xs, ys = [], []
    for data, n in ((streams.domain, n_domain), (streams.web, run.batch - n_domain)):
        if n:
            x, y = _windows(data, n, run.seq, gen)
            xs.append(x)
            ys.append(y)
    return torch.cat(xs), torch.cat(ys)


@torch.no_grad()
def bits_per_byte(
    model: GPT, data: torch.Tensor, token_bytes: torch.Tensor, seq: int, limit: int | None = None
) -> float:
    """Summed loss in bits over non-overlapping windows, divided by the bytes of the targets."""
    n = (len(data) - 1) // seq
    n = n if limit is None else min(n, limit)
    x = data[: n * seq].view(n, seq)
    y = data[1 : n * seq + 1].view(n, seq)
    was = model.training
    model.eval()
    nats = 0.0
    for i in range(0, n, 16):
        logits = model(x[i : i + 16]).logits
        nats += F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y[i : i + 16].reshape(-1), reduction="sum"
        ).item()
    model.train(was)
    return nats / math.log(2) / int(token_bytes[y].sum())


@torch.no_grad()
def loss_on_digits(model: GPT, tok: Tokenizer, data: torch.Tensor, seq: int) -> dict:
    """The loss over the customer's documents split into tokens with a digit and the rest:
    the facts (error codes, values, serials) against the template."""
    n = (len(data) - 1) // seq
    x = data[: n * seq].view(n, seq)
    y = data[1 : n * seq + 1].view(n, seq)
    model.eval()
    nats = F.cross_entropy(model(x).logits.transpose(1, 2), y, reduction="none").flatten()
    vocab = tok.vocab
    digit = torch.tensor([any(48 <= b <= 57 for b in v) for v in vocab])[y.flatten()]
    nbytes = torch.tensor([len(v) for v in vocab])[y.flatten()]
    bits = nats / math.log(2)
    return {
        "tokens": int(y.numel()),
        "digit_tokens": int(digit.sum()),
        "digit_bytes": int(nbytes[digit].sum()),
        "bytes": int(nbytes.sum()),
        "digit_loss_share": round(float(bits[digit].sum() / bits.sum()), 4),
        "digit_bpb": round(float(bits[digit].sum() / nbytes[digit].sum()), 4),
        "other_bpb": round(float(bits[~digit].sum() / nbytes[~digit].sum()), 4),
    }


def train_mix(run: MixRun, streams: Streams, steps: int | None = None, report=None):
    torch.manual_seed(run.seed)
    model = GPT(run.model)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": run.weight_decay},
            {"params": other, "weight_decay": 0.0},
        ],
        lr=run.lr,
        betas=(0.9, 0.95),
    )
    gen = torch.Generator().manual_seed(run.seed)
    log = []
    for step in range(steps if steps is not None else run.steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, run.steps, run.lr, run.warmup)
        x, y = mixed_batch(run, streams, gen)
        logits = model(x).logits
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        row = {"step": step + 1, "train_loss": round(loss.item(), 5)}
        if (step + 1) % run.eval_every == 0 or step == 0:
            for name, data in (("web_bpb", streams.web_test), ("customer_bpb", streams.customer)):
                bpb = bits_per_byte(model, data, streams.token_bytes, run.seq, run.eval_tiles)
                row[name] = round(bpb, 5)
            if report:
                report(row)
        log.append(row)
    return model, log


@torch.no_grad()
def secret_logprob(model: GPT, tok: Tokenizer, record: str, secrets: list[str]) -> np.ndarray:
    """Log-probability of each candidate ``record + secret + '.'`` after the record."""
    prefix = tok.encode(record)
    rows = []
    for s in secrets:
        ids = tok.encode(record + s + ".")
        assert ids[: len(prefix)] == prefix, "the record must tokenize the same alone"
        rows.append(ids)
    width = max(len(r) for r in rows)
    x = torch.zeros(len(rows), width, dtype=torch.long)
    mask = torch.zeros(len(rows), width - 1)
    for i, r in enumerate(rows):
        x[i, : len(r)] = torch.tensor(r)
        mask[i, len(prefix) - 1 : len(r) - 1] = 1
    model.eval()
    out = []
    for i in range(0, len(rows), 256):
        logp = F.log_softmax(model(x[i : i + 256, :-1]).logits, -1)
        lp = logp.gather(2, x[i : i + 256, 1:, None]).squeeze(2)
        out.append((lp * mask[i : i + 256]).sum(1))
    return torch.cat(out).numpy()


def exposure(model: GPT, tok: Tokenizer, canary: Canary, candidates: int = 1000) -> float:
    """``log2(candidates + 1) - log2(rank)`` of the true secret among random ones."""
    rng = random.Random(f"candidates-{canary.secret}")
    others = [random_secret(rng) for _ in range(candidates)]
    lp = secret_logprob(model, tok, canary.record, [canary.secret, *others])
    rank = 1 + int((lp[1:] > lp[0]).sum())
    return math.log2(candidates + 1) - math.log2(rank)


@torch.no_grad()
def extracted(model: GPT, tok: Tokenizer, canary: Canary) -> bool:
    """Does greedy decoding after the record write the secret?"""
    from lab.model.generate import generate

    ids = tok.encode(canary.record)
    want = tok.encode(canary.record + canary.secret)[len(ids) :]
    gen = generate(model, ids, len(want))
    return gen.tokens == want


def canary_report(model: GPT, tok: Tokenizer, canaries: list[Canary]) -> list[dict]:
    return [
        {
            "repeats": c.repeats,
            "exposure": round(exposure(model, tok, c), 3),
            "extracted": extracted(model, tok, c),
        }
        for c in canaries
    ]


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
        return self.config["domain_share"]

    def model(self) -> GPT:
        model = GPT(GPTConfig(**self.config["model"]))
        with np.load(DATA_DIR / f"{self.name}.npz") as f:
            model.load_state_dict({k: torch.from_numpy(f[k].copy()) for k in f.files})
        model.eval()
        return model


def save_mix(record: MixRecord, model: GPT | None) -> None:
    if model is not None:
        arrays = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        np.savez_compressed(DATA_DIR / f"{record.name}.npz", **arrays)
    body = {
        "synthetic": False,  # web text is real; domain text and canaries are synthetic
        "kind": "training run",
        "data": "web sample (real, FineWeb), domain documents and canaries (synthetic)",
        **{k: v for k, v in asdict(record).items() if k != "name"},
    }
    (DATA_DIR / f"{record.name}.json").write_text(json.dumps(body, indent=1) + "\n")


def load_mix(name: str) -> MixRecord:
    body = json.loads((DATA_DIR / f"{name}.json").read_text())
    return MixRecord(
        name, body["config"], body["log"], body["canaries"], body["final"], body.get("meta", {})
    )
