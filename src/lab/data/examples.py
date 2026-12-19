"""The measurements of chapter 08, one function per figure, so that the lessons stay short.

Everything runs on a CPU in under a minute per lesson: the web sample is a recording
(``data/fixtures/08``), the customer's text comes from the generator, and the training runs of
lessons 08.7 and 08.8 are recorded.
"""

from __future__ import annotations

import functools
import json
import math

import numpy as np

from lab.core.stats import wilson
from lab.data import bpe, contamination, dedup, mix, pii, quality
from lab.data.web import DATA_DIR, customer_texts, split, web_sample

# --- 08.1 and 08.2: the tokenizer ------------------------------------------------------------

VOCABS = (256, 512, 1024, 2048, 4096, 8192, 16384)


@functools.cache
def web_split():
    return split(web_sample())


def web_train_texts() -> list[str]:
    return [d.text for d in web_split()[0]]


def web_test_texts(n: int = 200) -> list[str]:
    return [d.text for d in web_split()[1][:n]]


@functools.cache
def large_tokenizer(pattern: str = bpe.SPLIT_PATTERN) -> bpe.Tokenizer:
    """BPE with 16,384 tokens on the 8,000 training pages; its first merges are every smaller
    tokenizer of the same data."""
    return bpe.train(web_train_texts(), VOCABS[-1], pattern)


def prefix(tok: bpe.Tokenizer, vocab: int) -> bpe.Tokenizer:
    """The tokenizer of the first ``vocab - 256`` merges: BPE learned with a smaller budget."""
    return bpe.Tokenizer(tok.merges[: vocab - 256], tok.pattern)


def qwen() -> dict:
    """Qwen3.5's tokenizer on the lesson's texts (recorded, ``scripts/record_chapter08.py``)."""
    return json.loads((DATA_DIR / "qwen-tokens.json").read_text(encoding="utf-8"))


def lesson_texts() -> dict[str, list[str]]:
    """The four kinds of text lesson 08.2 counts: web pages the tokenizer never saw, the
    customer's documents, the requests of chapter 05's agent suite, and installer batches."""
    agent = [it.text for it in contamination.test_items() if it.suite == "agent"]
    return {
        "web": web_test_texts(),
        "documents": customer_texts(),
        "agent": agent,
        "batches": [pii.make_batch(s).text for s in range(20)],
    }


def pieces(tok: bpe.Tokenizer, text: str) -> list[str]:
    """The tokens of a text as strings; a token that ends inside a UTF-8 character shows its
    bytes in hex."""
    out = []
    for i in tok.encode(text):
        b = tok.vocab[i]
        try:
            out.append(b.decode("utf-8"))
        except UnicodeDecodeError:
            out.append("".join(f"<{x:02x}>" for x in b))
    return out


def draw_tokens(ax, rows: list[tuple[str, list[str]]]) -> None:
    """Each row: a label and its tokens, drawn as boxes of alternating colour; a space shows
    as an open box."""
    from lab.core import viz

    ax.set_axis_off()
    ax.set(xlim=(0, 1), ylim=(len(rows) * 2, 0))
    char = 0.0105  # width of one monospace character in axes units at this size
    for r, (label, toks) in enumerate(rows):
        ax.text(0, 2 * r + 0.3, label, fontsize=10, color=viz.TEXT_MUTED, va="center")
        x, y = 0.0, 2 * r + 1.1
        for k, t in enumerate(toks):
            shown = t.replace(" ", "\u2423").replace("\n", "\u21b5")
            if x + char * len(shown) > 1.0:
                x, y = 0.0, y + 0.75
            ax.text(
                x, y, shown, family=viz.CODE_FONT, fontsize=10, va="center",
                bbox={"boxstyle": "square,pad=0.15", "lw": 0,
                      "fc": viz.VARIANTS[1 + k % 2] + "40"},
            )  # fmt: skip
            x += char * (len(shown) + 0.6)


def n_bytes(texts: list[str]) -> int:
    return sum(len(t.encode("utf-8")) for t in texts)


def compression(tok: bpe.Tokenizer, texts: list[str]) -> float:
    return n_bytes(texts) / sum(len(tok.encode(t)) for t in texts)


def qwen_compression(kind: str, texts: list[str]) -> float:
    return n_bytes(texts) / sum(qwen()["counts"][kind])


def embedding_share(vocab: int, d_model: int, layers: int, untied: bool = True) -> float:
    """Share of a GPT's parameters in the embedding and unembedding (calculation: 12 d^2 per
    layer for attention and a 4x MLP, as nanochat counts)."""
    emb = vocab * d_model * (2 if untied else 1)
    return emb / (emb + 12 * d_model * d_model * layers)


# --- 08.3: quality --------------------------------------------------------------------------


@functools.cache
def classifier(n: int = 8000) -> quality.Classifier:
    """The classifier trained on the first ``n`` training pages."""
    return quality.train_classifier(web_split()[0][:n])


@functools.cache
def classifier_curve(sizes: tuple[int, ...] = (500, 1000, 2000, 4000, 8000)) -> list[dict]:
    """The classifier trained on more and more pages, each measured on the same 2,000 test
    pages: precision, recall and F1 of 'score >= 3'."""
    _, test = web_split()
    labels = np.array([d.edu for d in test])
    out = []
    for n in sizes:
        clf = classifier(n)
        pred = clf.keep(test)
        c = quality.counts(labels, pred)
        out.append(
            {
                "n": n,
                **c,
                "f1": quality.f1(labels, pred),
                "f1_ci": quality.f1_interval(labels, pred),
            }
        )
    return out


# --- 08.4: deduplication --------------------------------------------------------------------


def detection_curve(similarities=None, pages: int = 200) -> list[tuple[float, float, int, int]]:
    """For each target similarity (default 14 from 0.3 to 0.95): near copies of ``pages`` web
    pages, how many LSH catches. Returns (target, mean measured Jaccard, caught, n)."""
    if similarities is None:
        similarities = np.linspace(0.3, 0.95, 14)
    hasher = dedup.MinHasher()
    base = [t for t in web_train_texts() if len(t.split()) > 300][:pages]
    sigs = [hasher.signature(dedup.shingles(t)) for t in base]
    out = []
    for s in similarities:
        caught, js = 0, []
        for j, t in enumerate(base):
            copy = dedup.shingles(dedup.mutate(t, s, j))
            js.append(dedup.jaccard(dedup.shingles(t), copy))
            agree = (sigs[j] == hasher.signature(copy)).reshape(hasher.bands, hasher.rows)
            caught += bool(agree.all(1).any())
        out.append((float(s), float(np.mean(js)), caught, len(base)))
    return out


def near_duplicates(texts: list[str], hasher: dedup.MinHasher | None = None) -> dict:
    """Exact and near duplicates in a corpus: counts, clusters and the true Jaccard of each
    candidate pair."""
    hasher = hasher or dedup.MinHasher()
    exact = len(texts) - len({dedup.exact_key(t) for t in texts})
    sh = [dedup.shingles(t) for t in texts]
    pairs = hasher.candidates([hasher.signature(s) for s in sh])
    roots = dedup.clusters(len(texts), pairs)
    return {
        "docs": len(texts),
        "exact": exact,
        "pairs": len(pairs),
        "kept": len(set(roots)),
        "jaccard": sorted(dedup.jaccard(sh[a], sh[b]) for a, b in pairs),
    }


def domain_dedup() -> dict:
    """The domain text of the 40 companies under four ways of deduplicating: candidate clusters
    keep one document, unverified, as FineWeb does, with its normalization of digits to 0 and
    without; and verified at ``dedup.THRESHOLD``, with and without. Per way: kept documents by kind. For the
    unverified way also the similarity of each removed document to the one its cluster keeps."""
    from collections import Counter

    from lab.customer import make_customer

    docs = [d for seed in mix.DOMAIN_SEEDS for d in make_customer(seed).documents]
    texts = [d.text for d in docs]
    kinds = [d.kind for d in docs]
    out = {"before": Counter(kinds)}
    ways = {
        "clusters, digits as 0": (None, True),
        "clusters": (None, False),
        "verified, digits as 0": (dedup.THRESHOLD, True),
        "verified": (dedup.THRESHOLD, False),
    }
    for name, (threshold, numbers) in ways.items():
        keep = dedup.keep_one(texts, threshold=threshold, numbers=numbers)
        out[name] = Counter(kinds[i] for i in keep)
    hasher = dedup.MinHasher()
    sh = [dedup.shingles(t) for t in texts]
    roots = dedup.clusters(len(texts), hasher.candidates([hasher.signature(x) for x in sh]))
    out["removed_similarity"] = [
        (kinds[i], dedup.jaccard(sh[i], sh[r])) for i, r in enumerate(roots) if r != i
    ]
    return out


# --- 08.5: personal data --------------------------------------------------------------------


def redaction(batches: int = 100) -> dict[str, tuple[int, int]]:
    return pii.recall_by_kind([pii.make_batch(s) for s in range(batches)])


def zero_failure_n(target: float, confidence: float = 0.95) -> int:
    """How many items without a single miss show a recall of at least ``target`` (the
    one-sided bound of chapter 06)."""
    return math.ceil(math.log(1 - confidence) / math.log(target))


# --- 08.6: contamination --------------------------------------------------------------------


def planted(n: int = 13, short: bool = True) -> dict[str, dict[str, tuple[int, int]]]:
    """Per suite and kind of plant: how many planted test items the index finds."""
    items = contamination.test_items()
    index = contamination.Index(items, n, short)
    web = web_train_texts()
    out: dict[str, dict[str, tuple[int, int]]] = {}
    for suite in ("documents", "agent", "questions"):
        sub = [(k, it) for k, it in enumerate(items) if it.suite == suite]
        out[suite] = {}
        for how in contamination.PLANTS:
            hits = sum(
                index.hits(contamination.plant(web, it, how, j)).get(k, 0) > 0
                for j, (k, it) in enumerate(sub)
            )
            out[suite][how] = (hits, len(sub))
    return out


# --- 08.7 and 08.8: the recorded runs ----------------------------------------------------------------


def mix_records() -> list[mix.MixRecord]:
    return [mix.load_mix(name) for name in mix.mix_runs()]


def exposure_by_level(rec: mix.MixRecord) -> dict[int, dict]:
    """Per repetition level: mean exposure and how many canaries greedy decoding wrote out."""
    out = {}
    for level in mix.LEVELS:
        rows = [c for c in rec.canaries if c["repeats"] == level]
        k = sum(c["extracted"] for c in rows)
        out[level] = {
            "exposure": float(np.mean([c["exposure"] for c in rows])),
            "extracted": k,
            "n": len(rows),
            "ci": wilson(k, len(rows)),
        }
    return out


def web_passes(rec: mix.MixRecord) -> float:
    """How often the run went through its web text: canaries are seen ``repeats`` times this."""
    f = rec.final
    return f["trained_tokens"] * (1 - rec.domain_share) / f["web_tokens"]


def draw_mixture(axes, records: list[mix.MixRecord]) -> None:
    """Left: loss on the customer's documents during training; right: final losses by share.

    During training only the first ``eval_tiles`` windows of the customer's documents are
    scored, to keep the run fast; the diamond at the end of each curve is the final value on
    all windows, the number the right panel and the text use.
    """
    from lab.core import viz

    colors = viz.VARIANTS[: len(records)]
    for r, color in zip(records, colors):
        rows = [row for row in r.log if "customer_bpb" in row]
        steps, bpb = [row["step"] for row in rows], [row["customer_bpb"] for row in rows]
        axes[0].plot(steps, bpb, color=color, label=f"domain share {r.domain_share:.0%}")
        axes[0].plot(steps[-1], r.final["customer_bpb"], "D", color=color, mfc=viz.SURFACE, mew=1.5)
    axes[0].plot([], [], "D", color=viz.TEXT_MUTED, mfc=viz.SURFACE, mew=1.5,
                 label="after training, all windows")  # fmt: skip
    axes[0].set(yscale="log", xlabel="step", ylabel="bits per byte")
    viz.better(axes[0])
    axes[0].set_title("The customer's documents during training")
    axes[0].legend(loc="center", bbox_to_anchor=(0.62, 0.58))
    x, w = np.arange(len(records)), 0.27
    bars = {
        "web pages": [r.final["web_bpb"] for r in records],
        "customer: facts": [r.final["customer_digits"]["digit_bpb"] for r in records],
        "customer: the rest": [r.final["customer_digits"]["other_bpb"] for r in records],
    }
    for j, ((label, values), color) in enumerate(zip(bars.items(), viz.VARIANTS)):
        axes[1].bar(x + (j - 1) * w, values, w, color=color, label=label)
    axes[1].set(xticks=x, xlabel="domain share", ylabel="bits per byte", title="After 2,000 steps")
    viz.better(axes[1])
    axes[1].set_xticklabels([f"{r.domain_share:.0%}" for r in records])
    axes[1].legend()


def draw_f1_curve(ax, curve: list[dict], ref: dict) -> None:
    """F1 of the kept class against training pages, with the reference's F1 as a line."""
    from lab.core import viz

    n = [r["n"] for r in curve]
    f1 = [r["f1"] for r in curve]
    yerr = np.array([[r["f1"] - r["f1_ci"][0], r["f1_ci"][1] - r["f1"]] for r in curve]).T
    ax.errorbar(n, f1, yerr=yerr, fmt="o-", capsize=3, color=viz.VARIANTS[1])
    label = f"FineWeb-Edu classifier, about 400,000 pages: {ref['f1']:.2f}"
    viz.reference(ax, ref["f1"], label, at=0.02)
    ax.set(xscale="log", xlabel="training pages", ylabel="F1, kept class", ylim=(0, 0.8))
    viz.log_ticks(ax.xaxis, n)
    ax.set_title("The distilled filter against its teacher")
