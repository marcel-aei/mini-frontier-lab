"""Tests for lab.data: tokenizer, quality, deduplication, personal data, contamination, mixtures."""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import pytest
import rustbpe
import torch

from lab.data import bpe, contamination, dedup, mix, pii, quality
from lab.data.web import DATA_DIR, split, web_sample

# --- the web sample ---------------------------------------------------------------------------


def test_the_web_sample_is_the_recorded_draw():
    docs = web_sample()
    meta = json.loads((DATA_DIR / "web-sample.meta.json").read_text())
    assert len(docs) == meta["n_docs"] == 10_000 and meta["synthetic"] is False
    assert len({d.id for d in docs}) == len(docs)
    assert all(len(d.text) <= meta["max_chars"] and 0 <= d.score <= 5 for d in docs)
    train, test = split(docs)
    assert (
        len(train) == 8_000
        and len(test) == 2_000
        and not {d.id for d in train} & {d.id for d in test}
    )


# --- BPE -------------------------------------------------------------------------------------


def test_bpe_round_trips_any_text():
    tok = bpe.train(["the heat pump, the heat, 1234 Wärme"] * 3, 300)
    for text in ("the heat", "Wärmepumpe 42 °C", "", "😀 emoji\n\ttabs"):
        assert tok.decode(tok.encode(text)) == text


def test_naive_and_incremental_training_agree():
    text = " ".join(d.text for d in web_sample(20))
    assert bpe.train_naive(text, 330).merges == bpe.train([text], 330).merges


def test_bpe_equals_rustbpe():
    texts = [d.text for d in web_sample(300)]
    mine = bpe.train(texts, 1024)
    ref = rustbpe.Tokenizer()
    ref.train_from_iterator(iter(texts), 1024, pattern=bpe.SPLIT_PATTERN)
    theirs = bpe.Tokenizer.from_ranks(ref.get_mergeable_ranks(), bpe.SPLIT_PATTERN)
    assert mine.merges == theirs.merges
    assert mine.encode(texts[-1]) == ref.encode(texts[-1])


def test_ties_go_to_the_smaller_pair():
    tok = bpe.train_naive("low lower lowest newest widest", 260)
    assert [tok.vocab[256 + i] for i in range(4)] == [b"es", b"lo", b"est", b"low"]


def test_the_split_pattern_keeps_tokens_inside_chunks():
    assert bpe.chunks("E-822 costs 12345") == ["E", "-", "822", " costs", " ", "123", "45"]
    assert bpe.chunks("4821", bpe.SPLIT_DIGITS) == ["4", "8", "2", "1"]


def test_a_prefix_of_the_merges_is_a_smaller_tokenizer():
    tok = bpe.Tokenizer.load(mix.TOKENIZER)  # the recorded one, without the rest of lab.data.mix
    assert tok.vocab_size == mix.VOCAB
    small = bpe.Tokenizer(tok.merges[:256], tok.pattern)
    text = "The warranty covers five years."
    assert len(small.encode(text)) >= len(tok.encode(text))
    assert small.decode(small.encode(text)) == text


# --- quality ---------------------------------------------------------------------------------


def test_the_reference_numbers_follow_from_the_confusion_matrix():
    ref = quality.reference_binary()
    assert ref["n"] == 46_867 and ref["positives"] == 3407 + 807 + 125
    assert round(ref["f1"], 2) == 0.68 and round(ref["f1_macro"], 2) == 0.83


def test_features_are_unit_length_and_f1_is_the_textbook_formula():
    idx, val = quality.features("Heat pumps move heat from outside air into the house.")
    assert len(idx) == len(val) and abs(float(np.linalg.norm(val)) - 1) < 1e-5
    labels = np.array([1, 1, 1, 0, 0, 0], bool)
    pred = np.array([1, 1, 0, 1, 0, 0], bool)
    assert quality.f1(labels, pred) == pytest.approx(2 * 2 / (2 * 2 + 1 + 1))


def test_the_classifier_learns_something():
    train, test = split(web_sample(3000))
    clf = quality.train_classifier(train)
    labels = np.array([d.edu for d in test])
    pred = clf.keep(test)
    base = labels.mean()
    precision = (labels & pred).sum() / max(1, pred.sum())
    assert precision > 2 * base  # kept pages are enriched in the judge's pages


# --- deduplication ---------------------------------------------------------------------------


def test_minhash_agreement_estimates_jaccard():
    text = web_sample(50)[10].text
    hasher = dedup.MinHasher(bands=50, rows=10)
    for s in (0.3, 0.6, 0.9):
        a, b = dedup.shingles(text), dedup.shingles(dedup.mutate(text, s, 1))
        agree = float((hasher.signature(a) == hasher.signature(b)).mean())
        assert agree == pytest.approx(dedup.jaccard(a, b), abs=0.1)


def test_mutate_reaches_its_target_and_exact_keys_ignore_formatting():
    text = web_sample(50)[3].text
    for s in (0.4, 0.8):
        j = dedup.jaccard(dedup.shingles(text), dedup.shingles(dedup.mutate(text, s, 0)))
        assert s - 0.05 < j <= s
    assert dedup.exact_key("Hello,  World!") == dedup.exact_key("hello world")


def test_candidates_and_clusters():
    texts = [d.text for d in web_sample(30)]
    texts.append(dedup.mutate(texts[0], 0.95, 0))
    keep = dedup.keep_one(texts)
    assert len(keep) == 30 and 30 not in keep
    assert dedup.keep_one(texts, threshold=None) == keep  # a real copy goes either way
    assert dedup.keep_one(texts, threshold=1.01) == list(range(31))  # only proposed, never removed
    assert dedup.normalize("Error E-822 at 41 bar", numbers=True) == [
        "error",
        "e",
        "000",
        "at",
        "00",
        "bar",
    ]
    assert dedup.collision_probability(0.0) == 0 and dedup.collision_probability(1.0) == 1


def test_the_pipeline_keeps_the_facts_and_redacts_the_tickets():
    from lab.data.pipeline import domain_pipeline

    out = domain_pipeline(range(1, 4))
    kept, before = out.report["by_kind"]["ticket"]
    assert kept == before  # tickets differ in their facts, so none is a copy
    assert all("[SERIAL]" in t for t, k in zip(out.texts, out.kinds) if k == "ticket")
    assert out.report["by_kind"]["policy"][0] < out.report["by_kind"]["policy"][1]


# --- personal data -----------------------------------------------------------------------------


def test_the_ground_truth_marks_the_personal_data():
    batch = pii.make_batch(3)
    for span in batch.spans:
        text = batch.text[span.start : span.end]
        assert text.strip() == text and text
    assert len(batch.values("email")) == 6 and all("@" in e for e in batch.values("email"))
    assert pii.make_batch(3) == batch  # seeded
    other = pii.make_batch(3, names=(pii.OTHER_FIRST, pii.OTHER_LAST))
    assert not set(other.values("name")) & set(batch.values("name"))
    assert all(d in t for _, t, d in pii.FORMAT_VARIANTS)


def test_the_detector_catches_formats_and_only_personal_data():
    batches = [pii.make_batch(s) for s in range(20)]
    recall = pii.recall_by_kind(batches)
    for kind in ("street", "postcode", "phone", "email", "serial"):
        assert recall[kind][0] == recall[kind][1]
    assert recall["name"][0] < recall["name"][1]  # the list does not know every name
    assert pii.false_redactions(batches)[0] == 0
    redacted = pii.redact(batches[0].text)
    assert all(v not in redacted for v in batches[0].values("phone"))


# --- contamination -----------------------------------------------------------------------------


def test_planted_items_are_found_and_short_items_need_the_rule():
    items = contamination.test_items()
    web = [d.text for d in web_sample(200)]
    short = next(i for i, it in enumerate(items) if len(dedup.normalize(it.text)) < 13)
    for rule, found in ((True, True), (False, False)):
        index = contamination.Index(items, 13, short=rule)
        page = contamination.plant(web, items[short], "verbatim", 0)
        assert (short in index.hits(page)) is found
    index = contamination.Index(items, 13)
    assert not any(index.flagged(t) for t in web)
    assert index.coverage([items[0].text])[0] == 1.0


# --- mixtures and canaries -----------------------------------------------------------------------


def test_canaries_are_inserted_as_often_as_they_say():
    canaries = mix.make_canaries()
    assert Counter(c.repeats for c in canaries) == dict.fromkeys(mix.LEVELS, mix.PER_LEVEL)
    texts = mix.with_canaries(["a", "b", "c"], canaries)
    for c in canaries[:: mix.PER_LEVEL]:
        assert texts.count(c.text) == c.repeats
    assert len({c.secret for c in canaries}) == len(canaries)


def test_bits_per_byte_of_a_uniform_model():
    """A model that knows nothing pays log2(vocab) bits per token."""
    tok = mix.lab_tokenizer()
    cfg = mix.mix_runs("tiny")["mix-0"].model
    model = mix.GPT(cfg)
    torch.nn.init.zeros_(model.unembed.weight)
    data = torch.tensor(tok.encode("The heat pump shows E-822. " * 20))
    token_bytes = torch.tensor([len(b) for b in tok.vocab])
    bpb = mix.bits_per_byte(model, data, token_bytes, seq=32)
    n = ((len(data) - 1) // 32) * 32
    expected = np.log2(mix.VOCAB) * n / int(token_bytes[data[1 : n + 1]].sum())
    assert bpb == pytest.approx(expected, rel=1e-5)


def test_the_recorded_runs_replay():
    """The first steps of a recorded run reproduce its log (one thread, as recorded)."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rec = mix.load_mix("mix-20")
        run = mix.mix_runs()["mix-20"]
        streams = mix.Streams.make(mix.lab_tokenizer(), mix.make_canaries())
        _, log = mix.train_mix(run, streams, steps=2)
    finally:
        torch.set_num_threads(threads)
    for mine, theirs in zip(log, rec.log):
        assert mine["train_loss"] == pytest.approx(theirs["train_loss"], rel=1e-3)
    assert log[0]["customer_bpb"] == pytest.approx(rec.log[0]["customer_bpb"], rel=1e-3)


def test_redacting_the_tickets_keeps_the_template_overlap():
    """The build session's exercise: redaction shortens tickets in tokens and leaves the
    held-out documents exactly as covered, because what they share is template."""
    from lab.customer import make_customer

    tok = mix.lab_tokenizer()
    docs = [d for s in range(1, 6) for d in make_customer(s).documents]
    raw = [d.text for d in docs]
    red = [pii.redact(d.text) if d.kind == "ticket" else d.text for d in docs]
    tickets = [i for i, d in enumerate(docs) if d.kind == "ticket"]

    def bytes_per_token(texts):
        return sum(len(t.encode()) for t in texts) / sum(len(tok.encode(t)) for t in texts)

    assert bytes_per_token([red[i] for i in tickets]) > bytes_per_token([raw[i] for i in tickets])
    held = [it for it in contamination.test_items() if it.suite == "documents"]
    index = contamination.Index(held, 13)
    assert index.coverage(raw) == index.coverage(red)
