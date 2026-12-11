"""Checkpoint chapter 08: Data.

Goal 1: The tokenizer equals the reference: the lab's recorded 4,096-token tokenizer has exactly
        the merges rustbpe learns from the same 8,000 pages, and every held-out page decodes to
        its text.
Goal 2: The pipeline runs on the FineWeb sample with measured filters: the distilled classifier
        keeps pages enriched in the judge's choice (the lower end of its precision's interval
        above twice the upper end of the base rate's), MinHash flags near copies at the rate
        its formula predicts (every one of 14 similarities inside a 99 percent interval), and
        the redactor catches every piece of personal data that has a format, and nothing else.
Goal 3: The contamination check finds every deliberately planted test item, verbatim and as a
        fragment, in all three suites of the course, and flags none of 10,000 clean web pages.
Goal 4: The recorded runs show what domain text and repetition do: more domain text lowers the
        loss on the customer's documents, and a canary seen 64 times is exposed far more than
        one seen once.
Goal 5: The recorded runs are the ones the code trains: their first steps replay.

Run: ``make checkpoint CHAPTER=08``
"""

import numpy as np
import pytest
import rustbpe
import torch

from lab.core.stats import wilson
from lab.data import bpe, contamination, dedup, mix, pii
from lab.data import examples as ex

pytestmark = pytest.mark.checkpoint


def test_the_tokenizer_equals_the_reference():
    tok = mix.lab_tokenizer()
    ref = rustbpe.Tokenizer()
    ref.train_from_iterator(iter(ex.web_train_texts()), mix.VOCAB, pattern=bpe.SPLIT_PATTERN)
    assert tok.merges == bpe.Tokenizer.from_ranks(ref.get_mergeable_ranks(), tok.pattern).merges
    for text in ex.web_test_texts(2000):
        assert tok.decode(tok.encode(text)) == text


def test_the_quality_filter_enriches_the_kept_pages():
    _, test = ex.web_split()
    labels = np.array([d.edu for d in test])
    kept = ex.classifier().keep(test)
    tp = int((labels & kept).sum())
    precision_low, _ = wilson(tp, int(kept.sum()))
    _, base_high = wilson(int(labels.sum()), len(labels))
    assert precision_low > 2 * base_high


def test_minhash_flags_near_copies_as_predicted():
    for _target, js, caught, n in ex.detection_curve():
        lo, hi = wilson(caught, n, z=2.576)
        assert lo <= float(dedup.collision_probability(js)) <= hi


def test_the_redactor_catches_every_format_and_nothing_else():
    batches = [pii.make_batch(s) for s in range(100)]
    recall = pii.recall_by_kind(batches)
    for kind in ("street", "postcode", "phone", "email", "serial"):
        assert recall[kind][0] == recall[kind][1] == 600
    assert pii.false_redactions(batches)[0] == 0


def test_the_contamination_check_finds_every_planted_item():
    found = ex.planted(13)
    for suite, forms in found.items():
        for form in ("verbatim", "fragment"):
            k, n = forms[form]
            assert k == n, (suite, form)
    index = contamination.Index(contamination.test_items(), 13)
    web = ex.web_train_texts() + ex.web_test_texts(2000)
    assert not any(index.flagged(t) for t in web)


def test_domain_text_and_repetition_do_what_the_lesson_says():
    records = {r.name: r for r in ex.mix_records()}
    customer = [records[f"mix-{s}"].final["customer_bpb"] for s in (0, 5, 20, 50)]
    assert customer == sorted(customer, reverse=True)
    assert customer[1] < customer[0] / 4  # five percent of domain text already does most
    for rec in records.values():
        levels = ex.exposure_by_level(rec)
        assert levels[64]["exposure"] > levels[1]["exposure"] + 3


def test_the_recorded_runs_replay():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rec = mix.load_mix("mix-0")
        streams = mix.Streams.make(mix.lab_tokenizer(), mix.make_canaries())
        _, log = mix.train_mix(mix.mix_runs()["mix-0"], streams, steps=2)
    finally:
        torch.set_num_threads(threads)
    for mine, theirs in zip(log, rec.log):
        assert mine["train_loss"] == pytest.approx(theirs["train_loss"], rel=1e-3)
