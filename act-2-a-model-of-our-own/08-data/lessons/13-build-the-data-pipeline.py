"""08.13 · Build session: the data pipeline.

The branch ``stage/08-data`` builds ``lab.data`` in six commits. Check it out with
``make stage CHAPTER=08``. Every commit turns another group of tests green:

1. Start: empty modules with their signatures, the recorded web sample, Qwen's counts, the lab's
   tokenizer and the recorded runs in ``data/fixtures/08``, ``regex`` and ``rustbpe`` as
   dependencies. Red tests.
2. The tokenizer: the web sample and its split, the split pattern, BPE training (naive and
   incremental) and encoding, the reference's vocabulary read back as merges. The tokenizer
   tests are green, including merge-for-merge equality with rustbpe.
3. Quality and copies: hashed features, the distilled classifier, F1 with its interval and the
   reference's numbers; exact keys, MinHash, banding, clusters, checked candidates and near
   copies.
4. Personal data and contamination: installer batches with their ground truth, the detector and
   its recall; the test items of the course, the n-gram index and the planted items.
5. The pipeline and the mixture: the domain text through deduplication, redaction and the
   contamination check; canaries, mixed batches, bits per byte, exposure and greedy extraction,
   and the recorded runs. The replay test is green.
6. The readout: the measurements of the lessons. The checkpoint is green.

This script is the acceptance run at the end: the tokenizer against the reference, the filters
and the check on the recorded sample, the pipeline on the domain text, and the recorded runs.

    uv run python act-2-a-model-of-our-own/08-data/lessons/13-build-the-data-pipeline.py

Everything runs on a CPU from the recordings. Training the runs again needs four CPU cores, one
run per core: ``uv run python scripts/train_chapter08.py``.

Exercise: the pipeline redacts the support tickets after deduplicating them. Predict, before
running anything, what redacting them changes in the bytes per token of the domain text and in
the share of the customer's held-out documents that the contamination check finds in it; then
measure both with and without the redaction step. The reference is the test
``test_redacting_the_tickets_keeps_the_template_overlap`` in ``tests/test_data.py``.
"""

from __future__ import annotations

import rustbpe

from lab.core.config import get_settings
from lab.core.stats import share
from lab.data import bpe, contamination, mix, pii
from lab.data import examples as ex
from lab.data.pipeline import domain_pipeline


def show_tokenizer() -> None:
    print("Step 2: the lab's tokenizer against rustbpe\n")
    tok = mix.lab_tokenizer()
    ref = rustbpe.Tokenizer()
    ref.train_from_iterator(iter(ex.web_train_texts()), mix.VOCAB, pattern=bpe.SPLIT_PATTERN)
    same = tok.merges == bpe.Tokenizer.from_ranks(ref.get_mergeable_ranks(), tok.pattern).merges
    print(f"  {tok.vocab_size:,} tokens, same merges as rustbpe: {same}")
    for kind, texts in ex.lesson_texts().items():
        print(f"  {kind:<10} {ex.compression(tok, texts):.2f} bytes per token")
    print()


def show_filters() -> None:
    print("Steps 3 and 4: the filters and the check on the recorded sample\n")
    near = ex.near_duplicates(ex.web_train_texts())
    print(
        f"  web pages: {near['docs']:,}, exact copies {near['exact']}, near pairs {near['pairs']}"
    )
    recall = ex.redaction(50)
    print("  redaction: " + ", ".join(f"{k} {share(*v)}" for k, v in recall.items()))
    items = contamination.test_items()
    index = contamination.Index(items, 13)
    web = ex.web_train_texts()
    found = sum(
        k in index.hits(contamination.plant(web, it, "verbatim", k)) for k, it in enumerate(items)
    )
    print(f"  planted test items found: {share(found, len(items))}")
    print(f"  clean pages flagged: {sum(index.flagged(t) for t in web)} of {len(web):,}\n")


def show_runs() -> None:
    print("Step 5: the pipeline on the domain text, and the recorded runs\n")
    report = domain_pipeline(mix.DOMAIN_SEEDS).report
    print(f"  domain text: {report['documents']:,} documents, {report['kept']:,} kept, by kind")
    print("  " + ", ".join(f"{k} {a}/{b}" for k, (a, b) in report["by_kind"].items()) + "\n")
    for rec in ex.mix_records():
        top = ex.exposure_by_level(rec)[max(mix.LEVELS)]
        print(
            f"  {rec.name:<7} domain share {rec.domain_share:.0%}: web {rec.final['web_bpb']:.3f}, "
            f"customer {rec.final['customer_bpb']:.3f} bits per byte; canaries seen "
            f"{max(mix.LEVELS)} times: exposure {top['exposure']:.1f} bits, "
            f"written out {top['extracted']}/{top['n']}"
        )
    print(f"\n  installer batch, redacted:\n{pii.redact(pii.make_batch(0).text)[:300]}")


def main() -> None:
    print(f"Mode: {get_settings().mode.value} (no API calls in this chapter)\n")
    show_tokenizer()
    show_filters()
    show_runs()


if __name__ == "__main__":
    main()
