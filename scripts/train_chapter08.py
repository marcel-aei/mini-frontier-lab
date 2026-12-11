"""Trains the recorded runs of chapter 08 and writes them to ``data/fixtures/08``.

    uv run python scripts/train_chapter08.py                  # the tokenizer and every run
    uv run python scripts/train_chapter08.py --only mix-20    # one run

The tokenizer (``tokenizer-4096.json``) is BPE on the training split of the web sample. Each run
trains the same small GPT on web text with planted canaries and a share of domain text, then
measures it on held-out web pages, on the customer's documents and on the canaries. Runs on a
CPU with one thread per run, four runs at a time on four cores. Deterministic for a given
machine and thread count; ``tests/test_data.py`` checks the first steps with one thread.

| Run | Domain share in the batches | Weights kept |
|---|---|---|
| mix-0 | none: web text and canaries only | yes |
| mix-5 | 5 percent | no |
| mix-20 | 20 percent | yes |
| mix-50 | 50 percent | no |
"""

from __future__ import annotations

import argparse
import platform
import time

import torch

from lab.data import mix

KEEP = ("mix-0", "mix-20")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", default="full", choices=["tiny", "small", "full"])
    parser.add_argument("--only", default=None)
    parser.add_argument("--tokenizer", action="store_true", help="train the tokenizer again")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.tokenizer or not mix.TOKENIZER.exists():
        mix.train_tokenizer().save(mix.TOKENIZER)
    tok = mix.lab_tokenizer()
    canaries = mix.make_canaries()
    runs = mix.mix_runs(args.size)
    names = list(runs) if args.only is None else [args.only]
    for name in names:
        run = runs[name]
        start = time.perf_counter()
        streams = mix.Streams.make(tok, canaries, run.n_web)
        model, log = mix.train_mix(
            run, streams, report=lambda row, n=name: print(n, row, flush=True)
        )
        final = {
            "web_bpb": round(mix.bits_per_byte(model, streams.web_test, streams.token_bytes, run.seq), 5),
            "customer_bpb": round(mix.bits_per_byte(model, streams.customer, streams.token_bytes, run.seq), 5),
            "customer_digits": mix.loss_on_digits(model, tok, streams.customer, run.seq),
            "web_tokens": len(streams.web),
            "domain_tokens": len(streams.domain),
            "trained_tokens": run.steps * run.batch * run.seq,
        }  # fmt: skip
        report = mix.canary_report(model, tok, canaries)
        meta = {
            "torch": torch.__version__.split("+")[0],
            "threads": torch.get_num_threads(),
            "machine": platform.machine(),
            "seconds": round(time.perf_counter() - start),
        }
        record = mix.MixRecord(name, run.to_dict(), log, report, final, meta)
        mix.save_mix(record, model if name in KEEP and args.size == "full" else None)
        print(name, final, flush=True)


if __name__ == "__main__":
    main()
