"""Generates the synthetic teacher cassettes of chapter 10 (``10/teach-<provider>``).

The synthetic agent is the one of chapter 05 (``synthetic_chapter05``): it applies the workflow
and slips with an assumed probability. That is an assumption of this script, not a measurement:
every cassette carries ``"synthetic": true``, and real responses replace these files via the
workflow *Record fixtures* (chapter 10). Called from ``scripts/make_synthetic_fixtures.py``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic_chapter05 import META, SyntheticEvalServer  # noqa: E402

from lab.clients.recorder import RecordingTransport  # noqa: E402
from lab.core.config import FIXTURES_DIR  # noqa: E402
from lab.evals import examples as ex  # noqa: E402
from lab.posttrain import teachers  # noqa: E402

OUT = FIXTURES_DIR / "10"


def main(force: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {**META, "note": META["note"].replace("chapter 05", "chapter 10")}
    for p in ex.PROVIDERS:
        path = OUT / f"teach-{p}.json"
        recorded = path.exists() and json.loads(path.read_text("utf-8"))["meta"].get("synthetic")
        if recorded is False and not force:
            print(f"kept recorded {path.name} (overwriting it needs --force)")
            continue
        transport = RecordingTransport(SyntheticEvalServer(p), path, meta=meta, digest=True)
        runs = teachers.run(teachers.client(p, transport=transport))
        print(f"synthetic {path.name}: {sum(r.passed for r in runs)}/{len(runs)} passed")


if __name__ == "__main__":
    main("--force" in sys.argv)
