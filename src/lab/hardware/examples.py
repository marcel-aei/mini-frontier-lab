"""The measurements of chapter 12's lessons, read from the recordings in ``data/fixtures/12``:
the CPU runs (``scripts/train_chapter12.py``) and the GPU runs (``scripts/hardware_gpu.py``,
started by the workflow *Train on GPU*), and chapter 10's records of the retraining."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[3] / "data" / "fixtures"
RUNS_DIR = FIXTURES / "12"
GPU_DIR = RUNS_DIR / "gpu"


@cache
def cpu_run(name: str) -> dict:
    return json.loads((RUNS_DIR / f"{name}.json").read_text())


def fp8_record(name: str):
    """A recorded fp8 run as a ``lab.pretrain.train.Record``, comparable with chapter 09's."""
    from lab.pretrain.train import Record

    body = cpu_run(name)
    return Record(name, body["config"], body["log"], body["final"], body.get("meta", {}))


def fp8_pairs() -> list[tuple[str, str]]:
    """(fp8 run, chapter 09's run with the same seed and data) for every recorded fp8 run."""
    return [(n, "base-s" + n[-1]) for n in ("fp8-s0", "fp8-s1", "fp8-s2", "fp8-unscaled-s0")
            if (RUNS_DIR / f"{n}.json").exists()]  # fmt: skip
