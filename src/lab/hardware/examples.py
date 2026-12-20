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
