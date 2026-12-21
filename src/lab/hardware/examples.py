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


# Which recorded GPU run holds each measurement. Four hw-bench runs, each repeating the parts
# that failed or were changed in the one before (an out-of-memory error, step times that were
# not recorded, the training step in three settings, memory that one case left to the next);
# only the valid parts are kept. One hw-multi run on eight H100 (a preemptible machine).
BENCH = "hw-bench-20261220-162521"
BENCH2 = "hw-bench-20261220-165424"
BENCH3 = "hw-bench-20261220-174018"
BENCH4 = "hw-bench-20261220-185536"
MULTI = "hw-multi-20261221-103700"
PARTS = {
    "environment": BENCH,
    "roofline": BENCH,
    "kernels": BENCH,
    "train-profile": BENCH3,
    "qwen-memory": BENCH4,
    "decode": BENCH2,
    "replay": BENCH2,
    "sft": BENCH2,
    "environment-multi": MULTI,
    "collectives": MULTI,
    "ddp": MULTI,
    "zero": MULTI,
}


@cache
def gpu(part: str) -> dict:
    """One measurement of chapter 12's GPU runs (``scripts/hardware_gpu.py``)."""
    body = json.loads((GPU_DIR / PARTS[part] / f"{part}.json").read_text())
    if "error" in body:
        raise ValueError(f"{part} in {PARTS[part]} failed: {body['error']}")
    return body
