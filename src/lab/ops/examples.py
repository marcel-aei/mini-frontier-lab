"""Chapter 15's recordings for the lessons (``data/fixtures/15``)."""

from __future__ import annotations

import json
import lzma
from functools import cache

from lab.core.config import FIXTURES_DIR


@cache
def fleets() -> dict:
    """The simulated mornings (``scripts/simulate_chapter15.py``)."""
    return json.loads((FIXTURES_DIR / "15" / "sim.json").read_text())


def fixed(least: int) -> dict:
    """The run in which the fleet keeps ``least`` replicas."""
    return next(r for r in fleets()["runs"] if r["least"] == least and r["target"] >= 1e9)


def followed(signal: str) -> list[dict]:
    """The runs that follow ``signal``, by target."""
    return [r for r in fleets()["runs"] if r["signal"] == signal and r["target"] < 1e9]


@cache
def gpu(run: str) -> dict:
    """What a session on a rented cluster recorded (``scripts/gpu/cluster.py``), by its run id."""
    file = FIXTURES_DIR / "15" / "gpu" / run / f"{run.rsplit('-', 2)[0]}.json"
    if file.exists():
        return json.loads(file.read_text())
    return json.loads(lzma.decompress(file.with_suffix(".json.xz").read_bytes()))  # the large ones


BRINGUP = "k8s-bringup-20261228-224557"
NIGHT = "k8s-night-20261229-140329"


def nights() -> list[dict]:
    """The measured nights: seconds from the order to the first answer (``start``), to the last one
    (``work``), and until the empty GPU node was gone (``empty``)."""
    out = []
    for n in gpu(NIGHT)["nights"]:
        s = n["summary"]
        work, empty = s["seconds_of_work"], n["stop"]["node_seconds"]
        out.append({"start": n["seconds"] - work - empty, "work": work, "empty": empty,
                    "batches": s["batches"], "done": s["done"], "tokens": s["completion_tokens"]})  # fmt: skip
    return out
