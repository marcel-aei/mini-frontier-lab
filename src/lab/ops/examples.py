"""Chapter 15's recordings for the lessons (``data/fixtures/15``)."""

from __future__ import annotations

import json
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
