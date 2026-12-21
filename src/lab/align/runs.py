"""The plan of chapter 11's recorded CPU runs: every record in ``data/fixtures/11`` must carry
the configuration written here (the checkpoint checks it)."""

from __future__ import annotations

from lab.align import preference as P
from lab.align import sae as S

INIT = "sft-anthropic"  # chapter 10's distilled card model: the policy whose failures are ranked


def plan() -> dict:
    raise NotImplementedError


def run(name: str):
    """Train one planned run; returns its record and, for the SAE, the autoencoder."""
    raise NotImplementedError
