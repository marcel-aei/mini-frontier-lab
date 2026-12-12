"""An outcome store: one row per episode, and the full recording of the episodes worth reading.

The handover test runs thousands of episodes per model. Their cassettes would weigh hundreds of
megabytes, and most of them show an agent doing the right thing. A store keeps:

* ``outcomes``: one row per episode, with what the verifier decided, the writes, the failure mode,
  the tokens and the cost. Every number of the chapter is computed from these rows.
* ``episodes``: the recorded requests and responses of every failed episode, of every episode a
  later step needs to read (the pilot's disagreements), and of a fixed sample of the rest.

A kept episode replays like a cassette: ``replay_client`` builds a client whose transport plays
the episode back, and running the same task again must give the same row. That is the audit that
makes the table trustworthy (``audit``): an outcome that no longer follows from its recording, or
a request that no longer matches, fails the checkpoint.

The file is JSON with ``meta`` like a cassette (``"synthetic": true`` for generated data).
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lab.clients.recorder import RecordingTransport, ReplayTransport
from lab.evals.env import EnvRun, EnvTask

SAMPLE = 12  # episodes kept per scenario besides the failures, for the audit


@dataclass
class MemoryRecorder(RecordingTransport):
    """Records one episode in memory; the store decides later whether to keep it."""

    def save(self) -> None:  # nothing on disk until the store is written
        raise NotImplementedError


@dataclass
class EpisodeReplay(ReplayTransport):
    """Replays the interactions of one kept episode."""

    def __post_init__(self) -> None:  # interactions are passed in, not read from a file
        raise NotImplementedError


def row(run: EnvRun, **extra: Any) -> dict[str, Any]:
    """The outcome of one single-ticket episode."""
    raise NotImplementedError


@dataclass
class Store:
    path: Path
    meta: dict[str, Any] = field(default_factory=dict)
    outcomes: list[dict[str, Any]] = field(default_factory=list)
    episodes: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Store:
        raise NotImplementedError

    def add(self, outcome: dict[str, Any], interactions: list[dict], keep: bool) -> None:
        raise NotImplementedError

    def keep_sample(self, interactions: dict[str, list[dict]], n: int = SAMPLE) -> None:
        """Keep ``n`` more episodes, drawn with a fixed seed from those not kept yet."""
        raise NotImplementedError

    def save(self) -> None:
        raise NotImplementedError

    def replay(self, task: str) -> EpisodeReplay:
        raise NotImplementedError


def record_episode(
    make: Callable[[Any], Any], run: Callable[[Any], EnvRun], inner: Any, meta: dict[str, Any]
) -> tuple[EnvRun, list[dict]]:
    """Run one episode against ``inner`` (a real or synthetic transport), recorded in memory.
    ``make`` builds a client from a transport, ``run`` plays the episode with it."""
    raise NotImplementedError


def audit(
    store: Store,
    tasks: dict[str, EnvTask],
    make: Callable[[Any], Any],
    run: Callable[[Any, EnvTask], EnvRun],
    only: Iterable[str] | None = None,
) -> list[str]:
    """Replay the kept episodes and compare each with its row; returns the deviations."""
    raise NotImplementedError
