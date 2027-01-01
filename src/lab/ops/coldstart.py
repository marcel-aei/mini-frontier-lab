"""Where a cold start spends its time: from "one more replica" to the first token.

Kubernetes notes when each thing happened: on the pod's conditions, on its containers and on the
node it runs on. ``stages`` turns those times into consecutive stages whose seconds add up to the
whole cold start, so that no second is counted twice and none is lost.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import datetime

STAGES = ("node", "node ready", "weights", "engine image", "engine", "first token")


def seconds(stamp: str) -> float:
    """Unix time of a Kubernetes time stamp (whole seconds)."""
    raise NotImplementedError


def _state(status: Mapping, kind: str, key: str) -> float | None:
    raise NotImplementedError


def times(pod: Mapping, node: Mapping, asked: float, first_token: float) -> dict[str, float]:
    """When each stage ended (unix time). ``asked`` is when the replica was requested. A stage
    that did not happen, such as a node that was already there, ends when the one before it did."""
    raise NotImplementedError


def stages(pod: Mapping, node: Mapping, asked: float, first_token: float) -> dict[str, float]:
    """Seconds of each stage; their sum is ``first_token - asked``."""
    raise NotImplementedError


# lines of the engine's log at which a phase of its own start ends
MARKS = {
    "programs loaded": "Loading model from scratch",
    "weights on the GPU": "Model loading took",
    "first step": "Available KV cache memory",
    "graphs recorded": "init engine",
}


def engine_phases(started: str, log: str) -> dict[str, float]:
    """Seconds of the engine's own start by its log; ``started`` is the container's start."""
    raise NotImplementedError
