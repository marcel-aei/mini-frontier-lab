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
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def _state(status: Mapping, kind: str, key: str) -> float | None:
    for state in ("state", "lastState"):
        stamp = status.get(state, {}).get(kind, {}).get(key)
        if stamp:
            return seconds(stamp)
    return None


def times(pod: Mapping, node: Mapping, asked: float, first_token: float) -> dict[str, float]:
    """When each stage ended (unix time). ``asked`` is when the replica was requested. A stage
    that did not happen, such as a node that was already there, ends when the one before it did."""
    status = pod["status"]
    conditions = {c["type"]: seconds(c["lastTransitionTime"])
                  for c in status["conditions"] if c["status"] == "True"}  # fmt: skip
    init = (status.get("initContainerStatuses") or [{}])[0]
    engine = status["containerStatuses"][0]
    ends = {
        "node": seconds(node["metadata"]["creationTimestamp"]),
        "node ready": conditions["PodScheduled"],
        "weights": _state(init, "terminated", "finishedAt"),
        "engine image": _state(engine, "running", "startedAt"),
        "engine": conditions["Ready"],
        "first token": first_token,
    }
    out, last = {}, asked
    for stage in STAGES:
        last = max(last, ends[stage] or last)
        out[stage] = last
    return out


def stages(pod: Mapping, node: Mapping, asked: float, first_token: float) -> dict[str, float]:
    """Seconds of each stage; their sum is ``first_token - asked``."""
    out, last = {}, asked
    for stage, end in times(pod, node, asked, first_token).items():
        out[stage] = round(end - last, 2)
        last = end
    return out


# lines of the engine's log at which a phase of its own start ends
MARKS = {
    "programs loaded": "Loading model from scratch",
    "weights on the GPU": "Model loading took",
    "first step": "Available KV cache memory",
    "graphs recorded": "init engine",
}


def engine_phases(started: str, log: str) -> dict[str, float]:
    """Seconds of the engine's own start by its log; ``started`` is the container's start."""
    out, last = {}, seconds(started)
    for phase, mark in MARKS.items():
        line = next(x for x in log.splitlines() if mark in x)
        stamp = re.search(r"\d\d-\d\d \d\d:\d\d:\d\d", line).group()
        end = seconds(f"{started[:4]}-{stamp.replace(' ', 'T')}Z")
        out[phase], last = end - last, end
    return out
