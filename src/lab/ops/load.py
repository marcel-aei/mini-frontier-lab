"""Chapter 13's traffic for the load generator in the cluster, and its results as chapter 13's
records, so that the same objectives (``lab.serve.slo``) judge an engine and a whole platform.

What is new is that a request can fail: on a platform it may be refused, or lose its replica in the
middle of an answer. Such a request has no latency, and leaving it out would make a broken platform
look fast. ``failures`` counts them, and a class's objective is judged over all that arrived."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from lab.serve.scheduler import Request

if TYPE_CHECKING:  # the engine needs PyTorch, which the program that sends the load does not have
    from lab.serve.engine import Done


def lines(requests: Iterable[Request], origin: float) -> str:
    """The generator's input: arrivals count from ``origin``, the clock at the start."""
    rows = [{"id": r.id, "class": r.cls, "at": round(r.arrival - origin, 4), "after": r.after,
             "gap": r.gap, "prompt": [int(t) for t in r.prompt], "n": r.output_len}
            for r in requests]  # fmt: skip
    return "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in rows)


def done(rows: Iterable[Mapping], requests: Iterable[Request]) -> list[Done]:
    """The answered requests. A request arrives when it was due: a generator that sent it late
    counts its own delay against the platform rather than hiding it."""
    from lab.serve.engine import Done

    asked = {r.id: r for r in requests}
    out = []
    for x in rows:
        if x["status"] != 200:
            continue
        r, usage = asked[x["id"]], x["usage"] or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        tokens = usage.get("completion_tokens", r.output_len)
        out.append(Done(r.id, r.cls, r.task or r.id, x["due"], x["sent"], x["first"], x["end"],
                        len(r.prompt), tokens, cached, len(r.prompt) - cached + tokens, 0,
                        r.deadline))  # fmt: skip
    return out


def failures(rows: Iterable[Mapping], requests: Iterable[Request]) -> dict[str, Counter]:
    """Per class: how many requests ended with which status other than 200; a request without a
    result is ``lost``."""
    status = {x["id"]: str(x["status"]) for x in rows}
    out: dict[str, Counter] = {}
    for r in requests:
        if (s := status.get(r.id, "lost")) != "200":
            out.setdefault(r.cls, Counter())[s] += 1
    return out
