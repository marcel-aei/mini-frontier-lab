"""Chapter 13's traffic for the load generator in the cluster, and its results as chapter 13's
records, so that the same objectives (``lab.serve.slo``) judge an engine and a whole platform.

What is new is that a request can fail: on a platform it may be refused, or lose its replica in the
middle of an answer. Such a request has no latency, and leaving it out would make a broken platform
look fast. ``failures`` counts them, and a class's objective is judged over all that arrived."""

from __future__ import annotations

import json
import lzma
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from lab.serve import traffic
from lab.serve.scheduler import Request

if TYPE_CHECKING:  # the engine needs PyTorch, which the program that sends the load does not have
    from lab.serve.engine import Done


def pack(classes: Iterable[str] = traffic.CLASSES) -> bytes:
    """The recorded conversations as the file that ``lab.ops.pod.recorded`` reads."""
    head: dict = {"vocab": traffic.VOCAB, "shared": {}, "conversations": {}}
    body, at = [], 0
    for cls in classes:
        pool = traffic.recorded()[cls]
        head["shared"][cls] = traffic.shared_prefix(pool)
        for c in pool:
            head["conversations"][f"{cls}/{c.id}"] = {"class": cls, "at": at, "turns": c.turns}
            body.append(c.tokens.astype("<u4").tobytes())
            at += len(c.tokens)
    text = json.dumps(head, separators=(",", ":")).encode()
    return lzma.compress(text + b"\n" + b"".join(body))


def drawn(turns: list[Request]) -> tuple[str, int]:
    """The conversation and the salt that ``traffic.day`` drew for the requests of one task."""
    shape, cls = tuple((len(r.prompt), r.output_len) for r in turns), turns[0].cls
    pool = traffic.recorded()[cls]
    shared, last = traffic.shared_prefix(pool), np.asarray(turns[-1].prompt)
    for c in pool:
        if c.turns == shape:
            salt = int(last[shared] - c.tokens[shared]) % traffic.VOCAB
            if np.array_equal((c.tokens[shared : len(last)] + salt) % traffic.VOCAB, last[shared:]):
                return f"{cls}/{c.id}", salt
    raise ValueError(f"{turns[0].task} is not drawn from the recorded conversations")


def tasks(requests: Iterable[Request]) -> dict[str, list[Request]]:
    out: dict[str, list[Request]] = {}
    for r in requests:
        out.setdefault(r.task or r.id, []).append(r)
    return out


def lines(requests: Iterable[Request], origin: float, shift: int = 0) -> str:
    """The generator's input: arrivals count from ``origin``, the clock at the start. ``shift``
    changes every salt: the same load again, and nothing of it is in a cache yet."""
    rows = []
    for turns in tasks(requests).values():
        name, salt = drawn(turns)
        rows += [{"id": r.id, "class": r.cls, "at": round(r.arrival - origin, 4), "after": r.after,
                  "gap": r.gap, "conversation": name, "salt": (salt + shift) % traffic.VOCAB, "turn": i}
                 for i, r in enumerate(turns)]  # fmt: skip
    return _jsonl(rows)


def night_work(requests: Iterable[Request], shift: int = 0) -> str:
    """The batches among ``requests`` as the list of the night's job."""
    rows = []
    for name, turns in tasks(r for r in requests if r.cls == "batch").items():
        conversation, salt = drawn(turns)
        rows.append({"id": name, "conversation": conversation, "salt": (salt + shift) % traffic.VOCAB})  # fmt: skip
    return _jsonl(rows)


def _jsonl(rows: list[dict]) -> str:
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
