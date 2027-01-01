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
    raise NotImplementedError


def drawn(turns: list[Request]) -> tuple[str, int]:
    """The conversation and the salt that ``traffic.day`` drew for the requests of one task."""
    raise NotImplementedError


def tasks(requests: Iterable[Request]) -> dict[str, list[Request]]:
    raise NotImplementedError


def lines(requests: Iterable[Request], origin: float, shift: int = 0) -> str:
    """The generator's input: arrivals count from ``origin``, the clock at the start. ``shift``
    changes every salt: the same load again, and nothing of it is in a cache yet."""
    raise NotImplementedError


def night_work(requests: Iterable[Request], shift: int = 0) -> str:
    """The batches among ``requests`` as the list of the night's job."""
    raise NotImplementedError


def _jsonl(rows: list[dict]) -> str:
    raise NotImplementedError


def done(rows: Iterable[Mapping], requests: Iterable[Request]) -> list[Done]:
    """The answered requests. A request arrives when it was due: a generator that sent it late
    counts its own delay against the platform rather than hiding it."""
    raise NotImplementedError


def failures(rows: Iterable[Mapping], requests: Iterable[Request]) -> dict[str, Counter]:
    """Per class: how many requests ended with which status other than 200; a request without a
    result is ``lost``."""
    raise NotImplementedError
