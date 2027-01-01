"""Two places that answer completions, and callers, to run the real gateway without a cluster.

A ``Place`` stands for the customer's engine or for the API. It notes every prompt that reached it,
which is the only honest witness of where a request went: the gateway's own log would repeat the
gateway's mistake.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler

from lab.ops.pod import gateway


class Place:
    """An address that signs its answers with ``name``, or fails with HTTP 500."""

    def __init__(self, name: str, works: bool = True):
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError


class Door:
    """The chapter's gateway in front of ``own`` (None: no replica runs) and ``api``."""

    def __init__(self, own: Place | None, api: Place):
        raise NotImplementedError

    def ask(self, prompt: str, cls: str, clean: bool = False, left: float | None = None) -> str:
        """Sends one request the way the customer's programs do; returns the name
        of the place that answered, ``wait`` or ``person``."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError
