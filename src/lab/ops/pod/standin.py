"""A stand-in for the engine: the same HTTP interface, no model and no GPU.

It answers ``/health``, ``/v1/models`` and ``/v1/completions`` (streamed or not) and writes tokens
at the pace of its environment: ``START_SECONDS`` until it is healthy, ``FIRST_SECONDS`` to the
first token, ``STEP_SECONDS`` per further one. The cluster's manifests are rehearsed with it on a
local cluster before a GPU is rented.
"""

import json
import os
import signal
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BORN = time.time()


def setting(name: str, default: float) -> float:
    raise NotImplementedError


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        raise NotImplementedError

    def reply(self, code: int, body: dict) -> None:
        raise NotImplementedError

    def do_GET(self) -> None:
        raise NotImplementedError

    def do_POST(self) -> None:
        raise NotImplementedError

    def event(self, body: dict) -> None:
        raise NotImplementedError


if __name__ == "__main__":
    # told to stop it ends at once and drops what is open: the harder case for those around it
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    port = int(os.environ.get("PORT", "8000"))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()  # noqa: S104
