"""Plays recorded traffic against the gateway in real time, from a pod inside the cluster.

Requests come in on standard input, one JSON object per line (``lab.ops.load.lines``), and what
happened to each goes out on standard output. Every request is sent at its time whether or not the
earlier ones have been answered: a generator that waits for answers slows down with the system it
measures, and hides exactly the delay it should show. Only the turns of one ticket wait for each
other. A request that is refused is recorded as refused and not sent again.

    python /programs/load.py http://gateway:8080 < requests > results

A line names a recorded conversation, a salt and a turn; the prompt is computed when it is sent.
"""

import http.client
import json
import os
import sys
import threading
import time
from urllib.parse import urlsplit

try:
    from lab.ops.pod import recorded
except ImportError:  # in the pod the files lie side by side
    import recorded


def send(host: str, port: int, r: dict, body: dict, timeout: float) -> dict:
    """One streamed request: its status and the clock at its first and last token."""
    raise NotImplementedError


def play(requests: list[dict], store, url: str, write, timeout: float = 300.0) -> None:
    """``write`` gets a result per request, times in seconds after the start. If a turn fails, the
    rest of its ticket is not sent, and each of those turns is recorded as ``skipped``."""
    raise NotImplementedError


if __name__ == "__main__":
    play([json.loads(x) for x in sys.stdin if x.strip()],
         recorded.load(os.environ.get("RECORDED", "/recorded/conversations.xz")), sys.argv[1],
         lambda row: print(json.dumps(row), flush=True))  # fmt: skip
