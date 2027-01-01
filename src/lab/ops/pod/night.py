"""The night's batches: rent the GPU, work through the list, give the GPU back.

The job asks for one replica of the engine, works through the batches of ``WORK`` via the gateway,
``IN_FLIGHT`` at a time and the turns of each one after the other, and scales the engine to zero when the list is done, when the deadline
comes, and when it is told to stop. A finished batch is written to ``DONE`` at once, so a
restarted container goes on where it stopped; a batch that was open starts again, which is
harmless because an answer changes nothing until a person or the agent acts on it.

Its last line is a summary: how many are done, how many are left for a person, and the seconds from
the order to the first answer, of work, and in total. The GPU is paid for all of them.
"""

from __future__ import annotations

import json
import os
import signal
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

try:
    from lab.ops.pod import recorded
    from lab.ops.pod.deadman import call
except ImportError:  # in the pod the files lie side by side
    import recorded
    from deadman import call


def scale(namespace: str, replicas: int) -> None:
    raise NotImplementedError


def ask(gateway: str, name: str, body: dict, deadline: float, stop: threading.Event,
        pause: float = 2.0) -> dict | None:  # fmt: skip
    """The answer to one request, asked again while it may wait; None if the time is up."""
    raise NotImplementedError


def finished(path: Path) -> set[str]:
    """Ids already answered. A crash can leave half a last line, which does not count."""
    raise NotImplementedError


def night(work: list[dict], store, done: Path, gateway: str, scale_to, deadline: float,
          in_flight: int = 32, stop: threading.Event | None = None) -> dict:  # fmt: skip
    """Work through ``work`` ({id, conversation, salt}) and return the summary.
    ``scale_to(n)`` sets the replicas; zero is asked for whatever happens."""
    raise NotImplementedError


if __name__ == "__main__":
    env, told = os.environ, threading.Event()

    def end(*_) -> None:  # open answers may take longer than the pod is given, the GPU goes first
        told.set()
        scale(env["NAMESPACE"], 0)

    signal.signal(signal.SIGTERM, end)
    items = [json.loads(x) for x in Path(env["WORK"]).read_text().splitlines() if x.strip()]
    store = recorded.load(env.get("RECORDED", "/recorded/conversations.xz"))
    summary = night(items, store, Path(env["DONE"]), env.get("GATEWAY", "http://gateway:8080"),
                    lambda n: scale(env["NAMESPACE"], n), time.time() + float(env["SECONDS"]),
                    int(env.get("IN_FLIGHT", "32")), told)  # fmt: skip
    print(json.dumps(summary), flush=True)
