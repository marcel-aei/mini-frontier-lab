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
    path = f"/apis/apps/v1/namespaces/{namespace}/deployments/engine"
    call("PATCH", path, {"spec": {"replicas": replicas}})


def ask(gateway: str, name: str, body: dict, deadline: float, stop: threading.Event,
        pause: float = 2.0) -> dict | None:  # fmt: skip
    """The answer to one request, asked again while it may wait; None if the time is up."""
    while not stop.is_set() and (left := deadline - time.time()) > 0:
        request = urllib.request.Request(
            f"{gateway}/v1/completions", json.dumps(body).encode(),
            {"Content-Type": "application/json", "X-Class": "batch", "X-Request-Id": name,
             "X-Seconds-Left": f"{left:.0f}"})  # fmt: skip
        try:
            with urllib.request.urlopen(request, timeout=max(1.0, left)) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code not in (502, 503, 504):
                return None
        except (OSError, ValueError):
            pass  # the gateway restarts, or the answer broke off
        stop.wait(pause)
    return None


def finished(path: Path) -> set[str]:
    """Ids already answered. A crash can leave half a last line, which does not count."""
    ids = set()
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            ids.add(json.loads(line)["id"])
        except ValueError:
            continue
    return ids


def night(work: list[dict], store, done: Path, gateway: str, scale_to, deadline: float,
          in_flight: int = 32, stop: threading.Event | None = None) -> dict:  # fmt: skip
    """Work through ``work`` ({id, conversation, salt}) and return the summary.
    ``scale_to(n)`` sets the replicas; zero is asked for whatever happens."""
    stop, lock, begin, first, last = (
        stop or threading.Event(),
        threading.Lock(),
        time.time(),
        [],
        [],
    )
    before = finished(done)
    todo = [w for w in work if w["id"] not in before]
    tokens = 0

    def one(item: dict) -> None:
        nonlocal tokens
        for turn in range(len(store.turns(item["conversation"]))):
            body = store.body(item["conversation"], item["salt"], turn)
            answer = ask(gateway, f"{item['id']}.{turn}", body, deadline, stop)
            if answer is None:
                return
            with lock:
                tokens += answer.get("usage", {}).get("completion_tokens", 0)
                last[:] = [time.time()]
                if not first:
                    first.append(time.time())
        with lock, done.open("a") as f:
            f.write("\n" + json.dumps({"id": item["id"], "answer": answer["choices"][0]["text"]}))

    try:
        if todo:
            scale_to(1)
            with ThreadPoolExecutor(in_flight) as pool:
                list(pool.map(one, todo))
    finally:
        scale_to(0)
    ready = finished(done) & {w["id"] for w in work}
    return {"batches": len(work), "done_before": len(before), "done": len(ready),
            "for_a_person": len(work) - len(ready), "completion_tokens": tokens,
            "seconds_to_first": round(first[0] - begin, 2) if first else None,
            "seconds_of_work": round(last[0] - first[0], 2) if first else 0.0,
            "seconds": round(time.time() - begin, 2)}  # fmt: skip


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
