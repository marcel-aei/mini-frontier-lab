"""Plays recorded traffic against the gateway in real time, from a pod inside the cluster.

Requests come in on standard input, one JSON object per line (``lab.ops.load.lines``), and what
happened to each goes out on standard output. Every request is sent at its time whether or not the
earlier ones have been answered: a generator that waits for answers slows down with the system it
measures, and hides exactly the delay it should show. Only the turns of one ticket wait for each
other. A request that is refused is recorded as refused and not sent again.

    kubectl exec -i deployment/load -- python /programs/load.py http://gateway:8080 < requests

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
    data = json.dumps({**body, "stream": True, "stream_options": {"include_usage": True}})
    headers = {"Content-Type": "application/json", "X-Class": r["class"], "X-Request-Id": r["id"],
               "X-Conversation": r["id"].rsplit(".", 1)[0],
               "X-Pseudonymised": "yes"}  # synthetic names, and the API is a stand-in  # fmt: skip
    out = {"id": r["id"], "sent": time.perf_counter(), "first": None, "status": None, "usage": None}
    door = http.client.HTTPConnection(host, port, timeout=timeout)
    finished = False
    try:
        door.request("POST", "/v1/completions", data, headers)
        answer = door.getresponse()
        out["status"] = answer.status
        for line in answer if answer.status == 200 else ():
            if line.startswith(b"data: {"):
                if out["first"] is None:
                    out["first"] = time.perf_counter()
                if b'"usage"' in line and (usage := json.loads(line[6:]).get("usage")):
                    out["usage"] = usage
            finished = finished or line.startswith(b"data: [DONE]")
        if answer.status == 200 and not finished:
            out["status"] = "broken off"
    except (OSError, http.client.HTTPException) as e:
        out["status"] = type(e).__name__
    finally:
        door.close()
    out["end"] = time.perf_counter()
    return out


def play(requests: list[dict], store, url: str, write, timeout: float = 300.0) -> None:
    """``write`` gets a result per request, times in seconds after the start. If a turn fails, the
    rest of its ticket is not sent, and each of those turns is recorded as ``skipped``."""
    at = urlsplit(url)
    after: dict[str, list[dict]] = {}
    for r in requests:
        after.setdefault(r.get("after") or "", []).append(r)
    lock, start = threading.Lock(), time.perf_counter() + 0.2

    def one(r: dict, due: float) -> None:
        body = store.body(r["conversation"], r["salt"], r["turn"])
        time.sleep(max(0.0, start + due - time.perf_counter()))
        got = send(at.hostname, at.port, r, body, timeout)
        for k in ("sent", "first", "end"):
            got[k] = None if got[k] is None else round(got[k] - start, 5)
        with lock:
            write({**got, "due": round(due, 5)})
        for f in after.get(r["id"], []):
            if got["status"] == 200:
                one(f, got["end"] + f["gap"])
            else:
                skip(f)

    def skip(r: dict) -> None:
        with lock:
            write({"id": r["id"], "status": "skipped"})
        for f in after.get(r["id"], []):
            skip(f)

    threads = []
    for r in sorted(after.get("", []), key=lambda r: r["at"]):
        time.sleep(max(0.0, start + r["at"] - 0.5 - time.perf_counter()))  # few idle threads
        threads.append(threading.Thread(target=one, args=(r, r["at"])))
        threads[-1].start()
    for t in threads:
        t.join()


if __name__ == "__main__":
    play([json.loads(x) for x in sys.stdin if x.strip()],
         recorded.load(os.environ.get("RECORDED", "/recorded/conversations.xz")), sys.argv[1],
         lambda row: print(json.dumps(row), flush=True))  # fmt: skip
