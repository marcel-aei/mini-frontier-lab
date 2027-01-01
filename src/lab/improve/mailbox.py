"""Orders to the GPU machine and its answers, as files in the run's folder of the object store.

The machine that runs the customer's model holds no key for an API and takes no commands. It looks
for orders, each of which names a variant and some requests, and writes the episodes back. Whoever
writes the orders (a search, later an agent) sits elsewhere, with a key and without a machine.
Both sides reach only this folder, and a request is named, never sent: the worker looks it up
among the development requests, so an order for a sealed one cannot be written down.
"""

from __future__ import annotations

import json
import lzma
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lab.clients.base import LLMClient
from lab.improve import episodes as P
from lab.improve import tasks as T
from lab.improve.episodes import Variant

DEV = 300  # development requests an order may name
END = "end"


class Mailbox:
    """Files ``<kind>-<name>.json.xz`` in a local folder or under an ``s3://`` prefix."""

    def __init__(self, place: str):
        self.place, self.s3, self.lock = place.rstrip("/"), None, threading.Lock()
        if place.startswith("s3://"):
            from lab.core import store

            self.s3 = store._s3()
            self.bucket, self.prefix = store.split(self.place + "/")

    def put(self, kind: str, name: str, body: dict) -> None:
        data, file = lzma.compress(json.dumps(body).encode()), f"{kind}-{name}.json.xz"
        if self.s3:
            self.s3.put_object(Bucket=self.bucket, Key=self.prefix + file, Body=data)
            return
        path = Path(self.place) / file
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        part.rename(path)  # a reader never sees half a file

    def get(self, kind: str, name: str) -> dict:
        file = f"{kind}-{name}.json.xz"
        if self.s3:
            data = self.s3.get_object(Bucket=self.bucket, Key=self.prefix + file)["Body"].read()
        else:
            data = (Path(self.place) / file).read_bytes()
        return json.loads(lzma.decompress(data))

    def names(self, kind: str) -> set[str]:
        if self.s3:
            pages = self.s3.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=f"{self.prefix}{kind}-")  # fmt: skip
            files = [o["Key"][len(self.prefix) :] for p in pages for o in p.get("Contents", [])]
        else:
            files = [p.name for p in Path(self.place).glob(f"{kind}-*.json.xz")]
        return {f.removeprefix(f"{kind}-").removesuffix(".json.xz") for f in files}


def order(variant: Variant, tasks: Sequence[str], trials: int, keep: str = "failures") -> dict:
    return {"variant": variant.to_dict(), "tasks": list(tasks), "trials": trials, "keep": keep}


def serve(
    box: Mailbox,
    make_client: Callable[[int, object, Variant], LLMClient],
    seconds: float,
    idle: float = 1200.0,
    poll: float = 3.0,
    workers: int = 192,
) -> dict:
    """Answer orders, several at a time, until the order ``end`` comes, ``seconds`` are over, or
    nobody has written for ``idle`` seconds: then the other side is gone, and waiting costs."""
    known = {t.id: T.check_visible(t) for t in T.dev(DEV)}
    started, last, taken = time.time(), time.time(), set()
    running: dict[str, threading.Thread] = {}
    pool = ThreadPoolExecutor(workers)

    def answer(name: str) -> None:
        try:
            o = box.get("order", name)
            variant = Variant.from_dict(o["variant"])
            missing = [t for t in o["tasks"] if t not in known]
            if missing:
                raise T.SealedError(f"not among the development requests: {missing[:3]}")
            tasks = [known[t] for t in o["tasks"]]

            def client(seed: int) -> LLMClient:
                return make_client(seed, tasks[(seed - 1) % len(tasks)], variant)

            body = P.evaluate(client, tasks, variant, int(o["trials"]), pool=pool, keep=o["keep"])
        except Exception as e:  # noqa: BLE001 -- the other side reads it, the worker goes on
            body = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        box.put("answer", name, {"synthetic": False, **body})
        print(f"== {name}: {body.get('error') or str(body['passed']) + ' solved'}", flush=True)

    why = "time limit"
    while time.time() - started < seconds:
        new = box.names("order") - taken
        for name in sorted(new - {END}):
            taken.add(name)
            running[name] = threading.Thread(target=answer, args=(name,), daemon=True)
            running[name].start()
        busy = any(t.is_alive() for t in running.values())
        if new or busy:
            last = time.time()
        if END in new and not busy:
            why = "told to end"
            break
        if time.time() - last > idle:
            why = "nobody wrote"
            break
        time.sleep(poll)
    pool.shutdown(wait=False, cancel_futures=True)
    return {"orders": len(taken), "ended": why, "seconds": time.time() - started}


class Remote:
    """The other side: sends an order and waits for its answer. Safe to call from many threads."""

    def __init__(self, box: Mailbox, patience: float = 5400.0, poll: float = 3.0):
        self.box, self.patience, self.poll = box, patience, poll

    def evaluate(self, name: str, variant: Variant, tasks: Sequence[str], trials: int,
                 keep: str = "failures") -> dict:  # fmt: skip
        self.box.put("order", name, order(variant, tasks, trials, keep))
        started = time.time()
        while name not in self.box.names("answer"):
            if time.time() - started > self.patience:
                raise TimeoutError(f"no answer to {name} after {self.patience:.0f} s")
            time.sleep(self.poll)
        body = self.box.get("answer", name)
        if "error" in body:
            raise RuntimeError(f"{name}: {body['error']}")
        return body

    def end(self) -> None:
        self.box.put("order", END, {})
