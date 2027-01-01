"""The writing side of chapter 16's second GPU run: it holds the key for the API and no machine.

Started by the workflow *Train on GPU* (action ``search``) right after it has started the machine
with the plan ``si-search``. It sends orders to the run's folder (``lab.improve.mailbox``), asks the
writer for instructions, and leaves everything that was asked, answered and measured in
``search.json`` and the ``answer-*`` files, which *collect* brings into the repository.

    python scripts/improve_search.py s3://.../runs/<run id> --api-usd 12
    python scripts/improve_search.py /tmp/box --standin      # with improve_gpu.py --standin

Order of the work: the system after lesson 16.4 with the repaired history; two ways of searching,
three times each, all six at once; the winners on batches no search has seen; skills written from
failures, each alone and all together, on the same batches.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from lab.improve import episodes as P
from lab.improve import mailbox as M
from lab.improve import search as S
from lab.improve import tasks as T

MODEL = "claude-opus-5-5"
SEARCH = 50  # batches every attempt is measured on, once each
CHECK = range(150, 300)  # development batches no search sees
CHECK_TRIALS = 4
REPEATS = 3
ATTEMPTS = 8
MAX_SKILLS = 6


def run(box: M.Mailbox, writer: S.Writer, attempts: int, repeats: int, patience: float, poll: float) -> dict:  # fmt: skip
    dev = T.dev(M.DEV)
    requests = {t.id: t for t in dev}
    first150, check = [t.id for t in dev[:150]], [dev[i].id for i in CHECK]
    remote, base = M.Remote(box, patience, poll), P.RECORD
    book: dict = {"synthetic": False, "kind": "chapter 16: the search for instructions",
                  "model": MODEL, "search_batches": first150[:SEARCH], "check_batches": check}  # fmt: skip
    lock, logs = threading.Lock(), {}

    def save(part: dict | None = None) -> None:
        with lock:
            if part:
                logs[f"{part['way']}-{part['repeat']}"] = part
            box.put("search", "log", {**book, "running": list(logs.values()), "usd": writer.usd})

    def check_on(v: P.Variant) -> dict:
        return remote.evaluate(f"check-{v.name}", v, check, CHECK_TRIALS)

    with ThreadPoolExecutor(16) as pool:
        # the same batches and trials as the probe, so that the repair of lesson 16.4 is paired
        repaired = pool.submit(remote.evaluate, "probe-record", base, first150, 8)
        unchanged = pool.submit(check_on, base)
        start = remote.evaluate("start", base, first150[:SEARCH], 1)

        def one(way: str, repeat: int) -> dict:
            def evaluate(name: str, v: P.Variant) -> dict:
                return remote.evaluate(name, v, first150[:SEARCH], 1)

            return S.search(way, repeat, writer, evaluate, start, requests, base, attempts, save)

        jobs = [pool.submit(one, way, r) for r in range(1, repeats + 1) for way in ("reflect", "blind")]  # fmt: skip
        failed = S.failures(repaired.result(), requests, n=24)
        reply = writer.ask(S.about(base) + S.SKILLS.format(failures=failed, n=MAX_SKILLS))
        book["skills"] = reply
        try:
            skills = S.read_skills(reply["answer"], base, MAX_SKILLS)
        except S.ProposalError as e:
            reply["refused"], skills = str(e), []
        if skills:
            skills.append(S.together(base, skills, "skills-all"))
        reply["variants"] = [v.to_dict() for v in skills]
        save()
        measured = [pool.submit(check_on, v) for v in skills]
        book["searches"] = [j.result() for j in jobs]
        save()
        for s in book["searches"]:
            winner = P.Variant.from_dict({**s["best"], "name": f"best-{s['way']}-{s['repeat']}"})
            if winner.prompt or winner.rules:  # otherwise it is the unchanged system
                measured.append(pool.submit(check_on, winner))
        for f in (*measured, unchanged):
            f.result()
    return book


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("box", help="the run's folder: s3://bucket/runs/<run id>, or a local one")
    ap.add_argument("--api-usd", type=float, default=12.0)
    ap.add_argument("--attempts", type=int, default=ATTEMPTS)
    ap.add_argument("--repeats", type=int, default=REPEATS)
    ap.add_argument("--standin", action="store_true")
    ap.add_argument("--end", action="store_true", help="only tell the machine to end")
    args = ap.parse_args()
    box = M.Mailbox(args.box)
    if args.end:
        M.Remote(box).end()
        return
    if args.standin:
        from lab.improve.standin import ScriptedWriter

        client = ScriptedWriter()
    else:
        from lab.clients import AnthropicClient
        from lab.clients.base import httpx_transport
        from lab.core.config import get_settings

        key = get_settings().key("anthropic")
        client = AnthropicClient(MODEL, httpx_transport(timeout=600.0), api_key=key)
    writer, t0 = S.Writer(client, args.api_usd), time.time()
    try:
        book = run(box, writer, args.attempts, args.repeats, 5400, 0.2 if args.standin else 5.0)
        box.put("search", "log", {**book, "usd": writer.usd, "seconds": time.time() - t0})
        for s in book["searches"]:
            print(
                f"{s['way']}-{s['repeat']}: {s['start']} -> {s['right']} of {s['tickets']} tickets"
            )
        print(json.dumps({"usd": round(writer.usd, 2), "seconds": round(time.time() - t0)}))
    finally:
        M.Remote(box).end()  # the machine must not wait for somebody who is gone
        sys.stdout.flush()


if __name__ == "__main__":
    main()
