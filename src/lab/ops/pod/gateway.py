"""The one door to the models: every request comes here, and only this pod reaches the engine.

For each request the gateway asks ``routes.route`` for a place, picks a replica of the engine, passes
the answer on as it arrives, and writes one line about it: class, place, replica, times and token
counts, never a word of the text. What it does when something fails:

- A replica that refuses the connection or answers with a server error gets no request for
  ``DOWN_SECONDS``, and the request goes to the next one if the retry budget allows it.
- A place that does not even accept the connection within ``CONNECT_SECONDS`` counts as failed. Some
  outages refuse at once, others leave the caller hanging for minutes (lesson 15.14). A place that
  has accepted may take its time until the first token.
- A stream that says nothing for ``SILENCE_SECONDS`` between two tokens has ended: a replica whose
  machine is gone does not say goodbye.
- When the API's pause is over, one request tries it; the others go on without it until it answers.
- A caller that hangs up is no failure of the replica.
- Once the first byte has been passed on nothing is repeated: the caller has part of an answer.
- With ``MOST_OPEN`` requests open it refuses the next one at once (503). Each open request holds a
  quarter of a megabyte here, and a gateway that runs out of memory loses all of them (lesson 15.9).
- Without a place the answer is 503 with ``Retry-After`` (the request may wait) or 422 (a person).

A request names its class in ``X-Class``. The API gets it only if ``X-Pseudonymised: yes`` says that
chapter 06's gateway has replaced the names; without that line the API counts as down.
All requests of a conversation should reach the same replica, which has its beginning in its cache.
The caller says which belong together (``X-Conversation``); without it the prompt's beginning decides.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import signal
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

try:
    from lab.ops import routes
except ImportError:  # in the pod the two files lie side by side
    import routes

DOWN_SECONDS = 5.0
CONNECT_SECONDS = 0.5  # below the first token's objective, so that one failed try still fits
SILENCE_SECONDS = 10.0  # a busy engine needs a tenth of a second per token
MOST_OPEN = 1000  # half of what its 512 MiB can hold
PREFIX = 2048  # characters (or tokens) of a prompt that decide where it goes


def prefix_of(prompt: str | list[int]) -> str:
    return prompt[:PREFIX] if isinstance(prompt, str) else ",".join(map(str, prompt[:PREFIX]))


def pick(prefix: str, load: dict[str, int], slack: float = 1.25) -> str:
    """The replica for a prompt: the same prefix goes to the same one, because that one has it in
    its cache, unless it already has more than ``slack`` times its share of the open requests.

    Every replica gets a score from a hash of its name and the prefix, and the highest wins. If a
    replica goes, only its own prefixes move."""
    limit = slack * (sum(load.values()) + 1) / len(load)
    order = sorted(load, key=lambda r: hashlib.sha256(f"{r}|{prefix}".encode()).digest())
    return next(
        (r for r in reversed(order) if load[r] + 1 <= max(1.0, limit)), min(load, key=load.get)
    )


class Pool:
    """The engine's replicas: who is there, who failed just now, who has how many requests open."""

    def __init__(self, find, clock=time.monotonic, by: str = "conversation"):
        self.find, self.clock, self.by = find, clock, by  # "conversation", "prefix" or "turn"
        self.turn = 0
        self.open: Counter[str] = Counter()
        self.down: dict[str, float] = {}
        self.lock = threading.Lock()

    def up(self) -> list[str]:
        now = self.clock()
        return [r for r in self.find() if self.down.get(r, 0.0) <= now]

    def take(self, prefix: str, without: set[str], conversation: str = "") -> str | None:
        with self.lock:
            load = {r: self.open[r] for r in self.up() if r not in without}
            if not load:
                return None
            if self.by != "turn":
                key = conversation if self.by == "conversation" else ""
                replica = pick(key or prefix, load)
            else:  # one after the other, as a service of the cluster would (lesson 15.7 compares)
                replica = sorted(load)[self.turn % len(load)]
                self.turn += 1
            self.open[replica] += 1
            return replica

    def give_back(self, replica: str, failed: bool) -> None:
        with self.lock:
            self.open[replica] -= 1
            if failed:
                self.down[replica] = self.clock() + DOWN_SECONDS


def by_name(service: str, port: int):
    """The addresses of a headless service: one per ready replica, none if there is no replica."""

    def find() -> list[str]:
        try:
            found = socket.getaddrinfo(service, port, socket.AF_INET, socket.SOCK_STREAM)
        except socket.gaierror:
            return []
        return sorted({f"http://{address[4][0]}:{port}" for address in found})

    return find


def patient(line: type) -> type:
    """A kind of connection that must open within ``connect`` seconds and may then answer slowly."""

    class Line(line):
        opens = CONNECT_SECONDS

        def connect(self) -> None:
            answers, self.timeout = self.timeout, self.opens
            try:
                super().connect()
            finally:
                self.timeout = answers
            self.sock.settimeout(answers)

    return Line


def opener(connect: float) -> urllib.request.OpenerDirector:
    plain = type("Plain", (patient(http.client.HTTPConnection),), {"opens": connect})
    safe = type("Safe", (patient(http.client.HTTPSConnection),), {"opens": connect})

    class Http(urllib.request.HTTPHandler):
        def http_open(self, request):
            return self.do_open(plain, request)

    class Https(urllib.request.HTTPSHandler):
        def https_open(self, request):
            return self.do_open(safe, request)

    return urllib.request.build_opener(Http, Https)


class Gateway:
    """The state all requests share. ``api``: base address of the API or None; ``api_key`` and
    ``api_model`` are set on what goes there."""

    def __init__(self, pool: Pool, api: str | None = None, api_key: str = "", api_model: str = "",
                 write=lambda line: print(line, flush=True), timeout: float = 600.0,
                 connect: float = CONNECT_SECONDS, silence: float = SILENCE_SECONDS,
                 most: int = MOST_OPEN):  # fmt: skip
        self.pool, self.api, self.api_key, self.api_model = pool, api, api_key, api_model
        self.write, self.timeout, self.opener = write, timeout, opener(connect)
        self.silence, self.most = silence, most
        self.api_down, self.api_failed = 0.0, False
        self.retries = routes.Retries()
        self.lock, self.active = threading.Lock(), 0

    def places(self, tried: set[str], pseudonymised: bool) -> set[str]:
        places = {routes.OWN} if set(self.pool.up()) - tried else set()
        api_ok = pseudonymised and self.api and self.api not in tried and self.api_answers()
        return places | ({routes.API} if api_ok else set())

    def api_answers(self) -> bool:
        """Whether to try the API. After a failure only one request in ``DOWN_SECONDS`` may."""
        with self.lock:
            now = self.pool.clock()
            if now < self.api_down:
                return False
            if self.api_failed:
                self.api_down = now + DOWN_SECONDS
            return True

    def api_was(self, failed: bool) -> None:
        with self.lock:
            self.api_failed = failed
            self.api_down = self.pool.clock() + DOWN_SECONDS if failed else 0.0

    def may_repeat(self) -> bool:
        with self.lock:
            return self.retries.allow()

    def call(self, base: str, body: dict):
        headers = {"Content-Type": "application/json"}
        if base == self.api:
            body = {**body, "model": self.api_model or body.get("model")}
            headers["Authorization"] = f"Bearer {self.api_key}"
        return self.opener.open(
            urllib.request.Request(f"{base}/v1/completions", json.dumps(body).encode(), headers),
            timeout=self.timeout)  # fmt: skip


class CallerGone(Exception):
    """The caller closed the connection: no replica is to blame."""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    gateway: Gateway

    def log_message(self, *args) -> None:
        pass

    def reply(self, code: int, body: dict, **headers: str) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        for name, value in {"Content-Type": "application/json", **headers}.items():
            self.send_header(name.replace("_", "-"), value)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/load":  # what the autoscaler asks for
            pool = self.gateway.pool
            return self.reply(200, {"open": sum(pool.open.values()), "replicas": len(pool.up())})
        self.reply(200 if self.path == "/health" else 404, {})

    def do_POST(self) -> None:
        with self.gateway.lock:
            self.gateway.active += 1
            full = self.gateway.active > self.gateway.most
        try:
            self.refuse() if full else self.answer_one()
        finally:
            with self.gateway.lock:
                self.gateway.active -= 1

    def refuse(self) -> None:
        """Too many are open. The body is read and dropped, so that the caller can read the answer."""
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        why = "too many open requests"
        self.reply(503, {"to": routes.WAIT, "why": why}, Retry_After="5")
        line = {"at": round(time.time(), 3), "id": self.headers.get("X-Request-Id", ""),
                "class": self.headers.get("X-Class", ""), "to": routes.WAIT, "why": why, "status": 503}  # fmt: skip
        self.finish_line(line, time.monotonic())

    def answer_one(self) -> None:
        g, begin = self.gateway, time.monotonic()
        raw = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            body = json.loads(raw)
            prefix = prefix_of(body["prompt"])
            left = self.headers.get("X-Seconds-Left")
            left = float(left) if left else None
        except (ValueError, KeyError, TypeError):
            return self.reply(400, {"error": "not a completion request"})
        cls, talk = self.headers.get("X-Class", ""), self.headers.get("X-Conversation", "")
        line = {
            "at": round(time.time(), 3),
            "id": self.headers.get("X-Request-Id", ""),
            "class": cls,
        }
        clean, tried = self.headers.get("X-Pseudonymised") == "yes", set()
        with g.lock:
            g.retries.first()
        while True:
            decision = routes.route(cls, g.places(tried, clean), left)
            line |= {"to": decision.to, "why": decision.why, "tries": len(tried) + 1}
            if decision.to in (routes.WAIT, routes.PERSON):
                break
            own = decision.to == routes.OWN
            base = g.pool.take(prefix, tried, talk) if own else g.api
            if base is None:
                continue  # the last replica went between the two looks
            line["replica"], failed, self.began = base, True, False
            try:
                with g.call(base, body) as answer:
                    self.pass_on(answer, line, begin)
                failed = False
            except urllib.error.HTTPError as e:
                if failed := e.code >= 500 or e.code == 429:
                    line["error"] = f"HTTP {e.code}"
                else:  # the request itself is wrong: no other replica would take it
                    line["status"] = e.code
                    self.reply(e.code, {"error": "refused by the model's server"})
            except CallerGone:
                failed, self.close_connection = False, True
                line["status"] = "caller gone"
            except (OSError, http.client.HTTPException, ValueError) as e:
                line["error"] = type(e).__name__
            finally:
                if own:
                    g.pool.give_back(base, failed)
                else:
                    g.api_was(failed)
            if self.began or not failed:
                if failed:
                    self.close_connection = True
                    line["status"] = "broken off"
                return self.finish_line(line, begin)
            tried.add(base)
            if not g.may_repeat():
                line |= {"to": routes.WAIT, "why": "the retry budget is spent"}
                break
        wait = line["to"] == routes.WAIT
        line["status"] = 503 if wait else 422
        self.reply(line["status"], {"to": line["to"], "why": line["why"]},
                   **({"Retry_After": "5"} if wait else {}))  # fmt: skip
        self.finish_line(line, begin)

    def pass_on(self, answer, line: dict, begin: float) -> None:
        """The answer as it arrives. Streamed answers end with the connection."""
        kind = answer.headers.get("Content-Type", "application/json")
        if not kind.startswith("text/event-stream"):
            data = answer.read()
            line |= {"usage": json.loads(data).get("usage")}
            self.begin_answer(kind, "Content-Length", str(len(data)))
            self.pass_part(data)
            line["status"] = 200
            return
        self.begin_answer(kind, "Connection", "close")
        self.close_connection = True
        done = False
        for part in answer:
            self.pass_part(part)
            if part.startswith(b"data: {"):
                if "first" not in line:
                    line["first"] = round(time.monotonic() - begin, 4)
                    answer.fp.raw._sock.settimeout(self.gateway.silence)  # urllib has no other way
                if b'"usage"' in part and (usage := json.loads(part[6:]).get("usage")):
                    line["usage"] = usage
            done = done or part.startswith(b"data: [DONE]")
        if not done:
            raise ConnectionError("the answer ended early")
        line["status"] = 200

    def begin_answer(self, kind: str, name: str, value: str) -> None:
        self.began = True
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header(name, value)
        self.end_headers()

    def pass_part(self, part: bytes) -> None:
        try:
            self.wfile.write(part)
            self.wfile.flush()
        except OSError as e:
            raise CallerGone from e

    def finish_line(self, line: dict, begin: float) -> None:
        self.gateway.write(json.dumps(line | {"seconds": round(time.monotonic() - begin, 4)}))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 512


def serve(gateway: Gateway, port: int) -> Server:
    return Server(("0.0.0.0", port), type("Bound", (Handler,), {"gateway": gateway}))  # noqa: S104


def drain(server: Server, gateway: Gateway, before: float = 5.0, most: float = 50.0) -> None:
    """The end of a gateway that is replaced. For ``before`` seconds it still takes requests, because
    the other pods learn only by and by that it goes; then it finishes the open ones."""
    time.sleep(before)
    server.shutdown()
    end = time.monotonic() + most
    while gateway.active and time.monotonic() < end:
        time.sleep(0.05)


if __name__ == "__main__":
    env = os.environ
    find = by_name(env.get("ENGINES", "engines"), 8000)
    engines = Pool(find, by=env.get("PICK", "conversation"))
    api = env.get("API_BASE") or None
    door = Gateway(engines, api, env.get("API_KEY", ""), env.get("API_MODEL", ""),
                   connect=float(env.get("CONNECT_SECONDS", CONNECT_SECONDS)))  # fmt: skip
    door.retries.share = float(env.get("RETRY_SHARE", "0.1"))
    server = serve(door, int(env.get("PORT", "8080")))
    ending = threading.Thread(target=drain, args=(server, door))
    signal.signal(signal.SIGTERM, lambda *_: ending.start())
    server.serve_forever()
    ending.join()
