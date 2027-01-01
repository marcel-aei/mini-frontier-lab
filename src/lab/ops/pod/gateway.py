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
    raise NotImplementedError


def pick(prefix: str, load: dict[str, int], slack: float = 1.25) -> str:
    """The replica for a prompt: the same prefix goes to the same one, because that one has it in
    its cache, unless it already has more than ``slack`` times its share of the open requests.

    Every replica gets a score from a hash of its name and the prefix, and the highest wins. If a
    replica goes, only its own prefixes move."""
    raise NotImplementedError


class Pool:
    """The engine's replicas: who is there, who failed just now, who has how many requests open."""

    def __init__(self, find, clock=time.monotonic, by: str = "conversation"):
        raise NotImplementedError

    def up(self) -> list[str]:
        raise NotImplementedError

    def take(self, prefix: str, without: set[str], conversation: str = "") -> str | None:
        raise NotImplementedError

    def give_back(self, replica: str, failed: bool) -> None:
        raise NotImplementedError


def by_name(service: str, port: int):
    """The addresses of a headless service: one per ready replica, none if there is no replica."""

    raise NotImplementedError


def patient(line: type) -> type:
    """A kind of connection that must open within ``connect`` seconds and may then answer slowly."""

    raise NotImplementedError


def opener(connect: float) -> urllib.request.OpenerDirector:
    raise NotImplementedError


class Gateway:
    """The state all requests share. ``api``: base address of the API or None; ``api_key`` and
    ``api_model`` are set on what goes there."""

    def __init__(self, pool: Pool, api: str | None = None, api_key: str = "", api_model: str = "",
                 write=lambda line: print(line, flush=True), timeout: float = 600.0,
                 connect: float = CONNECT_SECONDS, silence: float = SILENCE_SECONDS,
                 most: int = MOST_OPEN):  # fmt: skip
        raise NotImplementedError

    def places(self, tried: set[str], pseudonymised: bool) -> set[str]:
        raise NotImplementedError

    def api_answers(self) -> bool:
        """Whether to try the API. After a failure only one request in ``DOWN_SECONDS`` may."""
        raise NotImplementedError

    def api_was(self, failed: bool) -> None:
        raise NotImplementedError

    def may_repeat(self) -> bool:
        raise NotImplementedError

    def call(self, base: str, body: dict):
        raise NotImplementedError


class CallerGone(Exception):
    """The caller closed the connection: no replica is to blame."""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    gateway: Gateway

    def log_message(self, *args) -> None:
        raise NotImplementedError

    def reply(self, code: int, body: dict, **headers: str) -> None:
        raise NotImplementedError

    def do_GET(self) -> None:
        raise NotImplementedError

    def do_POST(self) -> None:
        raise NotImplementedError

    def refuse(self) -> None:
        """Too many are open. The body is read and dropped, so that the caller can read the answer."""
        raise NotImplementedError

    def answer_one(self) -> None:
        raise NotImplementedError

    def pass_on(self, answer, line: dict, begin: float) -> None:
        """The answer as it arrives. Streamed answers end with the connection."""
        raise NotImplementedError

    def begin_answer(self, kind: str, name: str, value: str) -> None:
        raise NotImplementedError

    def pass_part(self, part: bytes) -> None:
        raise NotImplementedError

    def finish_line(self, line: dict, begin: float) -> None:
        raise NotImplementedError


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 512


def serve(gateway: Gateway, port: int) -> Server:
    raise NotImplementedError


def drain(server: Server, gateway: Gateway, before: float = 5.0, most: float = 50.0) -> None:
    """The end of a gateway that is replaced. For ``before`` seconds it still takes requests, because
    the other pods learn only by and by that it goes; then it finishes the open ones."""
    raise NotImplementedError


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
