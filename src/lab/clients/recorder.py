"""Recording and replaying API responses (cassettes).

A cassette is a JSON file with a sequence of interactions: request body, response, latency.
Headers are never stored, so no API key ends up in the repo.

* ``ReplayTransport`` plays a cassette back in order. In strict mode every request must match
  the recorded one exactly, otherwise the test fails. That is how we notice when the request
  format changes.
* ``RecordingTransport`` forwards to a real transport and writes everything down.

Long prompts make large cassettes. With ``digest=True`` the recorder stores the SHA-256 of the
canonical request body instead of the body; strict replay then compares digests. Streaming
responses are stored as the list of server-sent events with their arrival times.

Opaque provider blobs are not stored either: OpenAI's ``encrypted_content`` on reasoning items,
Anthropic's thinking ``signature`` and Gemini's ``thoughtSignature``. Each is random base64 text,
so it can contain any substring, including ``sk-`` or ``AIza`` followed by twenty letters, which
the key scanner rightly reports. ``scrub`` replaces it with a note of its length, in responses and
in requests. The tool loop sends a signature back in the next request, so requests are compared
after scrubbing: the live request carries the real blob, the replayed one the note. Cassettes
recorded before signatures were scrubbed still replay, because both digests are accepted.

Embedding vectors are long lists of floats, about ten characters each in JSON. ``pack_floats``
stores every list of at least 64 floats as base64 of its float32 bytes, a third of the size, and
replay unpacks them. Embedding models compute in float32, so nothing is lost. A packed vector
that happens to contain ``AIza``, the start of a Google key, stays a list for the key scanner.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from lab.clients.base import HttpRequest, Transport


class CassetteMismatch(AssertionError):
    pass


def load_cassette(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def body_digest(body: dict[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a request body."""
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _first_diff(a: Any, b: Any, path: str = "$") -> str:
    if type(a) is not type(b):
        return f"{path}: {type(a).__name__} != {type(b).__name__}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f"{path}.{k}: missing on one side"
            d = _first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} != {len(b)}"
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            d = _first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return ""
    return "" if a == b else f"{path}: {a!r} != {b!r}"


@dataclass
class ReplayTransport:
    path: Path
    strict: bool = True
    position: int = 0
    interactions: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        data = load_cassette(self.path)
        self.interactions = data["interactions"]
        self.meta = data.get("meta", {})

    def _next(self, req: HttpRequest) -> dict[str, Any]:
        if self.position >= len(self.interactions):
            raise CassetteMismatch(
                f"{self.path.name}: no recording left for request {self.position + 1}"
            )
        rec = self.interactions[self.position]
        self.position += 1
        if self.strict:
            if rec["url"] != req.url:
                raise CassetteMismatch(f"URL {req.url} != recorded {rec['url']}")
            if "request_sha256" in rec:
                # Recorded before or after scrubbing: either digest identifies the request.
                if rec["request_sha256"] not in (
                    body_digest(req.body),
                    body_digest(scrub(req.body)),
                ):
                    raise CassetteMismatch(
                        f"{self.path.name}, request {self.position}: body digest differs"
                    )
            else:
                diff = _first_diff(scrub(rec["request"]), scrub(req.body))
                if diff:
                    raise CassetteMismatch(
                        f"{self.path.name}, request {self.position}: body differs at {diff}"
                    )
        return rec

    def __call__(self, req: HttpRequest) -> tuple[dict[str, Any], float]:
        rec = self._next(req)
        if "response" not in rec:
            raise CassetteMismatch(f"{self.path.name}, request {self.position} was a stream")
        return unpack_floats(rec["response"]), rec.get("latency_s", 0.0)

    def stream(self, req: HttpRequest) -> Iterator[tuple[float, str]]:
        rec = self._next(req)
        if "events" not in rec:
            raise CassetteMismatch(f"{self.path.name}, request {self.position} was not a stream")
        yield from ((t, data) for t, data in rec["events"])


OPAQUE_KEYS = ("encrypted_content", "signature", "thoughtSignature")
PACKED = "f32_base64"
PACK_MIN = 64


def pack_floats(obj: Any) -> Any:
    """A copy of ``obj`` with every list of at least ``PACK_MIN`` floats stored as base64."""
    if isinstance(obj, dict):
        return {k: pack_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) >= PACK_MIN and all(isinstance(v, float) for v in obj):
            packed = base64.b64encode(np.asarray(obj, dtype="<f4").tobytes()).decode("ascii")
            # Random base64 can spell the start of a Google key; the scanner would stop the run.
            if "AIza" not in packed:
                return {PACKED: packed}
        return [pack_floats(v) for v in obj]
    return obj


def unpack_floats(obj: Any) -> Any:
    """The inverse of ``pack_floats``: packed vectors become lists of floats again."""
    if isinstance(obj, dict):
        if set(obj) == {PACKED}:
            return np.frombuffer(base64.b64decode(obj[PACKED]), dtype="<f4").tolist()
        return {k: unpack_floats(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [unpack_floats(v) for v in obj]
    return obj


def scrub(obj: Any) -> Any:
    """A copy of ``obj`` with every opaque blob replaced by a note of its length."""
    if isinstance(obj, dict):
        return {
            k: f"<omitted: {len(v)} chars>" if k in OPAQUE_KEYS and isinstance(v, str) else scrub(v)
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [scrub(v) for v in obj]
    return obj


def _scrub_event(data: str) -> str:
    if not any(k in data for k in OPAQUE_KEYS):
        return data
    try:
        return json.dumps(scrub(json.loads(data)), ensure_ascii=False)
    except ValueError:
        return data


@dataclass
class RecordingTransport:
    inner: Transport
    path: Path
    meta: dict[str, Any] = field(default_factory=dict)
    interactions: list[dict[str, Any]] = field(default_factory=list)
    digest: bool = False
    inner_stream: Callable[[HttpRequest], Iterator[tuple[float, str]]] | None = None

    def _entry(self, req: HttpRequest) -> dict[str, Any]:
        if self.digest:
            size = len(json.dumps(req.body, ensure_ascii=False).encode("utf-8"))
            return {
                "url": req.url,
                "request_sha256": body_digest(scrub(req.body)),
                "request_bytes": size,
            }
        return {"url": req.url, "request": scrub(req.body)}

    def __call__(self, req: HttpRequest) -> tuple[dict[str, Any], float]:
        data, latency = self.inner(req)
        self.interactions.append(
            {
                **self._entry(req),
                "response": pack_floats(scrub(data)),
                "latency_s": round(latency, 3),
            }
        )
        self.save()
        return data, latency

    def stream(self, req: HttpRequest) -> Iterator[tuple[float, str]]:
        """Consume the whole stream, store it, then replay it to the caller."""
        if self.inner_stream is None:
            from lab.clients.streaming import httpx_stream

            self.inner_stream = httpx_stream
        events = [(round(t, 4), data) for t, data in self.inner_stream(req)]
        stored = [(t, _scrub_event(data)) for t, data in events]
        self.interactions.append({**self._entry(req), "events": stored})
        self.save()
        yield from events

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meta": self.meta, "interactions": self.interactions}
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")


def cassette_note(chapter: str, fixtures_dir: Path | None = None, pattern: str = "*.json") -> str:
    """Where the numbers in a plot come from, for ``viz.caption``.

    Reads ``meta`` of every cassette of the chapter (or of those matching ``pattern``):
    synthetic, recorded (with the date) or a mix. The note updates itself when ``make record``
    replaces the synthetic cassettes.
    """
    if fixtures_dir is None:
        from lab.core.config import FIXTURES_DIR

        fixtures_dir = FIXTURES_DIR
    metas = [
        load_cassette(p).get("meta", {}) for p in sorted((fixtures_dir / chapter).glob(pattern))
    ]
    synthetic = [m.get("synthetic", True) for m in metas]
    dates = sorted({m["recorded_at"] for m in metas if m.get("recorded_at")})
    if all(synthetic):
        return "synthetic cassettes in API format"
    when = f" on {dates[-1]}" if dates else ""
    if any(synthetic):
        return f"partly recorded API responses{when}, partly synthetic cassettes"
    return f"API responses recorded{when}"


@dataclass
class ResumingRecorder(RecordingTransport):
    """A ``RecordingTransport`` that continues a recording which stopped half-way.

    The recording marks the end of every episode (``mark_episode``). If ``path`` holds a real
    recording marked ``"complete": false``, the interactions of its finished episodes are
    replayed first, strictly, so the run reaches the point where it stopped without a request to
    the provider; from there on it records. An episode that was cut off is recorded again from
    its start: a replayed response lacks the provider's opaque blobs (``scrub``), which a live
    continuation of the same conversation would have to send back. A finished real recording
    sets ``done`` and is left alone, unless ``fresh``; a synthetic cassette is replaced.
    ``finish`` marks the cassette complete.

    If already the first request differs from the recording, the request format was changed
    after the stop (a larger ``max_tokens``, say): the old recording is dropped and the cassette
    recorded again. A difference later on raises, because then the run itself is not repeatable.
    """

    replayed: int = 0
    fresh: bool = False  # start again even over a real recording
    done: bool = False  # a finished real recording is there: nothing to do

    def __post_init__(self) -> None:
        self.meta = {**self.meta, "complete": False, "episodes": []}
        self._prior: list[dict[str, Any]] = []
        self._position = 0
        if Path(self.path).exists() and not self.fresh:
            old = load_cassette(self.path)
            meta = old.get("meta", {})
            self.done = meta.get("synthetic") is False and meta.get("complete") is True
            if meta.get("synthetic") is False and meta.get("complete") is False:
                ends = meta.get("episodes", [])
                cut = ends[-1] if ends else 0
                self._prior = old["interactions"][:cut]
                self.interactions = list(self._prior)
                self.meta["episodes"] = list(ends)

    def __call__(self, req: HttpRequest) -> tuple[dict[str, Any], float]:
        if self._position < len(self._prior):
            replay = ReplayTransport.__new__(ReplayTransport)
            replay.path, replay.strict = Path(self.path), True
            replay.interactions, replay.position = self._prior, self._position
            replay.meta = {}
            try:
                result = replay(req)
            except CassetteMismatch:
                if self._position:  # the run differs half-way: a bug, not a changed request
                    raise
                # The very first request differs (the request format was changed since): the
                # old recording cannot be continued, so this one starts again.
                print(f"{Path(self.path).name}: request format changed, recording again")
                self._prior, self.interactions, self.meta["episodes"] = [], [], []
                return super().__call__(req)
            self._position += 1
            self.replayed += 1
            return result
        return super().__call__(req)

    def mark_episode(self) -> None:
        """Called after every finished episode; replayed episodes are marked already."""
        ends = self.meta["episodes"]
        if len(self.interactions) > (ends[-1] if ends else 0):
            ends.append(len(self.interactions))
            self.save()

    def finish(self) -> None:
        self.meta.pop("episodes", None)
        self.meta["complete"] = True
        self.save()
