"""Recording and replaying API responses (cassettes).

A cassette is a JSON file with a sequence of interactions: request body, response, latency.
Headers are never stored, so no API key ends up in the repo.

* ``ReplayTransport`` plays a cassette back in order. In strict mode every request must match
  the recorded one exactly, otherwise the test fails. That is how we notice when the request
  format changes.
* ``RecordingTransport`` forwards to a real transport and writes everything down.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lab.clients.base import HttpRequest, Transport


class CassetteMismatch(AssertionError):
    pass


def load_cassette(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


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

    def __post_init__(self) -> None:
        self.interactions = load_cassette(self.path)["interactions"]

    def __call__(self, req: HttpRequest) -> tuple[dict[str, Any], float]:
        if self.position >= len(self.interactions):
            raise CassetteMismatch(
                f"{self.path.name}: no recording left for request {self.position + 1}"
            )
        rec = self.interactions[self.position]
        self.position += 1
        if self.strict:
            if rec["url"] != req.url:
                raise CassetteMismatch(f"URL {req.url} != recorded {rec['url']}")
            diff = _first_diff(rec["request"], req.body)
            if diff:
                raise CassetteMismatch(
                    f"{self.path.name}, request {self.position}: body differs at {diff}"
                )
        return rec["response"], rec.get("latency_s", 0.0)


@dataclass
class RecordingTransport:
    inner: Transport
    path: Path
    meta: dict[str, Any] = field(default_factory=dict)
    interactions: list[dict[str, Any]] = field(default_factory=list)

    def __call__(self, req: HttpRequest) -> tuple[dict[str, Any], float]:
        data, latency = self.inner(req)
        self.interactions.append(
            {"url": req.url, "request": req.body, "response": data, "latency_s": round(latency, 3)}
        )
        self.save()
        return data, latency

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"meta": self.meta, "interactions": self.interactions}
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", "utf-8")


def cassette_note(chapter: str, fixtures_dir: Path | None = None) -> str:
    """Where the numbers in a plot come from, for ``viz.caption``.

    Reads ``meta`` of every cassette of the chapter: synthetic, recorded (with the date) or a mix.
    The note updates itself when ``make record`` replaces the synthetic cassettes.
    """
    if fixtures_dir is None:
        from lab.core.config import FIXTURES_DIR

        fixtures_dir = FIXTURES_DIR
    metas = [
        load_cassette(p).get("meta", {}) for p in sorted((fixtures_dir / chapter).glob("*.json"))
    ]
    synthetic = [m.get("synthetic", True) for m in metas]
    dates = sorted({m["recorded_at"] for m in metas if m.get("recorded_at")})
    if all(synthetic):
        return "synthetic cassettes in API format"
    when = f" on {dates[-1]}" if dates else ""
    if any(synthetic):
        return f"partly recorded API responses{when}, partly synthetic cassettes"
    return f"API responses recorded{when}"
