"""Aufnehmen und Abspielen von API-Antworten (Kassetten).

Eine Kassette ist eine JSON-Datei mit einer Folge von Interaktionen: Anfrage-Body, Antwort,
Latenz. Header werden nie gespeichert, damit kein API-Key im Repo landet.

* ``ReplayTransport`` spielt eine Kassette der Reihe nach ab. Im strikten Modus muss jede
  Anfrage exakt der aufgezeichneten entsprechen, sonst schlägt der Test fehl. So merken wir,
  wenn sich das Request-Format ändert.
* ``RecordingTransport`` leitet an einen echten Transport weiter und schreibt mit.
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
                return f"{path}.{k}: fehlt auf einer Seite"
            d = _first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return ""
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: Länge {len(a)} != {len(b)}"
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
                f"{self.path.name}: keine Aufnahme mehr für Anfrage {self.position + 1}"
            )
        rec = self.interactions[self.position]
        self.position += 1
        if self.strict:
            if rec["url"] != req.url:
                raise CassetteMismatch(f"URL {req.url} != aufgezeichnet {rec['url']}")
            diff = _first_diff(rec["request"], req.body)
            if diff:
                raise CassetteMismatch(
                    f"{self.path.name}, Anfrage {self.position}: Body weicht ab bei {diff}"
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
