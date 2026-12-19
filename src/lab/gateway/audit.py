"""An audit log that shows when it was changed: one entry per request, each sealed with the last.

The customer's auditor asks who sent what to which model, when, at what cost, and what the gateway
did about it. The log answers without holding the personal data it protects: an entry has the
tenant, the model, the tokens, the cost, how many values of each kind were replaced and which
checks fired, never a value or a token.

Each entry carries the SHA-256 hash of the entry before it, and its own hash covers that. Changing,
inserting or deleting one entry breaks the chain from there on, which ``verify`` finds. The chain
shows that the log was changed, not who changed it; for that the last hash is written somewhere
the gateway cannot change (a write-once bucket, a ticket, the monthly report).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GENESIS = "0" * 64


def _digest(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "hash"}
    text = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass
class AuditLog:
    entries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.entries[-1]["hash"] if self.entries else GENESIS

    def append(self, **record: Any) -> dict[str, Any]:
        entry = {"seq": len(self.entries), **record, "prev": self.head}
        entry["hash"] = _digest(entry)
        self.entries.append(entry)
        return entry

    def verify(self) -> int | None:
        """The position of the first entry that does not fit the chain, or None if all do."""
        prev = GENESIS
        for i, e in enumerate(self.entries):
            if e.get("seq") != i or e.get("prev") != prev or e.get("hash") != _digest(e):
                return i
            prev = e["hash"]
        return None

    def save(self, path: Path) -> None:
        lines = (json.dumps(e, sort_keys=True, ensure_ascii=False) for e in self.entries)
        Path(path).write_text("\n".join(lines) + "\n", "utf-8")

    @classmethod
    def load(cls, path: Path) -> AuditLog:
        text = Path(path).read_text("utf-8")
        return cls([json.loads(line) for line in text.splitlines() if line])

    def totals(self, key: str = "tenant") -> dict[str, dict[str, float]]:
        """Requests, tokens and cost per tenant (or per ``key``): the chargeback."""
        out: dict[str, dict[str, float]] = {}
        for e in self.entries:
            t = out.setdefault(e[key], {"requests": 0, "tokens": 0, "cost_usd": 0.0})
            t["requests"] += 1
            t["tokens"] += e.get("input_tokens", 0) + e.get("output_tokens", 0)
            t["cost_usd"] += e.get("cost_usd", 0.0)
        return out
