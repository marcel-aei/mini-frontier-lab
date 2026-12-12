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
    raise NotImplementedError("_digest")


@dataclass
class AuditLog:
    entries: list[dict[str, Any]] = field(default_factory=list)

    @property
    def head(self) -> str:
        raise NotImplementedError("head")

    def append(self, **record: Any) -> dict[str, Any]:
        raise NotImplementedError("append")

    def verify(self) -> int | None:
        """The position of the first entry that does not fit the chain, or None if all do."""
        raise NotImplementedError("verify")

    def save(self, path: Path) -> None:
        raise NotImplementedError("save")

    @classmethod
    def load(cls, path: Path) -> AuditLog:
        raise NotImplementedError("load")

    def totals(self, key: str = "tenant") -> dict[str, dict[str, float]]:
        """Requests, tokens and cost per tenant (or per ``key``): the chargeback."""
        raise NotImplementedError("totals")
