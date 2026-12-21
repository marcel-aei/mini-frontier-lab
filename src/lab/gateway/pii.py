"""Pseudonyms before the model: find personal data, replace it with tokens, restore it afterwards.

A gateway between the customer's systems and a model provider can keep personal data from
leaving: every name, address, phone number, email address and serial number in a request is
replaced by a token such as ``[EMAIL_3f9a1c]`` before the request goes out, and every token in the
answer is replaced by its value again before a tool runs or a person reads it. The table that maps
tokens to values (the ``Vault``) stays with the customer.

Two kinds of input need two kinds of detection:

* **Structured fields.** A tool result is JSON, and the customer's data map says which fields hold
  personal data (``customer``, ``customer_email``, ``serial``). Those are replaced by field, so
  nothing is missed that the map names.
* **Free text.** A customer's message, a history entry or an installer's request is prose. A
  detector (``Detector``) finds what its rules recognize: the patterns and the list of names of
  the detector in ``lab.gateway.batches``, and every later mention of a name found once. What none
  of the rules recognizes goes out unchanged. Lesson 06.12 measures how often.

Tokens are derived with a keyed hash (HMAC-SHA-256) from the tenant's key and the value: the same
value gets the same token in every request of a tenant, so a conversation stays consistent across
turns and the prompt cache still hits, while another tenant, with another key, gets other tokens.
Deleting a tenant's key and vault makes its tokens meaningless (crypto-shredding).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from dataclasses import dataclass, field
from typing import Any

from lab.gateway.batches import TYPES, redact_spans

KINDS = tuple(k.upper() for k in TYPES)  # NAME, STREET, POSTCODE, PHONE, EMAIL, SERIAL
TOKEN = re.compile(r"\[(" + "|".join(KINDS) + r")_([0-9a-f]{6,12})\]")
NOTE = (
    "\n\nPersonal data in this conversation is replaced by placeholders such as [EMAIL_3f9a1c] "
    "or [NAME_0b7d22]. Use a placeholder exactly as written wherever its value is needed, for "
    "example as the address of an email; the company's systems replace it with the real value."
)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str
    rule: str

    def text(self, source: str) -> str:
        raise NotImplementedError("text")


@dataclass
class Vault:
    """The tenant's table of tokens. ``key`` is the tenant's secret; it never leaves the gateway."""

    key: bytes
    values: dict[str, str] = field(default_factory=dict)  # token -> value
    tokens: dict[tuple[str, str], str] = field(default_factory=dict)  # (kind, value) -> token
    _known: re.Pattern | None = field(default=None, repr=False)

    def token(self, kind: str, value: str) -> str:
        raise NotImplementedError("token")

    def known(self) -> re.Pattern | None:
        """One pattern for every value the vault holds, longest first, case-insensitive."""
        raise NotImplementedError("known")

    def kind_of(self, value: str) -> tuple[str, str]:
        raise NotImplementedError("kind_of")

    def restore(self, text: str) -> str:
        raise NotImplementedError("restore")

    def unknown(self, text: str) -> list[str]:
        """Tokens in ``text`` that this vault did not issue: made up, or another tenant's."""
        raise NotImplementedError("unknown")

    def forget(self) -> None:
        """Crypto-shredding: without the table and the key, no token can be resolved again."""
        raise NotImplementedError("forget")


# --- detection in free text ------------------------------------------------------------------

RULES = ("patterns", "names", "repeat")


@dataclass(frozen=True)
class Detector:
    """Finds personal data in free text: the detector of ``lab.gateway.batches`` (``patterns``
    for the formats, ``names`` for the names after a title or on its list), plus ``repeat``:
    every later mention of a name found once, and of each of its parts. ``extra`` are more name
    rules, regular expressions whose group 1 is the name."""

    rules: tuple[str, ...] = RULES
    extra: tuple[str, ...] = ()

    def find(self, text: str, also: tuple[Span, ...] | list[Span] = ()) -> list[Span]:
        """The spans to replace, without overlaps, longer spans first. ``also`` are spans found
        by another detector, a named-entity model for example; ``repeat`` extends to them."""
        raise NotImplementedError("find")


def _overlaps(span: Span, taken: list[Span]) -> bool:
    raise NotImplementedError("_overlaps")


@dataclass
class Pseudonymizer:
    """Replaces personal data with the vault's tokens: by field in JSON, by detector in text."""

    vault: Vault
    fields: dict[str, str] = field(default_factory=dict)  # JSON key -> kind
    detector: Detector = field(default_factory=Detector)
    counts: dict[str, int] = field(default_factory=dict)  # kind -> values replaced

    def _count(self, kind: str) -> None:
        raise NotImplementedError("_count")

    def text(self, text: str) -> str:
        raise NotImplementedError("text")

    def _known_token(self, value: str) -> str:
        raise NotImplementedError("_known_token")

    def value(self, obj: Any, key: str = "") -> Any:
        raise NotImplementedError("value")

    def json_or_text(self, content: str) -> str:
        """A tool result: JSON is replaced field by field, anything else as text."""
        raise NotImplementedError("json_or_text")

    def _fields_first(self, data: Any) -> Any:
        raise NotImplementedError("_fields_first")


def restore(obj: Any, vault: Vault) -> Any:
    """Every token in ``obj`` (a string, or JSON-like arguments) replaced by its value."""
    raise NotImplementedError("restore")
