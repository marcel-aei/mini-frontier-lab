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
  the redactor in ``lab.gateway.batches``, and every later mention of a name found once. What none
  of the rules recognizes goes out unchanged. Lesson 06.5 measures how often.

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
        return source[self.start : self.end]


@dataclass
class Vault:
    """The tenant's table of tokens. ``key`` is the tenant's secret; it never leaves the gateway."""

    key: bytes
    values: dict[str, str] = field(default_factory=dict)  # token -> value
    tokens: dict[tuple[str, str], str] = field(default_factory=dict)  # (kind, value) -> token
    _known: re.Pattern | None = field(default=None, repr=False)

    def token(self, kind: str, value: str) -> str:
        norm = " ".join(value.split()).lower()
        if (kind, norm) in self.tokens:
            return self.tokens[(kind, norm)]
        digest = hmac.new(self.key, f"{kind}:{norm}".encode(), hashlib.sha256).hexdigest()
        for length in (6, 8, 10, 12):  # longer only on a collision
            token = f"[{kind}_{digest[:length]}]"
            if token not in self.values:
                break
        self.values[token] = value
        self.tokens[(kind, norm)] = token
        self._known = None
        return token

    def known(self) -> re.Pattern | None:
        """One pattern for every value the vault holds, longest first, case-insensitive."""
        if self._known is None and self.tokens:
            values = sorted({v for _, v in self.tokens}, key=len, reverse=True)
            self._known = re.compile(
                r"(?<![\w.@-])(" + "|".join(re.escape(v) for v in values) + r")(?![\w@-])",
                re.IGNORECASE,
            )
        return self._known

    def kind_of(self, value: str) -> tuple[str, str]:
        norm = " ".join(value.split()).lower()
        return next((k, t) for (k, v), t in self.tokens.items() if v == norm)

    def restore(self, text: str) -> str:
        return TOKEN.sub(lambda m: self.values.get(m[0], m[0]), text)

    def unknown(self, text: str) -> list[str]:
        """Tokens in ``text`` that this vault did not issue: made up, or another tenant's."""
        return [m[0] for m in TOKEN.finditer(text) if m[0] not in self.values]

    def forget(self) -> None:
        """Crypto-shredding: without the table and the key, no token can be resolved again."""
        self.values.clear()
        self.tokens.clear()
        self.key = b""
        self._known = None


# --- detection in free text ------------------------------------------------------------------

RULES = ("patterns", "names", "repeat")


@dataclass(frozen=True)
class Detector:
    """Finds personal data in free text: the redactor of ``lab.gateway.batches`` (``patterns``
    for the formats, ``names`` for the names after a title or on its list), plus ``repeat``:
    every later mention of a name found once, and of each of its parts. ``extra`` are more name
    rules, regular expressions whose group 1 is the name."""

    rules: tuple[str, ...] = RULES
    extra: tuple[str, ...] = ()

    def find(self, text: str, also: tuple[Span, ...] | list[Span] = ()) -> list[Span]:
        """The spans to replace, without overlaps, longer spans first. ``also`` are spans found
        by another detector, a named-entity model for example; ``repeat`` extends to them."""
        found: list[Span] = list(also)
        for s in redact_spans(text):
            if s.kind == "name" and "names" not in self.rules:
                continue
            if s.kind != "name" and "patterns" not in self.rules:
                continue
            found.append(Span(s.start, s.end, s.kind.upper(), "redactor"))
        for i, pattern in enumerate(self.extra):
            found += [Span(m.start(1), m.end(1), "NAME", f"extra-{i}")
                      for m in re.finditer(pattern, text)]  # fmt: skip
        if "repeat" in self.rules:
            names = {s.text(text) for s in found if s.kind == "NAME"}
            words = {w for n in names for w in re.split(r"[ ,]+", n) if len(w) > 2} | names
            if words:
                alts = "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))
                for m in re.finditer(rf"(?<![\w.@-])({alts})(?![\w@-])", text, re.IGNORECASE):
                    found.append(Span(m.start(), m.end(), "NAME", "repeat"))
        out: list[Span] = []
        for s in sorted(found, key=lambda s: (-(s.end - s.start), s.start)):
            if not _overlaps(s, out):
                out.append(s)
        return sorted(out, key=lambda s: s.start)


def _overlaps(span: Span, taken: list[Span]) -> bool:
    return any(span.start < t.end and t.start < span.end for t in taken)


@dataclass
class Pseudonymizer:
    """Replaces personal data with the vault's tokens: by field in JSON, by detector in text."""

    vault: Vault
    fields: dict[str, str] = field(default_factory=dict)  # JSON key -> kind
    detector: Detector = field(default_factory=Detector)
    counts: dict[str, int] = field(default_factory=dict)  # kind -> values replaced

    def _count(self, kind: str) -> None:
        self.counts[kind] = self.counts.get(kind, 0) + 1

    def text(self, text: str) -> str:
        out = text
        known = self.vault.known()
        if known is not None:  # values the vault already holds, wherever they appear
            out = known.sub(lambda m: self._known_token(m[0]), out)
        spans = self.detector.find(out)
        for s in reversed(spans):
            value = s.text(out)
            if TOKEN.fullmatch(value):
                continue
            kind = s.kind
            self._count(kind)
            out = out[: s.start] + self.vault.token(kind, value) + out[s.end :]
        return out

    def _known_token(self, value: str) -> str:
        kind, token = self.vault.kind_of(value)
        self._count(kind)
        return token

    def value(self, obj: Any, key: str = "") -> Any:
        if isinstance(obj, dict):
            return {k: self.value(v, k) for k, v in obj.items()}
        if isinstance(obj, list):
            return [self.value(v, key) for v in obj]
        if isinstance(obj, str):
            if key in self.fields and obj:
                self._count(self.fields[key])
                return self.vault.token(self.fields[key], obj)
            return self.text(obj)
        return obj

    def json_or_text(self, content: str) -> str:
        """A tool result: JSON is replaced field by field, anything else as text."""
        try:
            data = json.loads(content)
        except ValueError:
            return self.text(content)
        if not isinstance(data, dict | list):
            return self.text(content)
        self.value(self._fields_first(data))  # register field values before the free text
        return json.dumps(self.value(data), ensure_ascii=False)

    def _fields_first(self, data: Any) -> Any:
        if isinstance(data, dict):
            for k, v in data.items():
                if k in self.fields and isinstance(v, str) and v:
                    self.vault.token(self.fields[k], v)
                else:
                    self._fields_first(v)
        elif isinstance(data, list):
            for v in data:
                self._fields_first(v)
        return {}


def restore(obj: Any, vault: Vault) -> Any:
    """Every token in ``obj`` (a string, or JSON-like arguments) replaced by its value."""
    if isinstance(obj, dict):
        return {k: restore(v, vault) for k, v in obj.items()}
    if isinstance(obj, list):
        return [restore(v, vault) for v in obj]
    if isinstance(obj, str):
        return vault.restore(obj)
    return obj
