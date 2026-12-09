"""Fail if an API key appears in recorded files.

Checks three things in every file below the given paths:

* the exact values of the keys in the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY,
  GEMINI_API_KEY), so a key is found even if its format changes,
* the first PREFIX_CHARS characters of each of these keys, so a cut-off key is found too,
* the known key formats and auth header names, as a second net.

It never prints a secret. For a JSON file it prints where the finding sits (the JSON path, for
example ``interactions[11].response.output[1].content[0].text``), the length of the match and
its first three characters, which is enough to tell a key from model text.

    uv run python scripts/scan_secrets.py data/fixtures/01
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Iterator
from pathlib import Path

KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")
PREFIX_CHARS = 16
PATTERNS = {
    "Anthropic key format": re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    "OpenAI key format": re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "Google key format": re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    "auth header": re.compile(r"(?i)\"(?:x-api-key|x-goog-api-key|authorization)\"\s*:"),
}


def _strings(obj, path: str = "") -> Iterator[tuple[str, str]]:
    """Every string in a JSON value, keys included, with its JSON path."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield f"{path}.{k} (key)", k
            yield from _strings(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        yield path or "$", obj


def findings(text: str, secrets: dict[str, str]) -> list[str]:
    """Kinds of findings in ``text``, each with a location but never the secret."""
    try:
        parts = list(_strings(json.loads(text)))
    except ValueError:
        parts = [("text", text)]
    found = []
    for name, value in secrets.items():
        if value in text:
            found.append(f"value of {name}")
        elif value[:PREFIX_CHARS] in text:
            found.append(f"first {PREFIX_CHARS} characters of {name}")
    for kind, pattern in PATTERNS.items():
        # The header names are looked for in the raw text, where the quotes still are.
        if kind == "auth header":
            if pattern.search(text):
                found.append(kind)
            continue
        for where, s in parts:
            for m in pattern.finditer(s):
                found.append(f"{kind} at {where}, {len(m.group())} chars, starts {m.group()[:3]!r}")
    return found


def main(paths: list[str]) -> int:
    secrets = {v: os.environ[v] for v in KEY_VARS if len(os.environ.get(v, "")) >= PREFIX_CHARS}
    files = [
        f for p in map(Path, paths) for f in ([p] if p.is_file() else p.rglob("*")) if f.is_file()
    ]
    bad = 0
    for f in files:
        hits = findings(f.read_text("utf-8", errors="ignore"), secrets)
        for hit in hits:
            print(f"SECRET  {f}: {hit}")
        bad += bool(hits)
    print(f"{len(files)} files scanned, {len(secrets)} key values checked, {bad} with findings")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or ["data/fixtures"]))
