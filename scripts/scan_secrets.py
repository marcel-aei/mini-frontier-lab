"""Fail if an API key appears in recorded files.

Checks two things in every file below the given paths:

* the exact values of the keys in the environment (ANTHROPIC_API_KEY, OPENAI_API_KEY,
  GEMINI_API_KEY), so a key is found even if its format changes,
* the known key formats and auth header names, as a second net.

It prints only file names and the kind of finding, never the secret itself.

    uv run python scripts/scan_secrets.py data/fixtures/01
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY")
PATTERNS = {
    "Anthropic key format": re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    "OpenAI key format": re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "Google key format": re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    "auth header": re.compile(r"(?i)\"(?:x-api-key|x-goog-api-key|authorization)\"\s*:"),
}


def findings(text: str, secrets: dict[str, str]) -> list[str]:
    found = [f"value of {name}" for name, value in secrets.items() if value in text]
    found += [kind for kind, pattern in PATTERNS.items() if pattern.search(text)]
    return found


def main(paths: list[str]) -> int:
    secrets = {v: os.environ[v] for v in KEY_VARS if len(os.environ.get(v, "")) >= 8}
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
