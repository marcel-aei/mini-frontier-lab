"""Fetch the model's files before the engine starts: ``MODEL`` at ``REVISION`` into ``TARGET``.

The revision is a commit, so every start serves the same weights, and each large file is checked
against the SHA-256 the hub states for it. The seconds and bytes go to standard output as one
line of JSON, a part of the cold start (lesson 15.3).
"""

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path

HUB = os.environ.get("HUB", "https://huggingface.co")
SKIP = (".gitattributes", "README.md", "train.json")


def files(model: str, revision: str) -> list[dict]:
    raise NotImplementedError


def fetch(url: str, target: Path, size: int, sha256: str | None) -> None:
    raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
