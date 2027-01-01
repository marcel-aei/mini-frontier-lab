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
    with urllib.request.urlopen(f"{HUB}/api/models/{model}/tree/{revision}", timeout=60) as r:
        return [f for f in json.load(r) if f["type"] == "file" and f["path"] not in SKIP]


def fetch(url: str, target: Path, size: int, sha256: str | None) -> None:
    digest, n = hashlib.sha256(), 0
    with urllib.request.urlopen(url, timeout=60) as r, target.open("wb") as out:
        while block := r.read(8 << 20):
            out.write(block)
            digest.update(block)
            n += len(block)
    if n != size or (sha256 and digest.hexdigest() != sha256):
        raise RuntimeError(f"{target.name}: {n} of {size} bytes, or not the file the hub names")


def main() -> None:
    model, revision = os.environ["MODEL"], os.environ["REVISION"]
    target = Path(os.environ["TARGET"])
    target.mkdir(parents=True, exist_ok=True)
    begin, total = time.time(), 0
    for f in files(model, revision):
        sha = (f.get("lfs") or {}).get("oid")
        for attempt in range(3):
            try:
                fetch(f"{HUB}/{model}/resolve/{revision}/{f['path']}", target / f["path"],
                      f["size"], sha)  # fmt: skip
                break
            except Exception as e:  # noqa: BLE001
                print(f"{f['path']}, attempt {attempt + 1}: {e}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(5)
        total += f["size"]
    print(json.dumps({"weights": {"seconds": round(time.time() - begin, 1), "bytes": total}}))


if __name__ == "__main__":
    main()
