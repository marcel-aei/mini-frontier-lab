"""Claude-Code-Hook nach jeder Dateiänderung: ruff für .py und .ipynb, nbstripout für .ipynb.

Liest das Hook-JSON von stdin. Gibt Lint-Fehler auf stderr aus und beendet sich dann mit Code 2,
damit Claude sie sieht und korrigiert. Ändert nie Dateien außerhalb des Repos.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    raw = (payload.get("tool_input") or {}).get("file_path") or (
        payload.get("tool_input") or {}
    ).get("notebook_path")
    if not raw:
        return 0
    path = Path(raw).resolve()
    if ROOT not in path.parents or path.suffix not in (".py", ".ipynb") or not path.exists():
        return 0
    if path.suffix == ".ipynb":
        subprocess.run(["nbstripout", "--keep-output", str(path)], check=False)
    subprocess.run(["ruff", "format", "--quiet", str(path)], check=False)
    lint = subprocess.run(
        ["ruff", "check", "--fix", "--quiet", str(path)], capture_output=True, text=True
    )
    if lint.returncode != 0:
        print(lint.stdout + lint.stderr, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
