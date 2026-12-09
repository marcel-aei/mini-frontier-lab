"""Claude Code hook after every file change: ruff for .py and .ipynb, nbstripout for .ipynb.

Reads the hook JSON from stdin. Prints lint errors to stderr and then exits with code 2 so
Claude sees and fixes them. Never touches files outside the repo.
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
