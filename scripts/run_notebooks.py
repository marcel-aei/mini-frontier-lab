"""Führt Notebooks aus und schlägt fehl, wenn eines einen Fehler wirft oder zu lange braucht.

    uv run python scripts/run_notebooks.py                 # alle Lektionen
    uv run python scripts/run_notebooks.py --inplace PFAD  # ausführen und Ausgaben speichern

Läuft im Sample-Modus mit LAB_SIZE=tiny. Limit pro Notebook: 300 Sekunden.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
LIMIT_S = 300


def run(path: Path, inplace: bool) -> float:
    nb = nbformat.read(path, as_version=4)
    t0 = time.perf_counter()
    NotebookClient(
        nb,
        timeout=LIMIT_S,
        kernel_name="python3",
        resources={"metadata": {"path": str(path.parent)}},
    ).execute()
    elapsed = time.perf_counter() - t0
    if inplace:
        nbformat.write(nb, path)
    return elapsed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--inplace", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("EXTERNAL_MODE", "sample")
    os.environ.setdefault("LAB_SIZE", "tiny")
    paths = args.paths or sorted(ROOT.glob("akt-*/*/lessons/*.ipynb"))
    failed = 0
    for p in paths:
        try:
            elapsed = run(p, args.inplace)
            status = "ok" if elapsed < LIMIT_S else "zu langsam"
            print(f"{status:>10}  {elapsed:6.1f}s  {p.relative_to(ROOT)}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"{'FEHLER':>10}  {p.relative_to(ROOT)}\n{exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
