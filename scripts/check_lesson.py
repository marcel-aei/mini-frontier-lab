"""Prüft Lektionen gegen das Lektionsformat (docs/lesson-format.md).

    uv run python scripts/check_lesson.py                  # alle Lektionen
    uv run python scripts/check_lesson.py PFAD [PFAD ...]

Regeln für Notebooks:
* Kopfzelle mit Titel "# NN.M · ..." und Tabelle (Kapitel, Format, Dauer, Lernziel)
* Abschnitte Hook, Ergebnis, "Was du jetzt kannst" und eine Interview-Frage
* höchstens 2 abgesetzte LaTeX-Formeln ($$ ... $$)
* höchstens 80 Zeilen Code (ohne Leerzeilen und reine Kommentare)
* mindestens ein Sprechertext ("> **Sprecher:**")
Regeln für .py-Lektionen: Docstring mit Titel "NN.M · ..."
Regeln für .excalidraw: gültiges JSON mit Titeltext "NN.M · ..."
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TITLE = re.compile(r"\d\d\.\d+ · ")
MAX_CODE_LINES = 80
MAX_FORMULAS = 2


def check_notebook(path: Path) -> list[str]:
    nb = nbformat.read(path, as_version=4)
    errors = []
    md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    first = nb.cells[0].source if nb.cells else ""
    if not (first.startswith("# ") and TITLE.search(first)):
        errors.append("Kopfzelle braucht '# NN.M · Titel'")
    if "| Kapitel | Format | Dauer | Lernziel |" not in first:
        errors.append("Kopfzelle braucht die Tabelle Kapitel/Format/Dauer/Lernziel")
    for section in ("## Hook", "## Ergebnis", "## Was du jetzt kannst", "**Interview-Frage:**"):
        if section not in md:
            errors.append(f"Abschnitt fehlt: {section}")
    if "> **Sprecher:**" not in md:
        errors.append("kein Sprechertext ('> **Sprecher:** ...')")
    formulas = md.count("$$") // 2
    if formulas > MAX_FORMULAS:
        errors.append(f"{formulas} Formeln, erlaubt sind {MAX_FORMULAS}")
    code_lines = sum(
        1
        for c in nb.cells
        if c.cell_type == "code"
        for line in c.source.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    if code_lines > MAX_CODE_LINES:
        errors.append(f"{code_lines} Codezeilen, erlaubt sind {MAX_CODE_LINES}")
    return errors


def check_py(path: Path) -> list[str]:
    head = path.read_text("utf-8")[:300]
    return [] if TITLE.search(head) else ["Docstring braucht 'NN.M · Titel'"]


def check_excalidraw(path: Path) -> list[str]:
    try:
        doc = json.loads(path.read_text("utf-8"))
    except json.JSONDecodeError as exc:
        return [f"kein gültiges JSON: {exc}"]
    texts = [e.get("text", "") for e in doc.get("elements", []) if e.get("type") == "text"]
    return [] if any(TITLE.search(t) for t in texts) else ["Titeltext 'NN.M · ...' fehlt"]


def main(paths: list[Path]) -> int:
    paths = paths or sorted(ROOT.glob("akt-*/*/lessons/*.*"))
    checkers = {".ipynb": check_notebook, ".py": check_py, ".excalidraw": check_excalidraw}
    bad = 0
    for p in paths:
        if p.suffix not in checkers:
            continue
        errors = checkers[p.suffix](p)
        rel = p.resolve().relative_to(ROOT)
        print(f"{'ok' if not errors else 'FEHLER':>6}  {rel}")
        for e in errors:
            print(f"        - {e}")
        bad += bool(errors)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main([Path(a) for a in sys.argv[1:]]))
