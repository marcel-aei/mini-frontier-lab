"""Checks lessons against the lesson format (docs/lesson-format.md).

    uv run python scripts/check_lesson.py                  # all lessons
    uv run python scripts/check_lesson.py PATH [PATH ...]

Rules for notebooks:
* header cell with title "# NN.M · ..." and a table (Chapter, Format, Length, Goal)
* sections Motivation, Result, Key takeaways, Exercises and an interview question
* at most 2 display LaTeX formulas ($$ ... $$), each on its own lines with blank lines around
* only LaTeX commands that render in KaTeX and MathJax (Colab, VS Code, GitHub)
* at most 80 lines of code (excluding blank lines and pure comments)
* no speaker notes: the notebook is what the viewer sees, the narration lives outside it
Rules for .py lessons: docstring with title "NN.M · ..."
Rules for .excalidraw: valid JSON with a title text "NN.M · ..."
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
# Commands that break in at least one of KaTeX (VS Code) and MathJax (Colab, GitHub).
UNSAFE_LATEX = re.compile(
    r"\\(?:mathbb\{\d|newcommand|def\b|DeclareMathOperator|usepackage|bm\{|mathds|textsc|"
    r"begin\{(?:align|eqnarray)\}|\\\[)"
)


def check_notebook(path: Path) -> list[str]:
    nb = nbformat.read(path, as_version=4)
    errors = []
    md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    first = nb.cells[0].source if nb.cells else ""
    if not (first.startswith("# ") and TITLE.search(first)):
        errors.append("header cell needs '# NN.M · Title'")
    if "| Chapter | Format | Length | Goal |" not in first:
        errors.append("header cell needs the table Chapter/Format/Length/Goal")
    for section in (
        "## Motivation",
        "## Result",
        "## Key takeaways",
        "## Exercises",
        "**Interview question:**",
    ):
        if section not in md:
            errors.append(f"missing section: {section}")
    if "**Speaker:**" in md:
        errors.append("speaker notes do not belong in the notebook (it is shown on screen)")
    formulas = md.count("$$") // 2
    if formulas > MAX_FORMULAS:
        errors.append(f"{formulas} formulas, at most {MAX_FORMULAS} allowed")
    for cell in nb.cells:
        if cell.cell_type != "markdown":
            continue
        lines = cell.source.splitlines()
        for line in lines:
            if line.strip() == "$$" or not line.strip().startswith("$$"):
                continue
            errors.append(f"'$$' must stand alone on its line: {line.strip()[:40]}")
        for i, line in enumerate(lines):
            opening = line.strip() == "$$" and lines[: i + 1].count("$$") % 2 == 1
            if opening and i > 0 and lines[i - 1].strip():
                errors.append("display formula needs a blank line before '$$'")
        bad = UNSAFE_LATEX.search(cell.source)
        if bad:
            errors.append(f"LaTeX command not portable to KaTeX/MathJax: {bad.group(0)}")
    code_lines = sum(
        1
        for c in nb.cells
        if c.cell_type == "code"
        for line in c.source.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    if code_lines > MAX_CODE_LINES:
        errors.append(f"{code_lines} lines of code, at most {MAX_CODE_LINES} allowed")
    return errors


def check_py(path: Path) -> list[str]:
    head = path.read_text("utf-8")[:300]
    return [] if TITLE.search(head) else ["docstring needs 'NN.M · Title'"]


def check_excalidraw(path: Path) -> list[str]:
    try:
        doc = json.loads(path.read_text("utf-8"))
    except json.JSONDecodeError as exc:
        return [f"not valid JSON: {exc}"]
    texts = [e.get("text", "") for e in doc.get("elements", []) if e.get("type") == "text"]
    return [] if any(TITLE.search(t) for t in texts) else ["title text 'NN.M · ...' missing"]


def main(paths: list[Path]) -> int:
    paths = paths or sorted(ROOT.glob("act-*/*/lessons/*.*"))
    checkers = {".ipynb": check_notebook, ".py": check_py, ".excalidraw": check_excalidraw}
    bad = 0
    for p in paths:
        if p.suffix not in checkers:
            continue
        errors = checkers[p.suffix](p)
        rel = p.resolve().relative_to(ROOT)
        print(f"{'ok' if not errors else 'FAILED':>6}  {rel}")
        for e in errors:
            print(f"        - {e}")
        bad += bool(errors)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main([Path(a) for a in sys.argv[1:]]))
