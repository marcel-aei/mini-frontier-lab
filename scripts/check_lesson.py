"""Checks lessons against the lesson format (docs/lesson-format.md).

    uv run python scripts/check_lesson.py                  # all lessons
    uv run python scripts/check_lesson.py PATH [PATH ...]

Rules for notebooks:
* header cell with title "# NN.M · ..." and a table (Chapter, Format, Goal)
* sections Motivation, Result, Key takeaways, Exercises and an interview question
* at most 2 display LaTeX formulas ($$ ... $$), each on its own lines with blank lines around
* only LaTeX commands that render in KaTeX and MathJax (Colab, VS Code, GitHub)
* at most 80 lines of code (excluding blank lines and pure comments)
* at most 800 words of text from Motivation up to Key takeaways, formulas not counted: one
  question per lesson, and a second question is a second lesson
* no speaker notes: the notebook is what the viewer sees, the narration lives outside it
Rules for .py lessons: docstring with title "NN.M · ..."
Rules for .excalidraw: valid JSON with a title text "NN.M · ..."
Rules for all chapter content (lessons, chapter and checkpoint READMEs, solutions): no durations
such as "5 min" and no stage directions such as "in this video" or "next short". The text is what
the reader sees; how long something takes and how it is presented do not belong in it.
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
MAX_WORDS = 800
# Commands that break in at least one of KaTeX (VS Code) and MathJax (Colab, GitHub).
UNSAFE_LATEX = re.compile(
    r"\\(?:mathbb\{\d|newcommand|def\b|DeclareMathOperator|usepackage|bm\{|mathds|textsc|"
    r"begin\{(?:align|eqnarray)\}|\\\[)"
)
# A doubled backslash before a command (\\frac) is a line break followed by text in both
# renderers, not the command: it comes from escaping a formula twice in generated notebooks.
DOUBLED_BACKSLASH = re.compile(r"\\\\[A-Za-z,;!]")
# Durations ("5 min", "30 to 60 minutes") and stage directions do not belong in chapter content.
DURATION = re.compile(
    r"\b\d+\s*(?:(?:-|–|to)\s*\d+\s*)?(?:min|mins|minutes?)\b|\|\s*Length\s*\|", re.I
)
STAGE_DIRECTION = re.compile(
    r"\b(?:in|for|of) (?:this|the|the next|a|each) (?:video|short|episode|recording)\b"
    r"|\bnext (?:video|short|episode)\b|\bspeaker\b|\bvoice-?over\b",
    re.I,
)
# Placeholders a generated lesson can keep when its text was never filled in: a marker word, a
# format field, a one-letter bullet, or a Result section with no text.
PLACEHOLDER = re.compile(r"\b(?:TBD|TODO|PENDING|FIXME)\b|\{(?:result|k\d)\}|^- \w$", re.M)


def words(md: str) -> int:
    """Words of the lesson's text from Motivation up to Key takeaways, without formulas."""
    body = re.split(r"^## Key takeaways", md, flags=re.M)[0].split("## Motivation", 1)[-1]
    body = re.sub(r"\$\$.*?\$\$", "X", body, flags=re.S)
    body = re.sub(r"\$[^$]*\$", "X", body)
    return len(re.findall(r"[A-Za-z0-9][\w'\-.]*", body))


def check_notebook(path: Path) -> list[str]:
    nb = nbformat.read(path, as_version=4)
    errors = []
    md = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    first = nb.cells[0].source if nb.cells else ""
    if not (first.startswith("# ") and TITLE.search(first)):
        errors.append("header cell needs '# NN.M · Title'")
    if "| Chapter | Format | Goal |" not in first:
        errors.append("header cell needs the table Chapter/Format/Goal")
    for section in (
        "## Motivation",
        "## Result",
        "## Key takeaways",
        "## Exercises",
        "**Interview question:**",
    ):
        if section not in md:
            errors.append(f"missing section: {section}")
    headings = re.findall(r"^## .+$", md, flags=re.M)
    for heading in sorted({h for h in headings if headings.count(h) > 1}):
        errors.append(f"heading appears twice: {heading}")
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
        doubled = DOUBLED_BACKSLASH.search(cell.source)
        if doubled:
            errors.append(f"doubled backslash, escaped twice: {doubled.group(0)}")
    code_lines = sum(
        1
        for c in nb.cells
        if c.cell_type == "code"
        for line in c.source.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    if code_lines > MAX_CODE_LINES:
        errors.append(f"{code_lines} lines of code, at most {MAX_CODE_LINES} allowed")
    placeholder = PLACEHOLDER.search(md)
    if placeholder:
        errors.append(f"placeholder left in the text: {placeholder.group(0)!r}")
    result = re.split(r"^## Result", md, flags=re.M)[-1].split("## Key takeaways")[0]
    if "## Result" in md and len(re.findall(r"[A-Za-z]+", result)) < 20:
        errors.append("the Result section has no text")
    n_words = words(md)
    if n_words > MAX_WORDS:
        errors.append(
            f"{n_words} words of text, at most {MAX_WORDS}: shorten it or split the lesson"
        )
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


def reader_text(path: Path) -> str:
    """The text a reader sees: Markdown cells, whiteboard texts, or the whole file."""
    if path.suffix == ".ipynb":
        nb = nbformat.read(path, as_version=4)
        return "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    if path.suffix == ".excalidraw":
        doc = json.loads(path.read_text("utf-8"))
        return "\n".join(e.get("text", "") for e in doc.get("elements", []))
    return path.read_text("utf-8")


def check_tone(path: Path) -> list[str]:
    try:
        text = reader_text(path)
    except (json.JSONDecodeError, ValueError):
        return []  # reported by the format check
    errors = []
    for rule, pattern in (
        ("duration", DURATION),
        ("stage direction", STAGE_DIRECTION),
        ("placeholder", PLACEHOLDER),
    ):
        for m in pattern.finditer(text):
            errors.append(f"{rule} does not belong in chapter content: {m.group(0)!r}")
    return errors


def default_paths() -> list[Path]:
    patterns = (
        "act-*/*/lessons/*.*",
        "act-*/*/README.md",
        "act-*/*/checkpoint/README.md",
        "act-*/*/solutions/*.py",
    )
    return sorted(p for pattern in patterns for p in ROOT.glob(pattern))


def main(paths: list[Path]) -> int:
    paths = paths or default_paths()
    checkers = {".ipynb": check_notebook, ".py": check_py, ".excalidraw": check_excalidraw}
    bad = 0
    for p in paths:
        if p.suffix not in (*checkers, ".md"):
            continue
        is_lesson = p.parent.name == "lessons" and p.suffix in checkers
        errors = (checkers[p.suffix](p) if is_lesson else []) + check_tone(p)
        rel = p.resolve().relative_to(ROOT)
        print(f"{'ok' if not errors else 'FAILED':>6}  {rel}")
        for e in errors:
            print(f"        - {e}")
        bad += bool(errors)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main([Path(a) for a in sys.argv[1:]]))
