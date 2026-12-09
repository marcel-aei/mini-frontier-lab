# AGENTS.md

A short map for coding agents. Everything in this repo is in English: teaching text, comments, docstrings, identifiers, file and folder names.

## Commands

```bash
make setup                 # uv sync, install pre-commit hooks
make test                  # pytest: tests/ (incl. all solutions) and every checkpoint/
make lint                  # ruff check and ruff format --check, notebooks included
make lessons               # execute all notebooks (sample mode, tiny)
make check                 # check the lesson format (scripts/check_lesson.py)
make latex                 # render every formula with KaTeX and MathJax (needs Node)
make checkpoint CHAPTER=01 # only the checkpoint of one chapter
make exercises CHAPTER=01  # run the reference solutions of one chapter
make fixtures              # regenerate synthetic cassettes (refuses to overwrite recorded ones)
make record CHAPTER=01     # record real cassettes (needs keys, costs cents)
make stages                # every build-session ladder ends at this commit
```

## Structure

- `src/lab/` is the only package. New functionality belongs there, not in notebooks.
- A chapter is `act-N-.../NN-slug/` with `README.md`, `lessons/`, `solutions/` and `checkpoint/`.
- Lessons: `NN-slug.ipynb` (concept), `NN-slug.excalidraw` (whiteboard), `NN-slug.py` (program), `NN-build-slug.py` (build session).
- Cassettes live in `data/fixtures/<chapter>/`. Headers and keys are never stored; `scripts/scan_secrets.py` checks it. The workflow *Record fixtures* records them on GitHub from the repository secrets.

## Rules

- Tests always run in sample mode. No test may touch the network.
- Changing a request format means new cassettes, otherwise strict replay fails. That is intended. Chapters with recorded cassettes (`"synthetic": false`, chapter 01) are re-recorded with the workflow *Record fixtures*; `make fixtures` only regenerates synthetic ones and needs `--force` to replace recorded ones.
- Prices live only in `src/lab/core/cost.py`, with a date (`AS_OF`) and sources. Check them before publishing a lesson.
- Notebooks: at most 80 code lines, at most 2 display formulas, formula symbols named as in the code, no speaker notes, no durations, no stage directions, sections Motivation, Result, Key takeaways, Exercises. Every exercise has a solution in `solutions/exNN_slug.py` that runs without a key; `tests/test_solutions.py` executes them all. Details in `docs/lesson-format.md`.
- LaTeX must render in Colab, VS Code and on GitHub: only `$...$` and `$$...$$` with KaTeX/MathJax-safe macros (no `\newcommand`, `\bm`, `\mathbb{1}`, `align`). `make check` and `make latex` enforce this.
- Notebooks are committed with outputs so plots are visible on GitHub; `nbstripout --keep-output` removes only metadata.
- Plots go through `lab.core.viz`: `viz.set_style()` (Computer Modern via mathtext), fixed colors per provider, a synthetic-data note in `viz.caption`.
- Always mark synthetic data as such, in the plot and in the cassette (`"synthetic": true`).
- Every measured share carries its n and a 95 percent interval (`lab.core.stats.share`, error bars from `error_bars`). Say when a number is a calculation and not a measurement, and do not draw conclusions from differences inside the intervals.
- Tone: plain and technical, like a good textbook. No game vocabulary.

## Build-session ladders

- A branch `stage/NN-slug` builds a chapter's code in one commit per step, starting from stubs with red tests. Its last commit must equal the current code: `src/`, `tests/`, `data/fixtures/`, the chapter's `checkpoint/` and `solutions/`, `pyproject.toml` and `uv.lock`. Lesson text and notebooks may differ.
- The CI job `test` checks this (`scripts/check_stages.py`). A pull request that changes any of these paths fails it until the ladder is rebuilt.
- Rebuilding: put the step commits again on top of the pull request's head, so that the last step has exactly its tree (`git diff --stat HEAD stage/NN-slug -- src tests` is empty). Force-push `stage/NN-slug`, then re-run the CI job of the pull request. Never open a pull request from a ladder and never merge one.
