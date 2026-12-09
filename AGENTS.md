# AGENTS.md

A short map for coding agents. Everything in this repo is in English: teaching text, comments, docstrings, identifiers, file and folder names.

## Commands

```bash
make setup                 # uv sync, install pre-commit hooks
make test                  # pytest: tests/ and every quest/test_boss.py
make lint                  # ruff check and ruff format --check, notebooks included
make lessons               # execute all notebooks (sample mode, tiny)
make check                 # check the lesson format (scripts/check_lesson.py)
make latex                 # render every formula with KaTeX and MathJax (needs Node)
make quest CHAPTER=01      # only the boss quest of one chapter
make fixtures              # regenerate the synthetic cassettes
make record                # record real cassettes (needs keys, costs cents)
```

## Structure

- `src/lab/` is the only package. New functionality belongs there, not in notebooks.
- A chapter is `act-N-.../NN-slug/` with `README.md`, `lessons/` and `quest/`.
- Lessons: `NN-slug.ipynb` (concept), `NN-slug.excalidraw` (whiteboard), `NN-slug.py` (program), `NN-build-slug.py` (build session).
- Cassettes live in `data/fixtures/<chapter>/`. Headers and keys are never stored.

## Rules

- Tests always run in sample mode. No test may touch the network.
- Changing a request format means regenerating the cassettes (`make fixtures`), otherwise strict replay fails. That is intended.
- Prices live only in `src/lab/core/cost.py`, with a date (`AS_OF`) and sources. Check them before every video.
- Notebooks: at most 80 code lines, at most 2 display formulas, formula symbols named as in the code, speaker notes as `> **Speaker:** ...`. Details in `docs/lesson-format.md`.
- LaTeX must render in Colab, VS Code and on GitHub: only `$...$` and `$$...$$` with KaTeX/MathJax-safe macros (no `\newcommand`, `\bm`, `\mathbb{1}`, `align`). `make check` and `make latex` enforce this.
- Notebooks are committed with outputs so plots are visible on GitHub; `nbstripout --keep-output` removes only metadata.
- Plots go through `lab.core.viz`: `viz.set_style()` (Computer Modern via mathtext), fixed colors per provider, a synthetic-data note in `viz.caption`.
- Always mark synthetic data as such, in the plot and in the cassette (`"synthetic": true`).
- New routes outside the adventure go to the root as `route-<name>/`.
