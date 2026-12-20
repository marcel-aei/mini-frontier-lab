# AGENTS.md

A short map for coding agents. Everything in this repo is in English: teaching text, comments, docstrings, identifiers, file and folder names.

The course has 16 chapters in three acts around one scenario (a synthetic mid-sized customer, generated from a seed) and one loop: eval, verifier, environment, training, eval. The map is in `README.md`.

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
make stage CHAPTER=01      # check out the build-session ladder of one chapter
make format                # ruff format and ruff check --fix
```

## Structure

- `src/lab/` is the only package. New functionality belongs there, not in notebooks.
- A chapter is `act-N-.../NN-slug/` with `README.md`, `lessons/`, `solutions/` and `checkpoint/`, plus a design doc `design/NN-slug.md` (template `templates/design-doc.md`).
- Lessons: `NN-slug.ipynb` (concept), `NN-slug.excalidraw` (whiteboard), `NN-slug.py` (program), `NN-build-slug.py` (build session).
- Cassettes live in `data/fixtures/<chapter>/`. Headers and keys are never stored; `scripts/scan_secrets.py` checks it. The workflow *Record fixtures* records them on GitHub from the repository secrets.

## Rules

- Tests always run in sample mode. No test may touch the network.
- Changing a request format means new cassettes, otherwise strict replay fails. That is intended. Chapters with recorded cassettes (`"synthetic": false`, chapters 01 to 06, and the teacher episodes of chapter 10) are re-recorded with the workflow *Record fixtures*; `make fixtures` only regenerates synthetic ones and needs `--force` to replace recorded ones. Chapter 07 makes no API calls: its recordings are CPU training runs in `data/fixtures/07`, trained again with `scripts/train_chapter07.py`. Chapter 08 makes no API calls either: its recordings in `data/fixtures/08` are a sample of FineWeb-Edu drawn from Hugging Face (`scripts/sample_chapter08.py`, needs `--with pyarrow`), the counts of Qwen's tokenizer (`scripts/record_chapter08.py`, needs `--with tokenizers`), and the lab's tokenizer with four CPU training runs (`scripts/train_chapter08.py`). Chapters 09 to 11 add CPU training runs and GPU runs; what it takes to record each of them again, and in which order, is in `docs/reproducing.md`.
- Prices live only in `src/lab/core/cost.py`, with a date (`AS_OF`) and sources. Check them before publishing a lesson.
- Notebooks: one question each, at most 800 words of text, at most 80 code lines, at most 2 display formulas, formula symbols named as in the code, no speaker notes, no durations, no stage directions, sections Motivation, Result, Key takeaways, Exercises. Every exercise has a solution in `solutions/exNN_slug.py` that runs without a key; `tests/test_solutions.py` executes them all. Details in `docs/lesson-format.md`.
- LaTeX must render in Colab, VS Code and on GitHub: only `$...$` and `$$...$$` with KaTeX/MathJax-safe macros (no `\newcommand`, `\bm`, `\mathbb{1}`, `align`). `make check` and `make latex` enforce this.
- Notebooks are committed with outputs so plots are visible on GitHub; `nbstripout --keep-output` removes only metadata.
- Plots go through `lab.core.viz`: `viz.set_style()` (Computer Modern via mathtext), fixed colors per provider, a synthetic-data note in `viz.caption`.
- Always mark synthetic data as such, in the plot and in the cassette (`"synthetic": true`).
- Every measured share carries its n and a 95 percent interval (`lab.core.stats.share`, error bars from `error_bars`). Say when a number is a calculation and not a measurement, and do not draw conclusions from differences inside the intervals.
- Every chapter starts from a problem of the customer, stated in its README under "The customer's problem". A new lesson needs such a reason; a topic without one goes to `ATLAS.md`.
- Every chapter has one interview exercise marked "without AI" in its README, with a reference solution `solutions/interview_slug.py` that runs like the others. Do not solve it for the reader in lesson text.
- A lesson on a volatile topic hangs on an invariant that will still hold in five years (context budget, interface, state, verifier) and names today's product only as an example. Moving topics live in `docs/state-of-the-art.md`.
- Tone: plain and technical, like a good textbook. No game vocabulary.

## Build-session ladders

- A branch `stage/NN-slug` builds a chapter's code in one commit per step, starting from stubs with red tests. Its last commit must equal the current code: `src/`, `tests/`, `data/fixtures/`, the chapter's `checkpoint/` and `solutions/`, `pyproject.toml` and `uv.lock`. Lesson text and notebooks may differ.
- The CI job `test` checks this (`scripts/check_stages.py`). A pull request that changes any of these paths fails it until the ladder is rebuilt. A ladder whose chapter folder is not yet in the commit (the chapter is still in its own pull request) is skipped.
- Rebuilding: put the step commits again on top of the pull request's head, so that the last step has exactly its tree (`git diff --stat HEAD stage/NN-slug -- src tests` is empty). Force-push `stage/NN-slug`, then re-run the CI job of the pull request. Never open a pull request from a ladder and never merge one.
