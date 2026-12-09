---
name: new-lesson
description: Creates a new lesson (short, whiteboard, program or build session) from the template and adds it to the chapter README. Use when a lesson should be added to a chapter of the adventure.
---

# Create a new lesson

1. Settle chapter and number: folder `act-N-.../NN-slug/lessons/`, next free number, slug in lowercase English with hyphens.
2. Pick the medium and copy the template:
   - concept with a formula, measurement or mechanism: `templates/lesson.ipynb` to `NN-slug.ipynb`
   - architecture, data flow, trade-off: `templates/lesson.excalidraw` to `NN-slug.excalidraw`
   - small live program: `templates/lesson.py` to `NN-slug.py`
   - build session: `templates/lesson.py` to `NN-build-slug.py`
3. Fill in the header: title `NN.M · Title`, table Chapter, Format, Length, Goal (one sentence, starts with a verb).
4. Keep the 5-minute timeline (`docs/lesson-format.md`): hook (30 s), intuition with a hero visual (90 s), at most two formulas with the same names as the code (60 s), measurement or demo (90 s), result and "What you can do now" with an interview question (30 s). Speaker notes as `> **Speaker:** ...` in Markdown cells. LaTeX only with KaTeX/MathJax-safe macros.
5. Logic belongs in `src/lab/`, with a test in `tests/`. The notebook only imports.
6. If the lesson needs a frontier model, add a cassette in `data/fixtures/<chapter>/` (synthetic via a script like `scripts/make_synthetic_fixtures.py`, or real with `make record`) and label it.
7. Add a row to the lesson table of the chapter README.
8. Apply the skill `check-lesson` to the new file.
