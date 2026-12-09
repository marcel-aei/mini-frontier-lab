---
name: new-lesson
description: Creates a new lesson (concept, whiteboard, program or build session) from the template and adds it to the chapter README. Use when a lesson should be added to a chapter of the course.
---

# Create a new lesson

1. Settle chapter and number: folder `act-N-.../NN-slug/lessons/`, next free number, slug in lowercase English with hyphens.
2. Pick the medium and copy the template:
   - concept with a formula, measurement or mechanism: `templates/lesson.ipynb` to `NN-slug.ipynb`
   - architecture, data flow, trade-off: `templates/lesson.excalidraw` to `NN-slug.excalidraw`
   - small live program: `templates/lesson.py` to `NN-slug.py`
   - build session: `templates/lesson.py` to `NN-build-slug.py`
3. Fill in the header: title `NN.M · Title`, table Chapter, Format, Length, Goal (one sentence, starts with a verb).
4. Keep the structure of `docs/lesson-format.md`: motivation (30 s), intuition with a central figure (90 s), at most two formulas with the same names as the code (60 s), measurement or demo (90 s), result, key takeaways, exercises and an interview question. No speaker notes: the notebook is shown on screen. Plain textbook tone. LaTeX only with KaTeX/MathJax-safe macros.
5. Write one exercise and its reference solution `solutions/exNN_slug.py`: runs without an API key, prints the result, checks it with `assert`. Link it from the Exercises section and add it to the exercise table of the chapter README.
6. Logic belongs in `src/lab/`, with a test in `tests/`. The notebook only imports.
7. If the lesson needs a frontier model, add a cassette in `data/fixtures/<chapter>/` (synthetic via a script like `scripts/make_synthetic_fixtures.py`, or real with `make record`) and label it.
8. Add a row to the lesson table of the chapter README.
9. Apply the skill `check-lesson` to the new file.
