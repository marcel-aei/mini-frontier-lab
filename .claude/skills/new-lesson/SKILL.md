---
name: new-lesson
description: Creates a new lesson (concept, whiteboard, program or build session) from the template and adds it to the chapter README. Use when a lesson should be added to a chapter of the course.
---

# Create a new lesson

1. Name the lesson's reason at the customer (see "The customer's problem" in the chapter README and the map in `README.md`). Without one, the topic goes to `ATLAS.md` instead of a lesson.
2. Settle chapter and number: folder `act-N-.../NN-slug/lessons/`, next free number, slug in lowercase English with hyphens.
3. Pick the medium and copy the template:
   - concept with a formula, measurement or mechanism: `templates/lesson.ipynb` to `NN-slug.ipynb`
   - architecture, data flow, trade-off: `templates/lesson.excalidraw` to `NN-slug.excalidraw`
   - small live program: `templates/lesson.py` to `NN-slug.py`
   - build session: `templates/lesson.py` to `NN-build-slug.py`
4. Fill in the header: title `NN.M · Title`, table Chapter, Format, Goal (one sentence, starts with a verb).
5. Keep the structure of `docs/lesson-format.md`: one question per lesson, at most 800 words of text from Motivation up to Key takeaways (a second question is a second lesson); motivation, intuition with a central figure, at most two formulas with the same names as the code, measurement or demo, result, key takeaways, exercises and an interview question. No speaker notes, durations or stage directions. Plain textbook tone. LaTeX only with KaTeX/MathJax-safe macros. Every measured share with its n and a 95 percent interval (`lab.core.stats`).
6. Write one exercise and its reference solution `solutions/exNN_slug.py`: runs without an API key, prints the result, checks it with `assert`. Link it from the Exercises section and add it to the exercise table of the chapter README.
7. Logic belongs in `src/lab/`, with a test in `tests/`. The notebook only imports.
8. If the lesson needs a frontier model, add a cassette in `data/fixtures/<chapter>/` (synthetic via a script like `scripts/make_synthetic_fixtures.py`, or real with `make record`) and label it.
9. Add a row to the lesson table of the chapter README, in the block where it belongs: the lesson's question and the answer its measurement gives, with the number to remember.
10. Apply the skill `check-lesson` to the new file.
11. Update the chapter's design doc in `design/` if the lesson adds a measurement or a decision.
