---
name: check-lesson
description: Checks one or all lessons against the lesson format (header, sections, text and code length, formulas, portable LaTeX) and executes notebooks with the tiny config. Use before every commit that changes lessons and before recording a video.
---

# Check a lesson

1. Format: `uv run python scripts/check_lesson.py PATH` (without a path: all lessons). Fix every reported rule, never loosen the rule.
2. LaTeX: `make latex` (or `node scripts/latex/check_latex.mjs PATH` after `npm ci` in `scripts/latex`) renders every formula with KaTeX (VS Code) and MathJax (Colab, GitHub). Every error is a fix in the notebook.
3. Runtime: `uv run python scripts/run_notebooks.py --inplace PATH` for notebooks. Limit 300 s, target under 60 s on CPU. Outputs stay in the notebook so plots are visible on GitHub.
4. Look at the plots, do not just run them: labels do not overlap, axes have units, synthetic data is marked as such in the caption (`viz.caption`), no two y-axes, Computer Modern font.
5. Check the numbers in the text against the outputs: every number under "Result" must appear in a cell output. Run the lesson's solution (`make exercises CHAPTER=NN`).
6. Tone: no speaker notes, no durations, no stage directions such as "in this video" or "next short", no game vocabulary. `make check` catches most of it; read the text anyway.
7. Run `.py` lessons once, open `.excalidraw` on excalidraw.com and check readability in the 16:9 frame.
8. Report briefly: what was checked, what was changed, what is still open.
