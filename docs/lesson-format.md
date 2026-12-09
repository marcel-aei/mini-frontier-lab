# Lesson Format

A lesson is one file. The extension shows the medium.

| Format | File | What for |
|---|---|---|
| Concept | `NN-slug.ipynb` | One formula, one measurement, one mechanism |
| Whiteboard | `NN-slug.excalidraw` | Architecture, data flow, trade-off |
| Program | `NN-slug.py` | Run a small program |
| Build session | `NN-build-slug.py` + branch `stage/NN-slug` | Build the chapter into the backbone, one commit per step |
| Exercise solution | `solutions/exNN_slug.py` | Reference solution, runs without a key, checks its own result, run by CI |
| Checkpoint | `checkpoint/test_checkpoint.py` + `checkpoint/README.md` | A measurable goal that CI checks |

A concept lesson explains one idea and stays short. Anything that gets built belongs in the build session; the concept lesson only explains the idea behind it.

## Structure of a concept lesson

| Section | Content |
|---|---|
| Header | `# NN.M · Title` and a table with Chapter, Format, Goal |
| Motivation | A problem or a surprising number, usually one the previous chapter made visible |
| Intuition | A central figure that shows the idea without a formula |
| Formula | At most two display LaTeX formulas, using the same names as the code |
| Measurement | At most 80 lines of code in total, the logic comes from `lab` |
| Result | Result plot and one paragraph with the number to remember |
| Key takeaways | Three bullets: what the reader can do now |
| Exercises | One or two tasks with a link to the reference solution, then one interview question |

## Tone

The notebook is what the viewer sees on screen, so it contains only what should be read: no speaker notes, no durations ("5 min"), no stage directions ("in this video", "next time"), no game vocabulary. `make check` rejects durations and stage directions in lessons, chapter READMEs, checkpoint READMEs and solutions. Write it like a good textbook: complete sentences, concrete numbers, one idea per paragraph. The narration is spoken freely along the text; if you want notes, keep them outside the repository.

## Exercises

Every exercise has a reference solution in `solutions/exNN_slug.py` (NN = lesson number). A solution:

- runs without an API key, in sample mode or against a fake model or server,
- prints its result and checks it with `assert`, so it fails loudly when the backbone changes,
- is executed by `tests/test_solutions.py` and `make exercises CHAPTER=NN`.

Tasks that need real API keys are listed separately in the checkpoint README, with the expected cost.

## LaTeX that renders everywhere

Notebooks must render the same in JupyterLab, VS Code (KaTeX), Google Colab (MathJax) and on GitHub (MathJax). Therefore:

- Inline math as `$...$`, display math as `$$...$$` on its own lines with a blank line before and after.
- Only macros that both KaTeX and MathJax know: `\frac`, `\sum`, `\text`, `\mathrm`, `\mathbf`, `\tilde`, `\left(`/`\right)`, `\approx`, `\mid`, Greek letters.
- Not allowed: `\newcommand`, `\def`, `\DeclareMathOperator`, `\usepackage`, `\bm`, `\mathds`, `\mathbb{1}` (use `\mathbf{1}`), `align`/`eqnarray` environments, `\[ ... \]`.
- Avoid underscores in inline math inside running Markdown text (`$n_\text{out}$`): some Markdown renderers read `_..._` as italics before the math engine sees it. Put such symbols in a display formula or write them out in words.

`make check` enforces the rules (`scripts/check_lesson.py`). `make latex` (`scripts/latex/check_latex.mjs`, needs Node) additionally renders every formula with KaTeX, the engine of VS Code, and MathJax 3, the engine of Colab and GitHub, and fails on any error. CI runs both.

## Plots

- Always `viz.set_style()` and the colors from `lab.core.viz`; providers have fixed colors.
- The style uses Computer Modern (`cmr10` plus `mathtext.fontset = "cm"`), so plots look like LaTeX without a TeX installation. Code and token labels use `viz.CODE_FONT` (monospace), because `cmr10` lacks glyphs such as `{`, `}` and `"`.
- 16:9-friendly sizes, direct labels instead of a legend where possible.
- Never two y-axes. Two measures means two panels.
- Synthetic or assumed values are named in the caption (`viz.caption`).
- Manim at most for one animation per chapter.

## Notebooks in the repo

Real `.ipynb`, no Jupytext pairs. They are committed **with outputs** so plots are visible on GitHub without running anything. `nbstripout --keep-output` removes metadata and execution counts. CI executes every notebook with `LAB_SIZE=tiny` in sample mode; limit 300 s, target under 60 s.

## Modes

| `EXTERNAL_MODE` | Behavior |
|---|---|
| `sample` | cassettes from `data/fixtures`, no key, deterministic (default, CI) |
| `live` | real API calls |
| `record` | real calls, responses are stored as cassettes |

Check: `make check` (format) and `make lessons` (execution).
