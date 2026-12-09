# Lesson Format

A lesson is one file. The extension shows the medium.

| Format | File | Length | What for |
|---|---|---|---|
| Short (concept) | `NN-slug.ipynb` | 5 min | One formula, one measurement, one mechanism |
| Short (whiteboard) | `NN-slug.excalidraw` | 5 min | Architecture, data flow, trade-off |
| Short (program) | `NN-slug.py` | 5 min | Run a small program live |
| Build session | `NN-build-slug.py` + branch `stage/NN-slug` | 30–60 min | Build the chapter into the backbone, one diff per step |
| Boss quest | `quest/test_boss.py` + `quest/README.md` | no video | A measurable goal that CI checks |

The 5-minute rule applies to concepts only. Anything that gets built belongs in the build session; the short only explains the idea behind it.

## Timeline of a concept short

| Section | Time | Content |
|---|---|---|
| Header | – | `# NN.M · Title` and a table with Chapter, Format, Length, Goal |
| Hook | 30 s | A problem or a surprising number that the previous chapter made visible |
| Intuition | 90 s | Hero visual: a plot or graphic that shows the idea without a formula |
| Formula | 60 s | At most two display LaTeX formulas, using the same names as the code |
| Measurement | 90 s | At most 80 lines of code in total, the logic comes from `lab` |
| Result | 30 s | Result plot and one paragraph with the number to remember |
| Wrap-up | – | "What you can do now" (three bullets) and one interview question |

## Speaker notes

Speaker notes are Markdown quotes in the notebook, so the notebook doubles as the script:

```markdown
> **Speaker:** Before we build anything, we learn the currency ...
```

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
- Manim at most for one hero animation per chapter.

## Notebooks in the repo

Real `.ipynb`, no Jupytext pairs. They are committed **with outputs** so plots are visible on GitHub and while preparing a video. `nbstripout --keep-output` removes metadata and execution counts. CI executes every notebook with `LAB_SIZE=tiny` in sample mode; limit 300 s, target under 60 s.

## Modes

| `EXTERNAL_MODE` | Behavior |
|---|---|
| `sample` | cassettes from `data/fixtures`, no key, deterministic (default, CI) |
| `live` | real API calls |
| `record` | real calls, responses are stored as cassettes |

Check: `make check` (format) and `make lessons` (execution).
