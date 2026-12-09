# Video Workflow

From notebook to published video in seven steps. The hour estimate in the plan (10 h per lesson, 25 h per build session) gets replaced by real values after the first ten videos: enter them in the table below.

1. **Real data instead of synthetic cassettes (once per chapter, needs keys):** `cp .env.example .env`, add the keys, then `make record`. This calls each provider a few times (under 5 cents for chapter 01) and replaces the synthetic cassettes in `data/fixtures/NN/` with real responses. Then `uv run python scripts/run_notebooks.py --inplace`, `make checkpoint CHAPTER=NN` and `make exercises CHAPTER=NN`. Fix every number in the text that no longer matches the output, and remove the "synthetic" note from the captions where the data is now real.
2. **Lesson done:** `make check`, `make latex` and `make lessons` green, plots looked at, numbers in the text match the outputs.
3. **Check prices and facts:** `AS_OF` in `src/lab/core/cost.py` is current, atlas links in the chapter README opened.
4. **Recording:** record in sample mode (`EXTERNAL_MODE=sample`, the default). The recorded real responses replay instantly and deterministically, so every number on screen matches the text. Notebook in JupyterLab or VS Code, font size 150 %, screen 1920×1080, cell outputs cleared before you start (*Clear All Outputs*), cells run live. Explain freely along the text; the notebook contains no script.
5. **Editing:** cut the pauses, the central figure as a still in the intro, subtitles from the transcript.
6. **Publishing:** title `NN.M · Title`, description with links to the lesson, its exercise and the checkpoint in the repo.
7. **Follow-up:** video link into the lesson table of the chapter README, hours into the table below.

## Whiteboards and build sessions

- **Whiteboard:** open the `.excalidraw` file on [excalidraw.com](https://excalidraw.com) (*Open*) or with the Excalidraw extension in VS Code, and build it up during the recording, or present the finished board with the laser pointer.
- **Build session:** `make stage CHAPTER=NN` checks out the branch `stage/NN-slug`. Each commit is one step of the video: show the diff (`git show`), explain it, run the tests that turn green. The `.py` file in `lessons/` is the final run at the end.

## Measured effort

| Lesson | Preparation (h) | Recording (h) | Editing (h) | Total (h) |
|---|---|---|---|---|
| 01.1 | | | | |
