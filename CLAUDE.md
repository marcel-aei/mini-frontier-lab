@AGENTS.md

## Claude Code

- Create a new lesson: skill `new-lesson`. Check a lesson: skill `check-lesson`.
- After every change to a `.py` or `.ipynb` file a hook runs `ruff` and `nbstripout --keep-output` (`.claude/settings.json`).
- Before a commit: `make test`, and for changed notebooks `uv run python scripts/run_notebooks.py --inplace PATH`.
- No real API calls without asking first: `EXTERNAL_MODE=live` and `make record` cost money.
- The main plan is "Frontier Lab in Miniature: Plan v2" (14 chapters). Before starting a chapter, check its row in the map of `README.md`: the customer's problem, what gets built, the checkpoint.
- Do not write or improve the solution of a chapter's interview exercise when the user is working on it: it is meant to be solved without AI. Explain the concepts if asked, and point to the reference solution only after the user has an answer.
- When a chapter is added or changed, also write or update its design doc in `design/` with the chapter's measured numbers, each share with its n and interval.
