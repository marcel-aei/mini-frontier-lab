@AGENTS.md

## Claude Code

- Create a new lesson: skill `new-lesson`. Check a lesson: skill `check-lesson`.
- After every change to a `.py` or `.ipynb` file a hook runs `ruff` and `nbstripout --keep-output` (`.claude/settings.json`).
- Before a commit: `make test`, and for changed notebooks `uv run python scripts/run_notebooks.py --inplace PATH`.
- No real API calls without asking first: `EXTERNAL_MODE=live` and `make record` cost money.
