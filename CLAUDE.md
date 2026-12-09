@AGENTS.md

## Claude Code

- Neue Lektion anlegen: Skill `new-lesson`. Lektion prüfen: Skill `check-lesson`.
- Nach jeder Änderung an `.py` oder `.ipynb` läuft ein Hook mit `ruff` und `nbstripout --keep-output` (`.claude/settings.json`).
- Vor einem Commit: `make test` und für geänderte Notebooks `uv run python scripts/run_notebooks.py --inplace PFAD`.
- Keine echten API-Aufrufe ohne Rückfrage: `EXTERNAL_MODE=live` und `make record` kosten Geld.
