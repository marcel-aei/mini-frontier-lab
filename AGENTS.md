# AGENTS.md

Kurze Karte für Coding-Agenten. Sprache im Repo: Deutsch für Lehrtexte, Kommentare und Docstrings; Englisch für Bezeichner im Code.

## Befehle

```bash
make setup                 # uv sync, Pre-commit-Hooks installieren
make test                  # pytest: tests/ und alle quest/test_boss.py
make lint                  # ruff check und ruff format --check, auch für Notebooks
make lessons               # alle Notebooks ausführen (Sample-Modus, tiny)
make check                 # Lektionsformat prüfen (scripts/check_lesson.py)
make quest KAPITEL=01      # nur die Boss-Quest eines Kapitels
make fixtures              # synthetische Kassetten neu erzeugen
make record                # echte Kassetten aufnehmen (braucht Keys, kostet Cent)
```

## Struktur

- `src/lab/` ist das einzige Paket. Neue Funktionalität gehört dorthin, nicht in Notebooks.
- Ein Kapitel ist `akt-N-.../NN-slug/` mit `README.md`, `lessons/` und `quest/`.
- Lektionen: `NN-slug.ipynb` (Konzept), `NN-slug.excalidraw` (Whiteboard), `NN-slug.py` (Programm), `NN-build-slug.py` (Build-Session).
- Kassetten liegen in `data/fixtures/<kapitel>/`. Header und Keys werden nie gespeichert.

## Regeln

- Tests laufen immer im Sample-Modus. Kein Test darf ins Netz gehen.
- Ein Request-Format ändern heißt: Kassetten neu erzeugen (`make fixtures`), sonst schlägt das strikte Abspielen fehl. Das ist gewollt.
- Preise stehen nur in `src/lab/core/cost.py`, mit Stand (`AS_OF`) und Quellen. Vor jedem Video prüfen.
- Notebooks: höchstens 80 Codezeilen, höchstens 2 abgesetzte Formeln, Formelnamen wie im Code, Sprechertext als `> **Sprecher:** ...`. Details in `docs/lesson-format.md`.
- Notebooks werden mit Ausgaben committet, damit Plots auf GitHub sichtbar sind; `nbstripout --keep-output` entfernt nur Metadaten.
- Plots über `lab.core.viz`: `viz.set_style()`, feste Farben pro Anbieter, Hinweis auf synthetische Daten in `viz.caption`.
- Synthetische Daten immer als solche kennzeichnen, im Plot und in der Kassette (`"synthetic": true`).
- Neue Routen außerhalb des Abenteuers kommen als `route-<name>/` an die Wurzel.
