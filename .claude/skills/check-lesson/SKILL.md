---
name: check-lesson
description: Prüft eine oder alle Lektionen gegen das Lektionsformat (Kopf, Abschnitte, Codelänge, Formeln) und führt Notebooks mit der tiny-Config aus. Nutzen vor jedem Commit, der Lektionen ändert, und bevor ein Video aufgenommen wird.
---

# Lektion prüfen

1. Format: `uv run python scripts/check_lesson.py PFAD` (ohne Pfad: alle Lektionen). Jede gemeldete Regel beheben, nicht die Regel aufweichen.
2. Laufzeit: `uv run python scripts/run_notebooks.py --inplace PFAD` für Notebooks. Grenze 300 s, Ziel unter 60 s auf CPU. Ausgaben bleiben im Notebook, damit Plots auf GitHub sichtbar sind.
3. Plots ansehen, nicht nur ausführen: Beschriftungen überlappen nicht, Achsen haben Einheiten, synthetische Daten sind in der Bildunterschrift (`viz.caption`) als solche markiert, keine zwei y-Achsen.
4. Zahlen im Text gegen die Ausgabe prüfen: Jede Zahl in „Ergebnis“ muss in einer Zellausgabe stehen.
5. `.py`-Lektionen einmal laufen lassen, `.excalidraw` auf excalidraw.com öffnen und auf Lesbarkeit im 16:9-Ausschnitt prüfen.
6. Kurz berichten: was geprüft wurde, was geändert wurde, was offen ist.
