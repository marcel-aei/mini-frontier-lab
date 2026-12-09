# Lektionsformat

Eine Lektion ist eine Datei. Die Endung zeigt das Medium.

| Format | Datei | Länge | Wofür |
|---|---|---|---|
| Short (Konzept) | `NN-slug.ipynb` | 5 Min. | Eine Formel, eine Messung, ein Mechanismus |
| Short (Whiteboard) | `NN-slug.excalidraw` | 5 Min. | Architektur, Datenfluss, Trade-off |
| Short (Programm) | `NN-slug.py` | 5 Min. | Ein kleines Programm live laufen lassen |
| Build-Session | `NN-build-slug.py` + Branch `stage/NN-slug` | 30–60 Min. | Das Kapitel ins Rückgrat einbauen, ein Diff pro Schritt |
| Boss-Quest | `quest/test_boss.py` + `quest/README.md` | kein Video | Messbares Ziel, das CI prüft |

Die 5-Minuten-Regel gilt nur für Konzepte. Alles, was gebaut wird, gehört in die Build-Session; die Short erklärt nur die Idee dahinter.

## Zeitplan einer Konzept-Short

| Abschnitt | Zeit | Inhalt |
|---|---|---|
| Kopf | – | `# NN.M · Titel` und Tabelle Kapitel, Format, Dauer, Lernziel |
| Hook | 30 s | Ein Problem oder eine überraschende Zahl, die das vorige Kapitel sichtbar gemacht hat |
| Intuition | 90 s | Hero-Visual: ein Plot oder eine Grafik, die die Idee ohne Formel zeigt |
| Formel | 60 s | Höchstens zwei abgesetzte LaTeX-Formeln, mit denselben Namen wie im Code |
| Messung | 90 s | Höchstens 80 Zeilen Code insgesamt, Logik kommt aus `lab` |
| Ergebnis | 30 s | Ergebnis-Plot und ein Absatz mit der Zahl, die man sich merken soll |
| Abschluss | – | „Was du jetzt kannst“ (drei Punkte) und eine Interview-Frage |

## Sprechertext

Der Sprechertext steht als Markdown-Zitat im Notebook, damit das Notebook zugleich Skript ist:

```markdown
> **Sprecher:** Bevor wir irgendetwas bauen, lernen wir die Währung kennen ...
```

## Plots

- Immer `viz.set_style()` und die Farben aus `lab.core.viz`; Anbieter haben feste Farben.
- 16:9-taugliche Größen, direkte Beschriftung statt Legende, wo es geht.
- Nie zwei y-Achsen. Zwei Maße heißt zwei Panels.
- Synthetische oder angenommene Werte stehen in der Bildunterschrift (`viz.caption`).
- Manim höchstens für eine Hero-Animation pro Kapitel.

## Notebooks im Repo

Echte `.ipynb`, keine Jupytext-Paare. Sie werden **mit Ausgaben** committet, damit Plots auf GitHub und in der Videovorbereitung sichtbar sind. `nbstripout --keep-output` entfernt Metadaten und Ausführungszähler. CI führt jedes Notebook mit `LAB_SIZE=tiny` im Sample-Modus aus; Grenze 300 s, Ziel unter 60 s.

## Modi

| `EXTERNAL_MODE` | Verhalten |
|---|---|
| `sample` | Kassetten aus `data/fixtures`, kein Key, deterministisch (Standard, CI) |
| `live` | echte API-Aufrufe |
| `record` | echte Aufrufe, Antworten werden als Kassetten gespeichert |

Prüfen: `make check` (Format) und `make lessons` (Ausführung).
