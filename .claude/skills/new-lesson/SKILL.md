---
name: new-lesson
description: Legt eine neue Lektion (Short, Whiteboard, Programm oder Build-Session) aus der Vorlage an und trägt sie ins Kapitel-README ein. Nutzen, wenn eine Lektion in einem Kapitel des Abenteuers entstehen soll.
---

# Neue Lektion anlegen

1. Kapitel und Nummer klären: Ordner `akt-N-.../NN-slug/lessons/`, nächste freie Nummer, Slug in Kleinbuchstaben mit Bindestrichen, Umlaute als ae/oe/ue/ss.
2. Medium wählen und Vorlage kopieren:
   - Konzept mit Formel, Messung oder Mechanismus: `templates/lesson.ipynb` nach `NN-slug.ipynb`
   - Architektur, Datenfluss, Trade-off: `templates/lesson.excalidraw` nach `NN-slug.excalidraw`
   - kleines Programm live: `templates/lesson.py` nach `NN-slug.py`
   - Build-Session: `templates/lesson.py` nach `NN-build-slug.py`
3. Kopf ausfüllen: Titel `NN.M · Titel`, Tabelle Kapitel, Format, Dauer, Lernziel (ein Satz, beginnt mit einem Verb).
4. Den 5-Minuten-Zeitplan einhalten (`docs/lesson-format.md`): Hook (30 s), Intuition mit Hero-Visual (90 s), höchstens zwei Formeln mit denselben Namen wie im Code (60 s), Messung oder Demo (90 s), Ergebnis und „Was du jetzt kannst“ mit Interview-Frage (30 s). Sprechertext als `> **Sprecher:** ...` in Markdown-Zellen.
5. Logik gehört nach `src/lab/`, mit Test in `tests/`. Das Notebook importiert nur.
6. Braucht die Lektion ein Frontier-Modell, eine Kassette in `data/fixtures/<kapitel>/` anlegen (synthetisch über ein Skript wie `scripts/make_synthetic_fixtures.py` oder echt mit `make record`) und kennzeichnen.
7. Zeile in die Lektionstabelle des Kapitel-README eintragen.
8. Skill `check-lesson` auf die neue Datei anwenden.
