# State of the Art

Quartalsweise aktualisiert. Hier stehen volatile Themen mit Prognose, bis eines stabil genug für ein eigenes Video ist. Jeder Eintrag: was es ist, wo es heute steht, Prognose, wann es ins Abenteuer wandert.

**Stand: 2026-12-09.** Nächste Aktualisierung: März 2027.

## Für Akt I relevant

| Thema | Stand Dezember 2026 | Prognose | Wo im Abenteuer |
|---|---|---|---|
| Thinking-Steuerung | Feste Thinking-Budgets sind bei den großen Anbietern durch Effort-Stufen ersetzt; Thinking ist bei mehreren Modellen nicht mehr abschaltbar | Effort wird der Standardhebel für Kosten gegen Qualität | 01.2, gemessen in 05 |
| Structured Output | Natives Constrained Decoding bei allen drei großen APIs; strikte Tool-Schemas | Freie JSON-Ausgabe plus Parser verschwindet aus Produktionscode | 01.3 |
| Prompt Caching | Explizite Breakpoints (Anthropic) und implizites Caching (OpenAI, Gemini); Cache-Lesen kostet 2,5 bis 10 % des Eingabepreises | Cache-freundliches Prompt-Layout wird Pflichtwissen für jede App | 01.4, 02 |
| MCP | Standard für Werkzeuganbindung bei allen großen Hosts, Remote-Server mit OAuth | Registries und signierte Server, Supply-Chain-Fragen rücken nach vorn | 01.5, 03, 05 |

## Beobachtungsliste ohne Video

| Thema | Warum noch nicht | Kriterium für ein Video |
|---|---|---|
| Diffusion-LMs | Qualität bei Text unter autoregressiven Modellen gleicher Größe | Ein offenes Modell, das auf Standard-Evals gleichzieht |
| Titans, Test-Time Training | Viele Varianten, kein Konsens über die Architektur | Eine Variante in einem großen offenen Modell |
| Agentische Langzeit-Memory | Produktfeatures schnell im Wandel | Ein stabiles API-Muster bei mindestens zwei Anbietern |
