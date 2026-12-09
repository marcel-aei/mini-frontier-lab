# Boss-Quest 01 · Erster Kontakt

**Ziel:** Das Lab spricht mit drei Anbietern über denselben Loop und kennt die Kosten jeder Anfrage auf einen Milliardstel Dollar genau.

| Prüfung | Messung | Ground Truth |
|---|---|---|
| Tool-Loop-Suite | 3 Anbieter: Werkzeuge `wetter` (2× parallel) und `rechner` aufgerufen, Antwort nennt 4 °C | aufgezeichnete Kassetten, strikt abgespielt |
| Fehlerpfad | `rechner("7 / 0")` landet als `is_error` beim Modell, der Loop läuft weiter | Kassette `tool-error-*` |
| Kosten gegen Rechnung | `cost_usd` jeder der 21 Antworten | `data/fixtures/01/billing.csv`, berechnet aus den *Roh*-Feldern der Anbieter |
| Hygiene | keine API-Keys in Kassetten, Requests reproduzierbar | Regex-Scan, Vergleich zweier Requests |

```bash
make quest KAPITEL=01
```

## Was hier wirklich geprüft wird

Die Abrechnung rechnet mit den Usage-Feldern so, wie jeder Anbieter sie liefert. OpenAI und Gemini zählen gecachte Tokens in der Gesamtzahl mit, Anthropic nicht, und Gemini weist Thinking separat aus. Wer die Zählweise im Adapter nicht sauber normalisiert, liegt bei der Rechnung daneben, obwohl die Preistabelle stimmt.

## Bonus

1. Nimm die Kassetten mit `make record` echt auf (unter 5 Cent) und bring die Quest wieder auf grün. Was musstest du an den Prüfungen lockern, weil echte Modelle anders formulieren?
2. Füge `LocalClient` gegen einen lokalen vLLM- oder Ollama-Server zur Suite hinzu.
3. Miss die echte Zeit bis zum ersten Token mit Streaming und vergleiche sie mit der Latenzformel aus 01.1.
