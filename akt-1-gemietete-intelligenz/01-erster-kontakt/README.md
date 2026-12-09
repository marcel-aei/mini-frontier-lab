# Kapitel 01 · Erster Kontakt

**Akt I · Gemietete Intelligenz** · 5 Shorts, 1 Build-Session, 1 Boss-Quest · Branch `stage/01-erster-kontakt`

## Das Problem

Das Lab hat noch nichts außer einer Idee. Bevor es ein Produkt, einen Agenten oder ein eigenes Modell gibt, muss es mit jedem Frontier-Modell reden können: Anthropic, OpenAI, Gemini und lokal. Und es muss bei jeder Anfrage wissen, was sie kostet und wie lange sie dauert.

## Was das Lab danach kann

Jedes Frontier-Modell über *einen* Client ansprechen, ohne SDK, mit Kosten pro Anfrage, Structured Output und einem Tool-Loop, der bei allen Anbietern gleich funktioniert.

```mermaid
flowchart LR
    subgraph lab["lab.clients"]
        direction TB
        loop["run_tool_loop"] --> client["HttpClient<br/>build_request · parse_response"]
        client --> transport{"Modus"}
    end
    transport -- sample --> kassette[("Kassette<br/>data/fixtures/01")]
    transport -- live --> apis["Anthropic · OpenAI · Gemini · lokal"]
    transport -- record --> apis
    apis -. speichern .-> kassette
    loop --> cost["lab.core.cost<br/>USD pro Antwort"]
```

## Lektionen

| Nr. | Lektion | Format | Kernidee |
|---|---|---|---|
| 01.1 | [Tokens, Kosten und Latenz](lessons/01-tokens-kosten-und-latenz.ipynb) | Short (Konzept) | Kosten = Tokens × Preis, Latenz ≈ TTFT + Ausgabe / Geschwindigkeit |
| 01.2 | [Chat-Templates und Thinking](lessons/02-chat-templates-und-thinking.ipynb) | Short (Konzept) | Das Modell sieht einen Text, Thinking kostet Ausgabe-Tokens |
| 01.3 | [Structured Output und Constrained Decoding](lessons/03-structured-output-und-constrained-decoding.ipynb) | Short (Konzept) | Eine Maske über die Logits erzwingt gültiges JSON und verbiegt die Meinung |
| 01.4 | [Tool Calls unter der Haube](lessons/04-tool-calls-unter-der-haube.ipynb) | Short (Konzept) | Der Loop schickt jeden Schritt den ganzen Verlauf, Eingabe wächst quadratisch |
| 01.5 | [MCP-Architektur](lessons/05-mcp-architektur.excalidraw) | Short (Whiteboard) | Host, Client, Server; Tools, Resources, Prompts; stdio und Streamable HTTP |
| 01.6 | [Build: Client und Tool-Loop](lessons/06-build-client-und-tool-loop.py) | Build-Session | `lab.clients` in sechs Commits, Abnahme gegen die Abrechnung |

Das Whiteboard öffnest du auf [excalidraw.com](https://excalidraw.com) über *Öffnen*. Die Kurzfassung als Diagramm:

```mermaid
flowchart LR
    subgraph host["Host: Chat-App, IDE, Agent"]
        llm["LLM"] --> c1["MCP-Client"] & c2["MCP-Client"]
    end
    c1 <-- stdio --> s1["Wissens-Server<br/>Tools · Resources · Prompts"]
    c2 <-- "Streamable HTTP + OAuth" --> s2["Remote-Server"]
```

## Boss-Quest

[quest/README.md](quest/README.md): Der Tool-Loop besteht die Fixture-Suite bei allen drei Anbietern, und die Kosten jeder Anfrage stimmen auf einen Milliardstel Dollar mit der Abrechnung überein.

```bash
make quest KAPITEL=01
```

## Code in diesem Kapitel

| Datei | Inhalt |
|---|---|
| `src/lab/clients/base.py` | gemeinsame Typen: `Message`, `Text`, `ToolCall`, `ToolResult`, `Thinking`, `Usage`, `Response` |
| `src/lab/clients/anthropic.py`, `openai.py`, `gemini.py`, `local.py` | ein Adapter pro Dialekt: `build_request` und `parse_response` |
| `src/lab/clients/recorder.py` | Kassetten aufnehmen und strikt abspielen |
| `src/lab/clients/tools.py` | `run_tool_loop`, `function_tool` |
| `src/lab/clients/structured.py`, `constrained.py` | Schema-Validator, Spielzeug-Constrained-Decoding |
| `src/lab/clients/templates.py` | ChatML und Llama-3-Template |
| `src/lab/core/cost.py` | Preistabelle mit Stand und Quellen, `cost_usd` |

## Atlas

Was kein eigenes Video bekommt, steht hier. Links sind Startwerte, vor Veröffentlichung prüfen.

- [Anthropic: Tool use](https://platform.claude.com/docs/en/agents-and-tools/tool-use/overview) und [Prompt Caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
- [OpenAI: Responses API und Function Calling](https://developers.openai.com/api/docs/guides/function-calling)
- [Gemini: Function Calling](https://ai.google.dev/gemini-api/docs/function-calling)
- [Model Context Protocol: Spezifikation](https://modelcontextprotocol.io/specification)
- [Chip Huyen: AI Engineering](https://www.oreilly.com/library/view/ai-engineering/9781098166298/), Kapitel 2 und 9 (Sampling, Inference-Kosten)
- Constrained Decoding in der Praxis: [Outlines](https://github.com/dottxt-ai/outlines), [XGrammar](https://github.com/mlc-ai/xgrammar)

## Hinweis zu den Kassetten

Die Antworten in `data/fixtures/01` sind **synthetisch**: Sie haben exakt das JSON-Format der echten APIs, Inhalt, Tokenzahlen und Latenzen sind aber erzeugt (`scripts/make_synthetic_fixtures.py`). Jede Kassette trägt `"synthetic": true`. Mit Keys in `.env` nimmt `make record` echte Antworten auf und ersetzt sie.
