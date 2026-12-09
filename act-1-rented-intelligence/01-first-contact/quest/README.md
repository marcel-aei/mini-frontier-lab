# Boss Quest 01 · First Contact

**Goal:** the lab talks to three providers through the same loop and knows the cost of every request to a billionth of a dollar.

| Check | Measurement | Ground truth |
|---|---|---|
| Tool loop suite | 3 providers: tools `weather` (2× in parallel) and `calculator` called, the answer states 4 °C | recorded cassettes, replayed strictly |
| Error path | `calculator("7 / 0")` reaches the model as `is_error`, the loop keeps going | cassette `tool-error-*` |
| Cost against invoice | `cost_usd` of each of the 21 responses | `data/fixtures/01/billing.csv`, computed from the providers' *raw* fields |
| Hygiene | no API keys in cassettes, requests are reproducible | regex scan, comparison of two requests |

```bash
make quest CHAPTER=01
```

## What is really being checked

The invoice uses the usage fields exactly as each provider reports them. OpenAI and Gemini include cached tokens in the total, Anthropic does not, and Gemini reports thinking separately. If the adapter does not normalize these counting rules cleanly, the cost is off even though the price table is right.

## Bonus

1. Record the cassettes for real with `make record` (under 5 cents) and get the quest green again. Which checks did you have to loosen because real models phrase things differently?
2. Add `LocalClient` against a local vLLM or Ollama server to the suite.
3. Measure the real time to first token with streaming and compare it with the latency formula from 01.1.
