# Checkpoint 01 · First Contact

**Goal:** the lab talks to three providers through the same loop and knows the cost of every request to a billionth of a dollar.

| Check | Measurement | Ground truth |
|---|---|---|
| Tool loop suite | 3 providers: tools `weather` (2× in parallel) and `calculator` called, the answer states 4 °C | recorded cassettes, replayed strictly |
| Error path | `calculator("7 / 0")` reaches the model as `is_error`, the loop keeps going | cassette `tool-error-*` |
| Cost against invoice | `cost_usd` of each of the 21 responses | `data/fixtures/01/billing.csv`, computed from the providers' *raw* fields |
| Hygiene | no API keys in cassettes, requests are reproducible | regex scan, comparison of two requests |

```bash
make checkpoint CHAPTER=01
```

## What is really being checked

The invoice uses the usage fields exactly as each provider reports them. OpenAI and Gemini include cached tokens in the total, Anthropic does not, and Gemini reports thinking separately. If the adapter does not normalize these counting rules cleanly, the cost is off even though the price table is right.

## Reference solution

The checkpoint tests the code in `src/lab/clients` and `src/lab/core/cost.py`, which is the reference solution. In the build session (`stage/01-first-contact`) the same code is written step by step; at the end of it the checkpoint turns green.

## With your own API keys

These two tasks cost a few cents and have no automated solution, because the result depends on what the real models answer.

1. Record fresh cassettes with `make record` (under 5 cents in total) and run `make checkpoint CHAPTER=01` again. The models phrase their answers differently from one recording to the next: which checks fail, and which of them test the code rather than the wording? Keep the second kind, loosen the first.
2. Start a local OpenAI-compatible server (vLLM or Ollama) and run [`solutions/ex05_local_server.py`](../solutions/ex05_local_server.py) with `httpx_transport()` instead of the fake server. Small models often skip tool calls: how many steps does the loop take, and does the answer still contain 4 °C?
