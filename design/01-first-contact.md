# Design Doc 01 · Model Choice and Cost per Request

**Chapter:** [01 First Contact](../act-1-rented-intelligence/01-first-contact/) · **As of:** 2026-12-09 · **Customer:** which model should the customer rent for its first assistant, and what does one request cost?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. Prices are those of `lab.core.cost` (`AS_OF` 2026-12-09).

## 1. Problem and requirements

The customer wants an internal assistant that answers questions from a shared handbook and calls a few tools (lookups, a calculator). Before anything is built it needs a budget.

- **Functional:** answers with tool calls; structured output for downstream systems; the same code for Anthropic, OpenAI, Gemini and a local server, so the provider can change.
- **Non-functional:** cost per request known to the cent before launch; time to first token low enough for chat; no vendor SDK, so every byte on the wire is visible and recordable.
- **Out of scope:** quality of the answers. Which model is good enough is decided by an eval, which arrives in chapter 05.

## 2. Back of the envelope

All rows are calculations from the price table.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Small-model request | 2,000 tokens in, 300 out, claude-haiku-5-5 (0.10 / 0.50 USD per million) | 2,000 × 0.10 + 300 × 0.50, per million | 0.035 ct |
| Same request, large model | gpt-6.2-astra (8 / 40 USD per million) | factor 80 on both prices | 2.8 ct |
| Output against input | output price / input price at all three providers | 0.50 / 0.10, 10 / 2, 40 / 8 | 5× |
| Shared system prompt cached | 1,739 of the tokens read from the cache at a tenth of the input price | lesson 01.1 | 0.04 instead of 0.24 USD per 1000 requests (warm against cold) |
| Agent loop | prompt P = 2,304, growth Δ = 142 per step, 30 steps | Σ (P + kΔ) against one call | 57× the input of one call |
| Same loop with the history cached | breakpoint after the last message | lesson 01.4 | 1.3 → 0.2 ct with claude-haiku-5-5 |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| A. One large model for everything | gpt-6.2-astra or claude-opus-5-5 behind a vendor SDK | about 80× option B per request | cost; lock-in through the SDK |
| B. One small model, own client | claude-haiku-5-5 or gpt-6-luna through `lab.clients`, raw HTTP | 0.035 ct per request (calculation) | quality on hard questions unknown until chapter 05 |
| C. Router | small model by default, large model on demand | between B and A | needs an eval to decide when to escalate |

## 4. Decision

Option B, with the client built so that option C is a configuration change later. The deciding argument: a factor of 80 in price cannot be justified without a measurement of quality, and that measurement does not exist yet. The own client makes the switch cheap.

```mermaid
flowchart LR
    app["assistant"] --> loop["run_tool_loop"] --> client["HttpClient<br/>build_request · parse_response"]
    client --> apis["Anthropic · OpenAI · Gemini · local"]
    client --> cost["lab.core.cost<br/>USD per response"]
```

- **`run_tool_loop`** executes tool calls, returns all results in one message, reports errors as `is_error`, and stops at a step limit.
- **`HttpClient`** has one adapter per dialect; the rest of the code sees only `Message`, `Response` and `Usage`.
- **`lab.core.cost`** turns every `Usage` into dollars, so the bill is known per request.

## 5. Measurement

From the recorded cassettes of chapter 01 (2026-12-09).

| Measurement | n | Result | Source |
|---|---|---|---|
| Tool loop reaches the same answer by the same calls (2 × weather, calculator) | 3 providers, 1 run each | 100% (3/3, 44-100%) | lesson 01.4 |
| Cost of each recorded request matches the cost computed from `usage` | every request of the fixture suite | exact to 1e-9 USD | checkpoint 01 |
| Warm against cold request with the same handbook | 1 run each | 0.04 against 0.24 USD per 1000 requests | lesson 01.1 |
| Output tokens at effort low, medium, high | 1 question, 1 run per level | 93, 184, 224 | lesson 01.2 |
| History cached by our client in the tool loop | 3 steps | 2,202 tokens of system prompt each step, history not cached | lesson 01.4 |

The effort row shows the mechanism, not a rule: with one run per level no difference is significant. What would change the decision: an eval in chapter 05 that shows the small model failing the customer's questions at a rate the router cannot absorb.

## 6. Cost and operations

- **Cost:** about 0.035 ct per request with claude-haiku-5-5, before caching (calculation); with the shared system prompt read from the cache, the measured request cost a sixth of the cold one that writes it (0.04 against 0.24 USD per 1000 requests, lesson 01.1); on the input part alone the factor is about 11.
- **Latency:** roughly time to first token plus output tokens divided by throughput; output length is the lever.
- **Failure modes:** unknown tool names and runaway loops (handled by `is_error` and `max_steps`); price changes (one table with a date and sources); a provider outage (same code against another provider).
- **Recording:** cassettes store URL, body and response, never headers or keys; `scripts/scan_secrets.py` checks every recording.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Raw HTTP instead of SDKs | official SDKs | every byte is visible and recordable; one interface for four dialects |
| Cache only the system prompt in chapter 01 | breakpoint after the last message | kept simple here; chapter 02 adds the second breakpoint and measures it |
| Strict replay of cassettes | loose matching | a changed request must fail loudly, otherwise tests pass on stale data |

Open: which model is good enough for the customer's questions (chapter 05); whether a router pays for its own complexity.
