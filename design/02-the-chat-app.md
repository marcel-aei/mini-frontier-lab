# Design Doc 02 · Cache Layout and Compaction for the Assistant

**Chapter:** [02 The Chat App](../act-1-rented-intelligence/02-the-chat-app/) · **As of:** 2026-12-09 · **Customer:** the staff want a chat assistant with long conversations and memory; what does it cost per conversation, and does it still know the facts after a hundred turns?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. Prices are those of `lab.core.cost` (`AS_OF` 2026-12-09).

## 1. Problem and requirements

- **Functional:** conversations with edits and regenerations; streaming that survives a closed tab; memory across chats; the same app on Anthropic, OpenAI and Gemini.
- **Non-functional:** a fixed token budget per request; cost per conversation known in advance; the facts a user stated still recalled after 100 turns.
- **Out of scope:** storage at scale, rate limits and billing across tenants, and context lengths of 100,000 tokens and more (chapter 09 measures those on the lab's own model).

## 2. Back of the envelope

All rows are calculations.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Input of a full-history conversation | 100 turns, turn t resends turns 1 to t-1 | Σ t grows quadratically | history dominates the bill after a few dozen turns |
| Cached share of turn t | append-only history, stable prefix | n_prompt(t-1) / n_prompt(t) | approaches 1 as the conversation grows |
| Cached share with the time in the first line | the prefix changes every turn | | 0 |
| Compaction at a budget of 7,800 tokens | turns of 100 + 300 tokens, summary of 200, keep half | interview exercise of chapter 02 | 8 compactions in 100 turns, 27% of the full history's input |

## 3. Options

Prompt layout:

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| Time at the top | system prompt starts with the current time | no cache hits | cost |
| Stable first, time last | system prompt, files, history, then the time in the newest message | cached share near 1 | the model sees the time late; needs a breakpoint after the last message at Anthropic |

Context strategy at half the budget:

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| Full history | everything, no budget | highest, unbounded | does not fit eventually |
| Sliding window | drop the oldest turns | lowest | loses the facts stated early |
| Compaction | the model summarizes evicted turns | window plus summary calls | the summary drops or distorts a fact |
| Memory notes | the model extracts facts into a key-value store | window plus extraction calls | the extraction misses a fact |

## 4. Decision

Stable parts first and the time at the end, with two cache breakpoints at Anthropic (after the system prompt and after the newest message). Within a conversation, the full history as long as it fits the budget, and compaction only once it does not; memory notes across conversations. The deciding arguments: with a prefix cache the full history of 100 turns was the cheapest strategy that kept every fact (0.47 ct against 0.60 ct for compaction with its summary calls, claude-haiku-5-5); when the history no longer fits, or the provider does not cache, compaction recalled as much as the full history at about two thirds of its uncached input; and memory is the only strategy that carries facts into a new chat. The budget is therefore a limit (the context window, or a cap on the cost of one request), not a target: a product compacts when it reaches it, not before.

```mermaid
flowchart LR
    user["user message"] --> tree[("conversation tree")]
    tree -- "path root to leaf" --> strategy["compaction · memory"]
    memory[("memory store")] <--> strategy
    strategy --> layout["stable first, time last"]
    layout --> client["lab.clients stream"]
    client --> log[("stream log")] --> view["chat view"]
```

- **Conversation tree:** append-only; an edit or regeneration adds a sibling, a request sends one path.
- **Context strategy:** a pure function of the path; its summary calls are memoized by the evicted prefix, so a branch reuses the summary of its trunk.
- **Layout:** everything that does not change goes first, so each turn reads the previous turn's prompt from the cache.
- **Stream log:** events are stored as they arrive, so a client can resume with `Last-Event-ID`.

## 5. Measurement

From the recorded cassettes of chapter 02 (2026-12-09). Recall counts correct answers to 8 planted facts in each of 10 conversations of 100 turns, n = 80 per strategy and provider.

| Measurement | n | Result | Source |
|---|---|---|---|
| Prompt tokens read from the cache, time last | 8 turns, 36,459 / 24,365 prompt tokens | Anthropic 87%, OpenAI 98%, Gemini 0 | lesson 02.3 |
| Prompt tokens read from the cache, time at the top | 8 turns | 0 at all three | lesson 02.3 |
| Cost of the 8 turns, time last against time at the top | 8 turns | Anthropic 0.12 against 0.46 ct, OpenAI 0.05 against 0.31 ct | lesson 02.3 |
| Recall with the full history up to about 28,000 tokens | 120 per provider | 95% (114/120, 90-98%), 100% (120/120, 97-100%), 99% (119/120, 95-100%) | lesson 02.4 |
| Recall, sliding window | 80 per provider | 31% (25/80, 22-42%), 32% (26/80, 23-43%), 32% (26/80, 23-43%) | lesson 02.5 |
| Recall, compaction | 80 per provider | 100% (80/80, 95-100%), 100% (80/80, 95-100%), 98% (78/80, 91-99%) | lesson 02.5 |
| Recall, memory notes | 80 per provider | 86% (69/80, 77-92%), 90% (72/80, 81-95%), 84% (67/80, 74-90%) | lesson 02.5 |
| Recall in a new chat with only the memory | 80 per provider | 82% (66/80, 73-89%), 82% (66/80, 73-89%), 75% (60/80, 65-83%) | lesson 02.5 |

Provider order in each row: Anthropic, OpenAI, Gemini. Compaction and the full history are indistinguishable within the intervals. Memory is below compaction: for Anthropic and Gemini the intervals are separated, for OpenAI they touch, and there the paired comparison decides, since both strategies answered the same 80 questions: compaction answered all of them, so every one of memory's 8 misses is a question compaction got right, which by chance alone has a probability of 2 × 0.5^8 = 0.008 (two-sided sign test, a calculation). Almost every memory miss is a fact the extraction never stored. No context rot showed up to about 28,000 tokens, so the budget is a matter of size and cost, not of recall. What would have changed the decision: compaction recall clearly below the full history, or a summary cost above what the window saves.

## 6. Cost and operations

Cost per conversation of 100 turns with claude-haiku-5-5 (lesson 02.5). Input is a calculation from the recorded prompts and the price table; housekeeping is the measured cost of the summary and extraction calls.

| Strategy | Input without cache | Input with cache | Housekeeping |
|---|---|---|---|
| Full history | 2.94 ct | 0.47 ct | 0 |
| Window | 1.83 ct | 0.40 ct | 0 |
| Compaction | 1.87 ct | 0.42 ct | 0.18 ct |
| Memory notes | 1.84 ct | 0.41 ct | 0.19 ct |

With caching, the full history is the cheapest strategy that keeps every fact at this length (0.47 against 0.42 + 0.18 = 0.60 ct for compaction), which is why the decision compacts only at the limit; an employee who has one such conversation every working day costs about 0.10 USD a month in input with caching (21 × 0.47 ct, a calculation); compaction pays off once the history no longer fits or caching is not available. Gemini cached nothing in these recordings, and there compaction saves the most (8.83 against 5.55 + 0.19 ct).

Failure modes: a stale summary after an edit (handled by memoizing on the evicted prefix, so an edited path gets its own summary); a dropped stream (resume from the log); a wrong memory (the user can delete it).

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Time in the newest message | time in the system prompt | one changing token at the top caches nothing |
| Summary written by the model | rule-based pinning (exercise 02.5) | rules miss facts phrased differently |
| Memory as key-value notes | the summary as memory | a key overwrites a changed fact instead of keeping both |
| Budget at half the history | larger budget | the experiment needs evictions; a product sets the budget at the context window or a cost cap and compacts only there |

Open: how compaction behaves when it summarizes its own summary many times (checkpoint 02, further exercise); recall at lengths where the full history does degrade (chapter 09).
