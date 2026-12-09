# Checkpoint 02 · The Chat App

**Goal:** at half the token budget, compaction and memory recall at least 80 percent of the facts in 100-turn conversations, at least 25 points more than a sliding window, with three providers.

| Check | Measurement | Ground truth |
|---|---|---|
| Recall at half the budget | mean recall of `compact` and `memory` over 10 conversations, 8 facts each, against the `window` | the seeded generator in `lab.chat.conversations` |
| Budget in provider tokens | prompt tokens of the question request, strategy against full history, at most 0.55 | the providers' own `usage` |
| Memory in a new chat | recall with only the saved memory and no history, at least 70 percent | the same generator |
| Reference | full history recalls at least 90 percent | the same generator |
| Hygiene | ground truth contains changed facts and distractors, no keys in cassettes | regex scan |

```bash
make checkpoint CHAPTER=02
```

## What is really being checked

The conversations are written by a generator, not by a model, so the history is identical for every provider and every strategy, and the right answer is known. Some facts change during the conversation and only the latest value counts; some have a distractor, the same kind of fact about someone else. A strategy that keeps "a summary of the conversation" without the exact values fails here, and so does one that keeps the old value of a changed fact.

The budget is checked with the providers' token counts, not with the four-bytes-per-token estimate the strategies use to decide what to evict.

## Reference solution

The checkpoint tests the code in `src/lab/chat`, which is the reference solution. In the build session (`stage/02-the-chat-app`) the same code is written step by step; at the end of it the checkpoint turns green.

## With your own API keys

These tasks cost cents and have no automated solution, because the result depends on what the real models answer.

1. Record the chapter again with `make record CHAPTER=02` (under one dollar) and run `make checkpoint CHAPTER=02`. Models change; does the gap between window and compaction stay?
2. Raise `RECALL_TURNS` in `lab.chat.examples` to 300 and record only `recall-*-anthropic`. Does compaction lose more facts when it has to summarize its own summary more often?
