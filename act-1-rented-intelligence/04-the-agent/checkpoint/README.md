# Checkpoint 04 · The Agent

**Goal:** the verifier of the customer's workflows passes its controls for five customers; the designed agent gets the work done on 24 tasks with four trials each, measured as pass@1 and pass^4; the agent survives a crash at every write; the coding agent works on the lab's own code in a sandbox that catches every mutant and holds; a deep agent works through a long queue at least as reliably as the simple loop; and an executor that checks its handoff stops most wrong ones.

| Check | Measurement | Ground truth |
|---|---|---|
| Verifier | the oracle passes all 24 tasks, the agent that does nothing exactly the 8 without a write, for seeds 0 to 4 | the workflows and the seeded backend |
| Success rate | pass@1 of the designed agent, three providers pooled, at least 70 percent of 288 runs | the verifier |
| Reliability | pass^4, three providers pooled, at least 45 percent of 72 provider-task pairs | the verifier |
| Metrics | for every provider pass^k falls with k, never exceeds pass@k, and equals it at k = 1 | the definitions |
| Durable state | resumed from the journal with idempotency keys, clean at every crash point of 120 tasks; a restart is not | the verifier and the write log |
| Sandbox | the unchanged copy passes, every mutant fails a test, paths outside and changes to the tests are refused | the lab's own tests |
| Coding agent | at least 60 percent of the coding runs, three providers pooled, are accepted by the verifier | the lab's own tests |
| Long runs | the deep agent solves at least 70 percent of the tickets on queues of 32 (192 ticket runs, three providers pooled), and for every provider at least as many as the simple loop on the same queues | the verifier, per ticket |
| Handoffs | the checking executor carries out at most 50 percent of 144 wrong handoffs, three providers pooled | the verifier |
| Hygiene | every scenario recorded, no keys in cassettes | regex scan |

```bash
make checkpoint CHAPTER=04
```

## What is really being checked

An agent eval is only as good as its verifier, so the verifier is checked first, with two controls on five customers: a perfect agent must pass everything, and an agent that does nothing must pass exactly the tasks where the workflow forbids any write. A verifier that rewards activity or inaction fails one of them.

pass@1 says how often the agent succeeds on one try; pass^4 says how many tasks it solves on every one of four tries, which is what the customer relies on when the agent acts on every ticket. The thresholds pool the three providers, so that the check is about the agent design and the eval, not about one model; the lessons report each provider with its interval.

The crash check needs no model: a perfect agent plays it, so every failure comes from the crash. The restart that fails is part of the check: it shows that the crash injection does damage when nothing protects against it.

The long-run check is about reliability, not tokens: the recorded models batch their tool calls, so the simple loop reads fewer tokens per ticket at every length (lesson 04.10), and the deep agent has to earn its cost by solving more. The handoff check uses handoffs that are wrong on purpose, so it does not depend on how often triage errs.

The thresholds were set on synthetic cassettes, before any model was recorded, and kept for the recorded cassettes. The goal of the long-run check changed with the recording: it first compared the growth of tokens per ticket, which the batching models made meaningless. The recorded agents pass the thresholds by a wide margin: pooled pass@1 of the designed agent 100 percent (288/288), pass^4 100 percent (72/72), the coding agent 87 percent (47/54), the deep agent on queues of 32 100 percent (192/192), wrong handoffs carried out by the checking executor 1 percent (1/144). An eval that every agent passes cannot rank agents any more; chapter 05 builds a harder one.

## Reference solution

The checkpoint tests the code in `src/lab/agent`, which is the reference solution. In the build session (`stage/04-the-agent`) the same code is written step by step; at the end of it the checkpoint turns green.

## With your own API keys

These tasks cost cents to a few dollars and have no automated solution, because the result depends on what the real models return.

1. Record the chapter with the workflow *Record fixtures* (chapter 04) and run `make checkpoint CHAPTER=04`. Where do real models fail: on the tasks that demand an action, or on those that forbid it?
2. Run the designed agent with a larger model of one provider (`make_client(provider, model=...)`) on the eight return tasks, four trials. Does pass^4 rise beyond the interval, and what does a task cost?
3. Run the deep agent of lesson 04.10 with a larger model as the lead and the default model as the workers. Does the lead's share of the tokens justify the better planning on queues of 32?
4. Give the portal agent of lesson 04.9 screenshots instead of the accessibility tree, with a provider's computer-use tool. How many steps and tokens does a return task take, and does pass@1 change?
