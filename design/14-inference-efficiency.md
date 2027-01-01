# Design Doc 14 · How Cheap the Customer's Requests Can Get Without Losing Reliability

**Chapter:** [14 Inference Efficiency](../act-3-scale-and-operate/14-inference-efficiency/) · **As of:** 2026-12-25 · **Customer:** its own model misses the tickets' objective at 27 ms per token, and its installer batches need a GPU it controls; which engine, card, number format and settings serve its requests within the objectives, at which price, and does the model still solve the same tickets?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The GPU measurements are four recorded runs of the plan `ie-bench` at Nebius, two on an H100 SXM and two on an L40S, all of the customer's model (chapter 10's Qwen3.5-2B after GRPO) in the production engine vLLM 0.35.0. Loads between the measured ones and pairs of GPUs are simulated with chapter 13's simulator and this engine's step times. Traffic and tasks are synthetic. Timings are medians of one machine and carry no interval.

## 1. Problem and requirements

- **Functional:** serve the chat, the tickets and the installer batches with chapter 13's objectives (chat: first token within 1 s and 50 ms per token; tickets: 10 s of model time; batches by the next morning; each for 99 percent); offer the model in the number formats that come into question; state a price per million reply tokens for each card and load.
- **Non-functional:** no loss of reliability that the 64 tasks can show, measured as pass^k against bf16 and against the scatter that sampling alone produces; the router and the judge of chapter 11 stay calibrated without being fitted again; a price counts only at a load at which every objective holds; prices only from `lab.core.cost`.
- **Out of scope:** the cluster, starting and stopping machines, failover and the bill per department (chapter 15); a smaller model; training for a format.

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Target per step | 64 recorded tickets within 10 s, the first tokens as measured in chapter 13 | lesson 14.1 | 20.4 ms instead of 27.0 (calculation) |
| The floor of a step | 2-billion-parameter model in bf16 at the H100's memory bandwidth | lesson 14.1 | 1.12 ms, 0.52 in INT4: at 27 ms per step the bits are worth 2 percent (calculation) |
| The same floor on an L40S | almost a quarter of the bandwidth | lesson 14.7 | INT4 can save 2.4 ms per step (calculation) |
| Price per hour | on demand | `lab.core.cost` | H100 4.50 USD, L40S 1.55 USD, 2.9 times less |
| The API's bill | Claude Haiku, the customer's peak hour with every class priced, the API's prompt cache finding the 88 percent the engine's finds | `lab.infer.costs.peak_hour` | 0.236 USD, 0.80 USD per million reply tokens; the chat and the tickets alone 0.017 USD, without a cache (calculation) |
| Gain of a faster decode under load | 30 percent of the time only decodes with 64 requests in flight | Amdahl's law, lesson 14.12 | 1.4 times if those steps took no time (calculation); the run gained 1.48, because steps that read prompts decode as well |

## 3. Options

| Option | What it shortens | Measured or calculated here | Risk |
|---|---|---|---|
| A production engine | launches between kernels | 27.0 to 2.1 ms per step on the H100, 5.9 on the L40S | a dependency the lab does not control |
| A smaller card (L40S) | the hourly price, 2.9 times | 2.7 to 3.9 times slower | a lower limit: x32 instead of x64 |
| FP8 or INT8 | bytes read per step | no gain on the H100; FP8 1.28 times on an L40S with one sequence, 1.03 with 256 | small, if checked per customer |
| INT4 with calibration | the same, a quarter of the bytes | 1.76 and 1.07 times on the L40S | loses its way more often |
| Speculative decoding, copying | steps per token | 2.27 times with one request, 1.48 with 64 | the gain belongs to texts that repeat their prompt |
| Speculative decoding, trained layer | the same | 1.78 and 1.37 times | one more set of weights to keep in step with the model |
| A smaller token budget per step | pauses between tokens | 99th percentile of the pauses halved, the chat's objective broken at x64 | lost throughput |
| Separate GPUs for prompts and tokens | interruptions of decoding | p99 per token to a third at x128, no objective changes (calculation) | two pools to balance |
| Stay on the API | nothing to run | 0.80 USD per million reply tokens | not open to the installer batches (chapter 06) |

## 4. Decision

The installer batches run at night on one L40S, in the production engine, with bf16 weights and the engine's default token budget, as soon as the model is reliable enough for them. It is not yet: it solves 26 percent of the requests with three to ten tickets (405 of 1,536, 24 to 29): 64 percent with three (327 of 512, 60 to 68), 12 with six (63, 10 to 15) and 3 with ten (15, 2 to 5). The judge accepts 13 of those 1,536 results. Until a better model exists, a person takes the batches, as in chapter 13. The chat and the tickets stay on the API.

- **The engine first.** It met the tickets' objective alone: all 64 recorded tickets finish within 10 s, the longest after 1.1 s on the H100 and 3.0 s on the L40S (64 of 64, 94 to 100 percent), with the same weights and therefore the same answers.
- **The L40S.** The batches are the only class that needs an own GPU. The card does a day's batches in 0.19 hours (calculation) and is billed for one hour at 1.55 USD, 0.85 USD per million reply tokens, the H100 at 4.50. At their largest measured loads the L40S is also cheaper per token, 0.165 against 0.239 USD; the two would cost the same if the H100 carried the 96 times the simulator allows. So the larger card has no advantage before the customer needs more than 32 times its load.
- **bf16.** No format moved the largest load that holds: on the H100 all four miss the objectives at x128, with 22 to 24 percent of the chat in time. FP8 is allowed: its pass rates per task differ from bf16's no more than sampling alone would make them. INT4 is not: its pass rate stays within its interval, but it stops at the step limit almost five times as often and writes 65 percent more tokens, which costs more than the bits save in a full batch.
- **The API for chat and tickets, now for the price alone.** They would need 93 times the load to pay for an L40S, 271 times for an H100 (calculation, without a prompt cache at the API; with one, more).
- **A copying draft is the next setting to switch on** for the batches. It needs no weights and does not change the answers. It was measured on the H100 only and saves minutes of a night the customer pays by the hour, so it waits until the card is filled.

```mermaid
flowchart LR
    req["requests"] --> router["router<br/>chapter 11"]
    router -- "chat, tickets" --> api["API"]
    router -- "installer batches" --> night["night queue"]
    night --> l40s["one L40S<br/>production engine, bf16"]
    l40s --> judge["judge<br/>chapter 11"]
    judge -- accept --> done["done"]
    judge -- "revise, escalate" --> person["a person"]
```

**The driver** (`lab.infer.production`) feeds the engine chapter 13's requests and records the same traces, so objectives and summaries are chapter 13's code. **The formats** (`lab.infer.quant`, `checkpoint`) are written from scratch and stored in the layout the engine reads. **The step-time model** (`lab.infer.steptime`) is fitted on single steps and gives a step that reads a prompt a floor, a lower one up to 512 tokens, where the engine has recorded graphs. **The price** (`lab.infer.costs`) is reported only at loads that keep every objective.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Time per decode step, 512 tokens of context | 1, 64 and 256 sequences | H100 2.1, 4.1 and 10.0 ms; L40S 5.9, 10.8 and 26.5 ms; without recorded graphs 14.7 ms on the H100 with one | lessons 14.2, 14.3 |
| Tickets on an idle GPU | 64 recorded tickets | 64 of 64 within 10 s on both cards (94 to 100 percent) | lessons 14.2, 14.3 |
| Divergence from bf16 | 64 recorded conversations | nats per token: INT8 0.0009, INT4 0.351 with a scale per row, 0.136 with groups of 128, 0.025 with calibration; with rounded inputs INT8 0.0085, FP8 0.0058 | lessons 14.4 to 14.6 |
| Steps per format | 1 and 256 sequences | H100: none faster beyond 3 percent, INT8 18 and INT4 11 percent slower with one; L40S: INT4 1.76 and 1.07 times faster, FP8 1.28 and 1.03 | lesson 14.7 |
| pass@1 per format | 64 tasks, 32 trials each | bf16 44 percent (902 of 2,048, 42 to 46), again 43 (885); FP8 43 (884, 41 to 45); INT8 44 (899, 42 to 46); INT4 calibrated 42 (866, 40 to 44) | lesson 14.8 |
| pass^8 against bf16, paired by task | 64 tasks | FP8 -0.9 points (-3.0 to +0.9), INT8 -0.8 (-2.4 to +0.7), INT4 -2.6 (-7.6 to +2.5) | lesson 14.8 |
| Scatter of one task's pass rate against bf16 | 64 tasks, 32 trials each | FP8 6.5 and INT8 6.3 points, where sampling alone gives 7; INT4 15.8; bf16 repeated with the same seeds 3.7 | lesson 14.8 |
| Episodes stopped at the step limit | 2,048 per format | bf16 2 percent (37, 1 to 2), again 1 (27, 1 to 2), FP8 1 (30, 1 to 2), INT8 1 (23, 1 to 2), INT4 9 (176, 7 to 10) | lesson 14.8 |
| Router after rounding | 544 episodes let through per format | right: bf16 96 percent (521, 94 to 97), FP8 97 (529, 96 to 98), INT8 96 (524, 94 to 98), INT4 98 (531, 96 to 99); 512 of the 544 are single tickets; calibration error 0.05 to 0.07 | lesson 14.9 |
| Judge after rounding, all requests | accepted results per format | right: bf16 96 percent (503 of 525, 94 to 97), FP8 96 (510 of 529, 94 to 98), INT8 96 (503 of 524, 94 to 97), INT4 98 (510 of 523, 96 to 99); 511 or 512 of them single tickets | lesson 14.9 |
| The installer batches, three to ten tickets | 1,536 episodes per format | solved: bf16 26 percent (405, 24 to 29), FP8 25 (382, 23 to 27), INT8 26 (401, 24 to 28), INT4 24 (361, 21 to 26); accepted by the judge: 13, 17, 12 and 12, of them right 6, 8, 5 and 6 | lesson 14.9 |
| Drafts, whole run | 32, 96 and 320 prompts with 1, 8 and 64 in flight | copying 2.27, 1.53 and 1.48 times faster; the trained layer 1.78 times with one and 1.37 with 64 | lessons 14.11, 14.12 |
| Token budget of 512 at x64 on the H100 | 807 chat requests, 55 tickets | chat in time 62 percent (500 of 807), tickets 73 (40 of 55); with 2,048 and more all | lesson 14.13 |
| Largest load that keeps every objective | five minutes of the peak hour | H100 x64 (807 of 807 chat requests, 55 of 55 tickets), not x128; L40S x32 (402 of 402, 33 of 33), not x64 | lesson 14.16 |
| Simulator against the engine | 7 loads on two cards | below the limit: throughput within 0.5 percent, cached share within 0.1 points, median time per token within 18 percent, the first token up to twice too early; past it 30 and 44 percent too many tokens per second; the same verdict on the objectives at all 7 | lesson 14.14 |
| Price at the objective (calculation) | measured loads | H100 0.239 USD per million reply tokens at x64, L40S 0.165 at x32, API 0.80; at the customer's own load 15.30 and 5.27 | lesson 14.16 |

What would have changed the decision: a format that moved the largest load that holds, or a chat and ticket load near 93 times today's. What puts the batches into operation is a model that solves them, not a format. For FP8, a customer whose texts drive single features further out than these, or a lower bound of the paired interval below minus five points.

## 6. Cost and operations

The parts kept from the four runs took 9,899 seconds of H100 time and 4,172 seconds of L40S time, 12.4 and at most 1.8 USD at on-demand prices (a calculation; the L40S machines were preemptible). The machines ran longer than that: an earlier run on the H100 lost its engine parts to a process that could not start a second time on the GPU, the first of the two H100 runs hung in its second evaluation and was repeated, and one part of the second L40S run never finished. Since then every part has its own time limit and writes its own file. The simulations run on a CPU (`scripts/simulate_chapter14.py`).

Two parts are missing. INT4 without calibration did not finish its evaluation within 2,700 seconds, so no pass rate is claimed for it. INT4 on the L40S at x32 was not measured under load; its limit there is a simulation.

Failure modes: past its limit the engine loses the histories of queued conversations from its cache (62 and 52 percent found instead of 75), reads them again, and falls further behind; the simulator does not show this. An endpoint is therefore sized with a margin below the simulated limit, and new requests are turned away before the queue grows. A calibrated format carries the texts it was calibrated on, so it is made again when the customer's texts change. After every change of model or format the suite runs once and the old router and judge are applied: the number to watch is the share that was right among the accepted results.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| A production engine, checked against the lab's simulator | make the lab's own engine faster | it met the objective at once; the own engine stays the reference that explains it |
| L40S for the batches | H100 | billed by the hour, a night costs 1.55 instead of 4.50 USD |
| bf16 | FP8 | no gain where the customer stands; FP8 is ready if the load grows |
| No INT4 | INT4 for its speed on the L40S | in a full batch the step is 1.07 times faster and the model writes 1.65 times as many tokens; it hits the step limit in 176 instead of 37 episodes |
| Default token budget | 512 tokens | one token in a hundred waits longer than 33 ms with the default, which is below the 50 ms the staff accept |
| Requests shared between two GPUs, if two are needed | prompts and tokens on separate GPUs | the same price and the same objectives kept, without a balance to maintain (calculation) |
| Copying draft first | the trained draft layer | the same tokens per step at a third of the cost per step |

Open: the objectives held for every one of 33 and 55 tickets, which leaves room for up to 10 and 7 percent of misses; the objective of 99 percent needs more recorded hours. The router and the judge were checked on the 64 tasks they were fitted on, each task predicted without itself, and what they let through is nearly all single tickets, which stay on the API: for the batches their word is hardly tested, because they hardly give it. Speculation was measured with a fixed number of requests in flight and not under the load of the peak hour, and only 2 of the 32 prompts of the comparison were questions from the staff. Drafts and the L40S were never measured together. The model's 26 percent on the batches, and above all its fall from the third ticket on, is the real limit of this design: with today's judge 1,523 of 1,536 batch results still end with a person or go back for revision, whatever the engine costs.
