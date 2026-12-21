# Design Doc 13 · How Many of the Customer's Requests One GPU Serves, and Whether It Pays

**Chapter:** [13 Serving from Scratch](../act-3-scale-and-operate/13-serving-from-scratch/) · **As of:** 2026-12-21 · **Customer:** the router of chapter 11 sends requests to the own model; how many of the customer's chat questions, tickets and installer batches does one GPU serve within the latency the staff are used to, and from which load is it cheaper than the API?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The GPU measurements are four recorded runs on one preemptible H100 SXM at Nebius (plan `sv-bench`), with three versions of the engine (the first two runs share one); the engine serves the lab's own model from chapter 09 (d20, 436 million parameters), because it is written for that model's attention, and the customer's model (Qwen3.5-2B) enters through its measured step times. The loads of an hour and more are simulated with a step-time model fitted on the H100's steps and checked against the engine on five recorded loads of the d20. The simulations of the customer's Qwen use the same scheduler with Qwen's measured steps; no engine run of Qwen checks them. Timings are medians of one machine and carry no interval.

## 1. Problem and requirements

- **Functional:** a load profile of the customer's day per class; objectives per class taken from the latency the staff get from the API today; an engine that serves the three classes with continuous batching, a paged cache, a prefix cache and preemption, and computes exactly what plain generation computes; a simulator that predicts the engine at loads the GPU was not run at; the capacity of one GPU at the objectives and its cost against the API.
- **Non-functional:** a simulator is used only where it was checked against the engine, or, for the customer's model, which the lab's engine does not run, is marked as a simulation with the same scheduler and the model's measured steps; every claim about the customer's model on a GPU the lab did not run (the L4) is marked as a calculation; prices only from `lab.core.cost`.
- **Out of scope:** making a step faster (lower precision, speculative decoding, CUDA graphs, a production engine: chapter 14), the cluster, autoscaling and failover (chapter 15). The router's own cost is negligible (a logistic regression of chapter 11) and is not modelled.

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| The customer's day | 899 chat questions, 42 tickets, 1,332 installer batches on the drawn day (`lab.serve.traffic`) | lesson 13.1 | 26.4 million prompt and 1.9 million reply tokens; batches 98 and 96 percent of them |
| Peak hour | 10:00 to 11:00, the profile's busiest hour | `lab.serve.traffic.PROFILE` | 1.6 times the day's mean rate by assumption (on the drawn day of lesson 13.1, chance made 11:00 to 12:00 the busiest, at 1.49 times) |
| Memory per sequence, Qwen3.5-2B | 6 of 24 layers with keys and values (12.3 kB per token), 18 Gated DeltaNet layers (19.76 MB per sequence) | lesson 13.4 | 58.4 MB at the mean length of 3,148 tokens (calculation, matched by the H100's measurement) |
| Sequences on an H100 | reservation of 16,384 tokens against blocks of 16 for the recorded lengths | lesson 13.6 | 308 against 1,166 for Qwen, 42 against 220 for the d20 (calculation) |
| A ticket's floor | the recorded tickets' reply tokens (mean 264, longest 485) at Qwen's 27 ms per decode step (flat from batch 1 to 256) | 264 x 0.027; 485 x 0.027 | 7.1 s and 13.1 s against the 10 s objective before any load; 9 of 64 tickets (14 percent, 8 to 25) lie above it (calculation from measured steps) |
| Break-even against the API | Claude Haiku bills 0.24 USD for the peak hour at the customer's load with all three classes priced; an H100 costs 4.50 USD per hour | 4.50 / 0.24 | 19 times the customer's load (calculation, assuming the API's prompt cache finds the 88 percent the engine's finds; without it 7.8 times). With the chat and the tickets alone, 0.017 USD without a cache: 271 times, the L4 54 times |
| The day's batches at night | 27.6 million tokens at the 78,915 tokens per second of the simulated H100 | lesson 13.14 | 0.1 hours; the night of 13 hours holds them up to 134 times the load (calculation) |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| Stay on the API | the chat and the tickets to Claude Haiku as today | under 0.02 USD per peak hour at the customer's load; with the batches it would be 0.24, and 1.48 USD per working day | not open to the installer batches: the data protection agreement allows them only on systems the customer controls (chapter 06) |
| Batches on a GPU at night | one H100 for the installer batches alone, rented by the hour | 0.1 hours of work, 4.50 USD per night if billed for one hour (calculation) | chapter 10's model solves few of them; until it does, a person takes them |
| One H100, own engine | continuous batching, paged and prefix cache on the customer's model | 4.50 USD per hour, every hour | idle hours are paid; the ticket objective |
| One L4, own engine | the same on the cheapest priced GPU | 0.90 USD per hour | a slower decode; not measured |
| Static batching | form a batch, serve it to its longest request | simplest engine | waiting for the longest request |
| Reserve memory for the longest sequence | one region per sequence | no block tables | 3.8 times fewer of Qwen's sequences fit |
| Batches at night | the installer batches only outside the working day | a job with a deadline | the morning deadline at very high loads |

## 4. Decision

The chat and the tickets stay on the API; the installer batches run at night on a GPU the customer controls, as soon as its model is reliable enough for them. The batches are not a question of price: the data protection agreement does not allow them at an API, and they are 98 percent of the tokens. For the rest it is one. With every class priced, as for a customer without that condition, one H100 becomes cheaper than the API only from 19 times the customer's load (7.8 times if the API's cache found nothing), the L4 from 3.8 times (a calculation from the datasheet); with the chat and the tickets alone, from 271 and 54 times, beyond every load simulated. Both keep the chat's objective up to x48 and x8, but neither keeps the tickets' objective at any load: 9 of the 64 recorded tickets on the H100, and 29 on the L4, write too many tokens for 10 s even on an idle GPU. The hours simulated up to x4 show every ticket in time (29 of 29 at x4) only because they drew none of the nine. What limits the tickets is the time per token of the customer's model, not memory and not the order of the queue: that changes when a step gets faster, which chapter 14 measures. Once the batches have their GPU, the chat could use its idle hours at no further cost if it is rented for the day anyway; the tickets stay on the API.

The engine is built anyway, as the reference the lab measures against: continuous batching, blocks of 16 tokens with a prefix cache by chained hashes, preemption of the last sequence in queue order (lowest priority, latest arrival) by recomputation, priorities by class, decoders grouped into width buckets, and cuDNN switched off for attention. The installer batches are scheduled at night whenever a GPU serves the customer, because they are 98 percent of the tokens and only need the next morning.

```mermaid
flowchart LR
    req["requests<br/>chat, tickets, batches"] --> sched["scheduler<br/>budget, priorities, preemption"]
    sched --> blocks["block allocator<br/>prefix cache by hash"]
    sched --> exec{"executor"}
    exec -- GPU --> paged["paged model<br/>width buckets"]
    exec -- simulator --> steptime["step-time model<br/>fitted on the H100"]
    paged --> trace["trace<br/>steps and requests"]
    steptime --> trace
    trace --> slo["objectives per class<br/>n and interval"]
```

**The scheduler** is shared by the engine and the simulator, so the two can differ only in how long a step takes; with the same clock they schedule every request at the same step (checkpoint goal 3). **The block allocator** gives each sequence blocks as it grows and finds the blocks a new prompt shares with earlier ones. **The paged model** reads keys and values through block tables; it groups its decoders by width, so the shapes repeat and above 256 tokens no decoder reads more than about twice its length. **The step-time model** is a sum of terms with non-negative coefficients, fitted on measured steps; the simulator uses the fit on the engine's steps under load. **The objectives** are checked per class with their n and interval.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| The API's latency today | 96 one-ticket episodes; 40 chat answers per provider; 1 stream each | every ticket within 7.1 s of model time (100 percent, 89 to 100 percent per provider); complete chat answers 1.2 to 1.6 s at the median; first token after 0.5, 1.3 and 3.5 s | lesson 13.2 |
| The engine's steps (d20) | 63 grid steps | a fixed 8.9 ms; 256 decoders at context 128 cost 1.2 times one; median error of the fit 6.7 percent, at most 24 | lesson 13.3 |
| Qwen's memory per sequence | contexts 512, 2,048, 8,192 | 26.1, 44.9 and 120.4 MB measured, equal to the calculation | lesson 13.4 |
| Static against continuous batching | 1,634 requests at x8, ten minutes on the H100 | chat first token 7.30 s against 0.04 s at the median; 508 against 556 reply tokens per second | lesson 13.5 |
| Where the d20's engine breaks | simulated peak hour, x1 to x24 | chat within objective 100 percent up to x8 (1,167 of 1,167, 99.7 to 100 percent), 48 percent at x12 (824 of 1,722, 45 to 50 percent) with the cache at most 41 percent full | lesson 13.7 |
| Prefix cache | simulated peak hour at x8 | found 97, 88 and 21 percent of the agents', batches' and chat's first prompts; computed prefill 32.8 to 4.1 million tokens | lesson 13.8 |
| An agent's turns | 64 recorded tickets | 4.3 turns, prompts 3.6 times the final length, 26 prompt tokens per reply token; 92 percent of the agents' prompt tokens found in the cache at x8 | lesson 13.9 |
| Little's law | simulated peak hour at x8 | in flight equals arrivals times latency for each class; 19 on average, 95 percent of them batches | lesson 13.10 |
| Where the objectives break, Qwen on the H100 | simulated peak hour, x1 to x64; 64 recorded tickets | chat 99.9 percent up to x48 (6,922 of 6,927), 95 percent at x64; tickets: at most 86 percent on an idle GPU (55 of 64, 75 to 92 percent, a calculation); the load adds 5 misses of 128 at x16 and 62 of 253 at x32 | lesson 13.11 |
| Simulator against engine, grid model | 5 loads on the H100 | throughput within 1 percent and p99 of the first token 3 to 25 percent short up to x8; at x32 throughput 22 percent too high | lesson 13.12 |
| What the grid did not see | 4 runs, 3 versions of the engine | cuDNN on a growing width 44.8 against 12.5 ms per step; with one padded rectangle, steps of 9 to 64 decoders took 1.38 times the prediction; with buckets 1.03; fitted under load 0.99 to 1.05 for every kind of step, the load x8 included, which was not in the fit | lesson 13.13 |
| Policies for three classes | simulated peak hour, x8, x16, x32 | priorities identical to arrival order; batches at night lifted the tickets at x32 from 66 (168 of 253, 60 to 72 percent) to 91 percent (230 of 253, 87 to 94 percent) | lesson 13.14 |
| Capacity and cost | simulated peak hours | H100: chat up to x48, break-even at x19.1; L4 (calculation): chat up to x8, break-even at x3.8; tickets at no load (written in time on an idle GPU: 55 and 35 of 64) | lesson 13.15 |

What would have changed the decision for the chat and the tickets: a GPU that is already paid for the whole day, together with a ticket objective met on it. The second needs a faster decode step: at 20 ms instead of 27 the longest recorded ticket's floor falls from 13.1 to 9.7 s, at 10 ms to 4.9 s (a calculation; whether the tail then holds under load is not measured).

## 6. Cost and operations

The four GPU runs took 13,936 seconds of H100 time, at most 17.4 USD at the on-demand price (a calculation; the machines were preemptible and cheaper). The first two runs measured the first version of the engine (the second repeated the loads the first lost to an out-of-memory error), the third the engine without cuDNN, the fourth the width buckets; each repeated what the one before could not explain. The simulations of the lessons run on a CPU in about 20 minutes (`scripts/simulate_chapter13.py`).

The first simulator was wrong by a factor of two to three, and the cause was in the measurement, not in the model: the step grid repeated each shape, so it never paid for cuDNN's plan per shape, and its decoders all had the same length, so it never paid for padding. An engine benchmark has to run steps the way production runs them, and the step-time model is fitted on steps under load, with the grid kept for the shapes the load does not reach. A simulator is trusted only up to the loads it was checked at: at saturation the grid's model was 22 percent too optimistic, because the steps there read more context than any step of the grid.

Failure modes: a full cache preempts the last sequence in queue order and recomputes it, which cost at most 1 percent of the prefill even at x24; the objective broke earlier, from step time. A short test hour hides a tail: up to x4 the simulated hours drew none of the long tickets. A prompt whose first tokens vary per request (a date, a name) defeats the prefix cache.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Chat and tickets on the API, batches on an own GPU at night | everything on one H100, or everything on the API | the chat and the tickets alone would need 271 times the load to pay for an H100, and the tickets miss their objective at any load; the batches may not go to an API |
| Ticket objective as the model's time | wall time including the tools | the API's recordings contain the model's time only; the tools are the customer's systems |
| Continuous batching | static batching | the chat waited 7.3 s at the median under static batching |
| Blocks of 16 with a prefix cache | a reservation per sequence | 3.8 times as many sequences fit; 97 percent of an agent's first prompt is found |
| Preempt the last in queue order, recompute | swap to CPU memory | recomputation cost 1 percent of the prefill at the worst load; no transfer path to build |
| Width buckets, cuDNN off | one padded rectangle | the shapes repeat; the step-time model predicts the steps within 5 percent |
| Step-time model fitted under load | fitted on the grid only | the grid's model missed saturation by 22 percent |
| Batches at night | priorities in the peak hour | priorities only order a queue, and at these loads nothing queued |

Open: the engine serves the lab's d20, not the customer's model, whose linear-attention state a paged pool does not hold; Qwen's step times come from Hugging Face's implementation, which is launch-bound (lesson 12.4), so its capacity here is a lower bound for an optimised engine. The share of tickets that are too long rests on 64 recorded episodes, and they are the frontier models' replies; the customer's own model may write longer or shorter ones. The L4 was not measured. Why the large steps at saturation cost more per context token than the grid's is not explained; the runs do not separate the scattered blocks from the larger number of groups.
