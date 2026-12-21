# Chapter 13 · Serving from Scratch

**Act III · Scale and Operate** · 15 lessons, 1 build session, 15 exercises, 1 checkpoint · branch `stage/13-serving-from-scratch`

## The customer's problem

Chapter 11's router sends part of the customer's requests to the own model, and chapter 12 found that a token of that model is cheaper than the API's only with a large batch kept full on a GPU that is busy. The customer's traffic is three kinds of request with different needs: the staff's chat questions, which a person reads as they stream; the agent's tickets, which a person checks once all turns are done; and the installer batches, which are due the next morning. Before the customer rents a GPU to serve them, the lab has to say how many of these requests one GPU serves within the latency the staff are used to, and from which load it costs less than the API. For the installer batches the price does not decide: they may not go to an API (chapter 06) and need a GPU the customer controls.

## The problem

A serving engine turns a GPU's arithmetic into answers. Each request reads its prompt in one step and writes its reply one token per step, and every running sequence keeps its keys and values in the GPU's memory. The engine decides at every step which sequences share it: as many as the memory holds and the latency allows. Continuous batching, a cache in blocks, and a cache for the prompts the requests share keep the batch full; preemption makes room when the memory runs out.

Serving one hour of traffic at many loads would take the GPU many hours. So the engine comes with a simulator: the same scheduler, with a model of a step's time in place of the GPU. It is only worth what its agreement with the engine is worth, and the first check showed what a benchmark of single steps does not see.

## What the lab can do afterwards

Describe a customer's load as requests and tokens per class; set latency objectives per class from what the users get today; measure a step's time and fit a model of it; count the sequences that fit into memory, reserved and in blocks; write an engine with continuous batching, a paged cache, a prefix cache and preemption, equal to plain generation; check a simulator against the engine and find where it is wrong; apply Little's law; find the load at which the 99th percentile breaks; and say what one GPU carries and what it costs against the API.

```mermaid
flowchart LR
    load["the customer's load<br/>three classes"] --> slo["objectives per class<br/>from the API's latency"]
    steps["steps on an H100<br/>prefill and decode"] --> model["step-time model"]
    memory["cache per sequence<br/>reserved and in blocks"] --> engine["engine<br/>continuous, paged, prefix cache"]
    model --> simulator["simulator<br/>the engine's scheduler"]
    engine --> check["simulator against engine<br/>what the grid did not see"]
    simulator --> check
    slo --> capacity["capacity at the objectives<br/>against the API's bill"]
    check --> capacity
```

## Prerequisites

Chapter 07 (the transformer and its cache), chapter 09 (the main run, whose model the engine serves), chapter 10 (the customer's model, Qwen3.5-2B), chapter 12 (the roofline, and the decode step of the customer's model). No API key and no GPU. Every lesson runs on a CPU from recordings: the customer's requests rendered with its model's tokenizer (`scripts/record_chapter13.py`), the GPU run `sv-bench` on one H100 (workflow *Train on GPU*), and the simulations of the peak hour (`scripts/simulate_chapter13.py`).

## Lessons

### Load and objectives

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 13.1 | [The Customer's Load](lessons/01-the-customers-load.ipynb) | What does the customer's day ask of a GPU? | The installer batches bring 98 percent of the prompt tokens and can wait; the staff's chat is 1 percent and cannot |
| 13.2 | [The Latency the Staff Are Used To](lessons/02-the-latency-the-staff-are-used-to.ipynb) | Which latency must the own model keep? | Chat: first token within 1 s, then 50 ms per token; a ticket: 10 s of model time; batches by the next morning; each for 99 percent |

### The engine's resources

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 13.3 | [Prefill and Decode](lessons/03-prefill-and-decode.ipynb) | How does a step's time grow with what it computes? | A fixed 8.9 ms, then with the context the decoders read; 256 sequences at short context cost 1.2 times one |
| 13.4 | [The Cache as the Ceiling](lessons/04-the-cache-as-the-ceiling.ipynb) | How much memory does one sequence hold? | Qwen: a fixed 19.76 MB plus 12.3 kB per token, as calculated; chapter 09's model 102.4 kB per token |
| 13.5 | [Static and Continuous Batching](lessons/05-static-and-continuous-batching.ipynb) | What does waiting for the longest request in a batch cost? | The chat's first token after 7.3 s at the median instead of 0.04 s, and 9 percent less throughput |
| 13.6 | [Blocks Instead of a Reservation](lessons/06-blocks-instead-of-a-reservation.ipynb) | How many more sequences fit when each holds blocks for its own length? | 3.8 times as many of Qwen's, 5.2 times as many of chapter 09's model (a calculation) |
| 13.7 | [When the Cache Is Full](lessons/07-when-the-cache-is-full.ipynb) | What does a full cache cost, and from which load? | The chat objective broke at x12 with the cache 41 percent full; preemption from x16 costs at most 1 percent of the prefill |

### Traffic

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 13.8 | [Prompts the Requests Share](lessons/08-prompts-the-requests-share.ipynb) | How much of the prompts is shared, and what does keeping it save? | 97 percent of an agent's first prompt; the prefix cache cut the computed prefill 8.1 times at x8 |
| 13.9 | [The Turns of an Agent](lessons/09-the-turns-of-an-agent.ipynb) | How much of an agent's prompt is new on each turn? | Its turns read 3.6 times the ticket's final length; the cache found 92 percent of it |
| 13.10 | [Little's Law](lessons/10-littles-law.ipynb) | How many requests are in flight at once? | Arrivals times time in the system, per class: at x8, 19 on average, 95 percent of them batches |
| 13.11 | [The Tail Before Saturation](lessons/11-the-tail-before-saturation.ipynb) | At which load does the 99th percentile break the objective? | The chat's at x64, before its median; the tickets' at no load at all: 9 of 64 write too long for 10 s on an idle GPU |

### The simulator

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 13.12 | [Simulator Against Engine](lessons/12-simulator-against-engine.ipynb) | Does the simulator predict the engine? | Up to x8, throughput within 1 percent and p99 3 to 25 percent short; at saturation (x32) 22 percent too optimistic |
| 13.13 | [What the Step Grid Did Not See](lessons/13-what-the-step-grid-did-not-see.ipynb) | Why did the engine's steps under load take longer than on the grid? | cuDNN planned every new shape (44.8 against 12.5 ms), and padding to the longest decoder cost 38 percent; buckets and a fit under load bring every kind of step within 5 percent |

### Capacity and cost

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 13.14 | [Three Classes on One GPU](lessons/14-three-classes-on-one-gpu.ipynb) | In which order should the engine serve the classes? | Priorities changed nothing, because nothing queued; batches at night lifted the tickets at x32 from 66 to 91 percent |
| 13.15 | [What One GPU Carries](lessons/15-what-one-gpu-carries.ipynb) | How much does one GPU carry, and from which load is it cheaper than the API? | With every class priced, one H100 breaks even at x19; it keeps the chat's objective up to x48, the tickets' at no load. The chat and the tickets stay on the API; the batches may not go there and need minutes of a GPU a night |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 13.16 | [Build: The Serving Engine](lessons/16-build-the-serving-engine.py) | How are the engine and its simulator built? | `lab.serve` in five commits, accepted against plain generation and the recorded runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 13.1 | Which class brings most of the prompt tokens if the tickets go to the own model and the staff double | [`ex01_other_mix.py`](solutions/ex01_other_mix.py) |
| 13.2 | How long an 80-token chat answer takes at the bounds | [`ex02_whole_answer.py`](solutions/ex02_whole_answer.py) |
| 13.3 | What one prefill costs the sequences decoding in the same step | [`ex03_mixed_step.py`](solutions/ex03_mixed_step.py) |
| 13.4 | Where Qwen's cache outgrows its state, and how many sequences fit on an L4 | [`ex04_state_and_cache.py`](solutions/ex04_state_and_cache.py) |
| 13.5 | What share of a static batch's places were empty | [`ex05_empty_places.py`](solutions/ex05_empty_places.py) |
| 13.6 | What the block size wastes | [`ex06_block_size.py`](solutions/ex06_block_size.py) |
| 13.7 | What one preemption costs in decode steps | [`ex07_recompute.py`](solutions/ex07_recompute.py) |
| 13.8 | How much of the shared prompt larger blocks still find | [`ex08_block_match.py`](solutions/ex08_block_match.py) |
| 13.9 | What a ticket's history costs with and without a prefix cache | [`ex09_history_cost.py`](solutions/ex09_history_cost.py) |
| 13.10 | How many requests are in flight at the customer's load, and how much memory they hold | [`ex10_in_flight.py`](solutions/ex10_in_flight.py) |
| 13.11 | At which load the tail is longest against the median | [`ex11_tail_ratio.py`](solutions/ex11_tail_ratio.py) |
| 13.12 | What a step-time model without prefill steps gets wrong | [`ex12_decode_only_fit.py`](solutions/ex12_decode_only_fit.py) |
| 13.13 | Where width buckets are cheaper than one padded rectangle | [`ex13_bucket_factor.py`](solutions/ex13_bucket_factor.py) |
| 13.14 | Up to which load the day's batches fit into the night | [`ex14_night_window.py`](solutions/ex14_night_window.py) |
| 13.15 | What a day on the API and a day of one H100 cost | [`ex15_day_bill.py`](solutions/ex15_day_bill.py) |

```bash
make exercises CHAPTER=13
```

## Interview exercise (without AI)

An endpoint receives 30 requests per second, each stays 4 seconds on average and holds 3,000 tokens of cache at 128 kB per token: how many requests are in flight, how much cache do they hold, and does it fit into 60 GB? Write a continuous-batching scheduler in plain Python: requests have an arrival step, a prompt length and an output length, the cache has a budget of blocks of 16 tokens; in every step each running sequence decodes one token and takes a new block when its last one is full, the sequence admitted last is preempted when no block is free, and waiting requests are admitted in arrival order while their prompt fits; return the step at which each request finishes. Ten requests arrive together, five want 10 output tokens and five want 100: what share of a static batch's places are empty over the run, and how many steps does a continuous batch need if five more requests of 10 tokens arrive at step 10? Every request starts with the same 1,000-token system prompt and 200 tokens of its own: with blocks of 16 tokens, what share of the prefill does a prefix cache save from the second request on? Reference solution: [`solutions/interview_serving.py`](solutions/interview_serving.py).

## The next question

One H100 serves the customer's chat up to 48 times its load, but keeps the tickets' objective at no load, and an hour of it costs as much as 19 peak hours of the API with every class priced (assuming the API's prompt cache finds what the engine's finds). The chat and the tickets stay on the API; the installer batches, which may not go there, take 0.1 hours of the GPU a night. What limits the GPU is not the memory, not the order of the queue and not the GPU's arithmetic: it is the customer's model writing a token every 27 ms, flat from batch 1 to 256, because its reference implementation launches its kernels one by one. The mean ticket's 264 reply tokens then take 7.1 s before any load, and 9 of the 64 recorded tickets take more than their 10 s. Every millisecond taken off a step brings more tickets inside. Chapter 14 measures the levers: lower precision, speculative decoding, chunked prefill and a production engine, each against what it costs in the customer's reliability.

## Design doc

[design/13-serving-from-scratch.md](../../design/13-serving-from-scratch.md): how many of the customer's requests one GPU serves within the objectives, how the engine and its simulator are built, and why the chat and the tickets stay on the API for now and the installer batches do not.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the engine computes what plain generation computes, the prefix cache finds exactly the shared blocks, the simulator schedules as the engine and predicts its recorded loads, the memory calculation holds, Little's law holds, and at the customer's load the chat and the batches keep their objectives, the tickets' being out of reach at any load.

```bash
make checkpoint CHAPTER=13
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/serve/blocks.py` | the block allocator: chained hashes, reference counts, a prefix cache that evicts the least recently used block |
| `src/lab/serve/scheduler.py` | requests and the scheduler: static or continuous batching, a token budget per step, priorities, preemption by recomputation |
| `src/lab/serve/paged.py` | the paged model: chapter 07's GPT reading keys and values through block tables, decoders grouped by width |
| `src/lab/serve/engine.py` | the run loop, step shapes, width buckets, traces of finished requests and steps |
| `src/lab/serve/steptime.py` | the step-time model, its fit, its transfer to another GPU by datasheet |
| `src/lab/serve/sim.py` | the simulator (the engine's loop with modelled steps), the replay of a recorded run, the summary of a run |
| `src/lab/serve/traffic.py` | the customer's day: Poisson arrivals by hour, agent turns that wait for their tools, shared prompts |
| `src/lab/serve/slo.py` | objectives per class, their check with n and interval, goodput |
| `src/lab/serve/kv.py` | the memory of a sequence, reserved and in blocks |
| `src/lab/serve/bench.py`, `gpu.py`, `examples.py` | the step grid, the GPU plan `sv-bench`, and the recordings the lessons read |
| `scripts/serving_gpu.py` | the plan `sv-bench`, started by the workflow *Train on GPU* (`docs/gpu-providers.md`) |
| `scripts/record_chapter13.py`, `scripts/simulate_chapter13.py` | the customer's requests in Qwen's tokens, and the simulated peak hours |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Yu et al.: Orca](https://www.usenix.org/conference/osdi22/presentation/yu): iteration-level scheduling, the origin of continuous batching
- [Kwon et al.: Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180): the paged cache of lesson 13.6
- [Zheng et al.: SGLang](https://arxiv.org/abs/2312.07104): a prefix cache as a radix tree, where this chapter uses chained block hashes
- [Agrawal et al.: Taming throughput-latency tradeoff in LLM inference with Sarathi-Serve](https://arxiv.org/abs/2403.02310): chunked prefill, measured in chapter 14
- [Zhong et al.: DistServe](https://arxiv.org/abs/2401.09670) and [Patel et al.: Splitwise](https://arxiv.org/abs/2311.18677): prefill and decode on separate GPUs
- [Little: A proof for the queuing formula L = λW](https://doi.org/10.1287/opre.9.3.383) and [Dean and Barroso: The tail at scale](https://doi.org/10.1145/2408776.2408794): lessons 13.10 and 13.11
- [NVIDIA cuDNN: graph API and execution plans](https://docs.nvidia.com/deeplearning/cudnn/): why a new shape costs a new plan (lesson 13.13)
