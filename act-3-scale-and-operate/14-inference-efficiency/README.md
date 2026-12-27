# Chapter 14 · Inference Efficiency

**Act III · Scale and Operate** · 16 lessons, 1 build session, 16 exercises, 1 checkpoint · branch `stage/14-inference-efficiency`

## The customer's problem

Chapter 13 measured what one GPU can do for the customer and ended with two obstacles. The customer's model writes a token every 27 ms, so 9 of 64 recorded tickets take longer than the 10 seconds the staff accept, even on an idle GPU. And an H100 costs as much as 19 peak hours at the API. The installer batches need a GPU the customer controls in any case, because they may not go to an API (chapter 06). The customer asks how cheap its requests can get without the answers becoming slower or less reliable than today.

## The problem

There are many levers, and each is advertised with a factor: fewer bits per weight, several tokens per step, prompts read in chunks, separate GPUs for prompts and tokens, a smaller card, an engine that launches less. A factor says what a lever does to one part of the work, measured under one load. What it brings here depends on how much of the customer's time that part takes, on the batch, on the card, and on whether the model still solves the same tickets afterwards.

So every lever gets the same three questions: which part of a step it shortens, how much of that is left under the customer's load, and what it does to pass^k, to the router and to the judge.

## What the lab can do afterwards

Turn a latency objective into a target for the time per step; separate an engine's overhead from the memory's floor; round a model to INT8, INT4 and FP8, calibrated on the customer's texts, and write the checkpoint a production engine reads; compare reliability before and after against the scatter of sampling; check for which requests a router and a judge stay calibrated; write a speculative decoder that keeps the model's distribution and predict its gain under load; predict a production engine from its single steps; and state the price of a token at a held objective for each card and load.

```mermaid
flowchart LR
    target["target per step<br/>from the tickets"] --> engine["production engine<br/>27 to 2 ms"]
    engine --> bits["fewer bits<br/>INT8, FP8, INT4"]
    engine --> guesses["several tokens per step<br/>speculative decoding"]
    engine --> prompts["prompts<br/>chunks, separate GPUs"]
    bits --> reliability["pass^k, router, judge<br/>against bf16"]
    engine --> simulator["simulator from single steps<br/>checked under load"]
    guesses --> price
    prompts --> simulator
    reliability --> price["price per million tokens<br/>at the objective, per card"]
    simulator --> price
```

## Prerequisites

Chapter 05 (pass^k, paired differences), chapter 10 (the customer's model, Qwen3.5-2B after GRPO), chapter 11 (the router and the judge), chapter 12 (the roofline) and chapter 13 (the load, the objectives and the simulator). No API key and no GPU. Every lesson runs on a CPU from recordings: the plan `ie-bench` on one H100 and one L40S (workflow *Train on GPU*), and the simulations of the peak hour (`scripts/simulate_chapter14.py`). The production engine is vLLM; what the lessons use of it (batching, recorded graphs, a prefix cache, a token budget) exists in other engines as well.

## Lessons

### The step

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 14.1 | [What a Faster Step Is Worth](lessons/01-what-a-faster-step-is-worth.ipynb) | How fast must a step be, and which lever can get there? | 20.4 ms instead of 27.0 keeps the tickets' objective; reading the weights is only 1.1 ms of it, so fewer bits cannot (calculation) |
| 14.2 | [The Same Model in a Production Engine](lessons/02-the-same-model-in-a-production-engine.ipynb) | What does the engine alone bring? | A step of 2.1 ms with the same weights, 13 times faster; the longest ticket takes 1.1 s |
| 14.3 | [An L40S Beside the H100](lessons/03-an-l40s-beside-the-h100.ipynb) | Is the cheaper card cheaper per token? | 2.7 to 3.9 times slower at 2.9 times less money: about equal; the batch matters 36 to 56 times, the card a third |

### Fewer bits

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 14.4 | [Rounding Weights to Eight and Four Bits](lessons/04-rounding-weights-to-eight-and-four-bits.ipynb) | What does rounding lose, and what do groups save? | INT8 almost nothing (KL 0.0009 nats per token); INT4 0.351 with a scale per row, 0.136 with groups of 128 |
| 14.5 | [Rounding to Keep the Output](lessons/05-rounding-to-keep-the-output.ipynb) | Can worse weights make a better model? | Yes: calibrated INT4 diverges by 0.025 instead of 0.136 nats at the same number of bits |
| 14.6 | [Inputs with Outliers](lessons/06-inputs-with-outliers.ipynb) | Which 8-bit format suits the inputs of a layer? | FP8 in 139 of 150 layers, because the largest feature stands out by a median factor of 18 |
| 14.7 | [What Fewer Bits Buy in Time](lessons/07-what-fewer-bits-buy-in-time.ipynb) | How much faster does a step get? | On the H100 not at all; on the L40S INT4 is 1.76 times faster with one sequence and 1.07 times with 256 |

### Reliability

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 14.8 | [Does the Rounded Model Still Do the Work](lessons/08-does-the-rounded-model-still-do-the-work.ipynb) | Do the customer's tasks still pass, eight times in a row? | With FP8 and INT8 the tasks move no more than sampling alone would move them; INT4 writes 65 percent more tokens and hits the step limit in 9 instead of 2 percent of the episodes |
| 14.9 | [Is the Router's Word Still Good](lessons/09-is-the-routers-word-still-good.ipynb) | Do router and judge stay calibrated on the rounded model? | For single tickets yes: 96 to 98 percent of what they let through is right in every format. Of the installer batches the bf16 model solves 64 percent with two tickets, 12 with three and 3 with four, and the judge accepts about 1 percent, in every format |

### Several tokens per step

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 14.10 | [Several Tokens per Step](lessons/10-several-tokens-per-step.ipynb) | How does a guess save a step without changing the text? | Accept with min(1, p/q), redraw from the rest: 3.4 tokens per step with four guesses, the same distribution |
| 14.11 | [Which Draft Guesses Best](lessons/11-which-draft-guesses-best.ipynb) | Copy from the prompt or run a trained draft layer? | Copying: the same 3.3 tokens per step for a third of the price, decoding 2.64 against 1.96 times faster |
| 14.12 | [Speculation on a Busy GPU](lessons/12-speculation-on-a-busy-gpu.ipynb) | What is left of the gain under load? | 2.3 times with one request in flight, 1.5 times with 64: not the guesses fail, the prompts fill the time |

### Prompts and load

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 14.13 | [Reading Prompts in Chunks](lessons/13-reading-prompts-in-chunks.ipynb) | Does a smaller token budget per step help the staff? | No: 512 tokens halve the 99th percentile of the pauses, quadruple the median and break the chat's objective at x64 |
| 14.14 | [The Simulator Against a Production Engine](lessons/14-the-simulator-against-a-production-engine.ipynb) | Do single steps predict an engine somebody else wrote? | Up to its limit: throughput within half a percent, time per token within 18, the first token up to twice too early; past it 30 to 44 percent too optimistic |
| 14.15 | [One GPU Reads, One Writes](lessons/15-one-gpu-reads-one-writes.ipynb) | What do separate GPUs for prompts and tokens bring? | The 99th percentile of the time per token falls to a third at x128, and no objective changes: two ordinary GPUs keep them all (calculation) |

### The price

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 14.16 | [What a Token Costs in Time](lessons/16-what-a-token-costs-in-time.ipynb) | Which card, which format, and from which load is it cheaper than the API? | One L40S with bf16 for the batches, once the model solves them; its night costs 1.55 USD, 0.85 per million reply tokens. At x32 a token costs 0.165 against the API's 0.80; chat and tickets alone would need x93, so they stay on the API |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 14.17 | [Build: The Efficiency Toolkit](lessons/17-build-the-efficiency-toolkit.py) | How are the formats, the drafts and the price built? | `lab.infer` in five commits, accepted against plain decoding and the recorded runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 14.1 | What the tickets gain from a faster first token, and from the same seconds off the steps | [`ex01_first_token.py`](solutions/ex01_first_token.py) |
| 14.2 | What recorded graphs save at a batch of 256 | [`ex02_graphs_at_batch.py`](solutions/ex02_graphs_at_batch.py) |
| 14.3 | At which hourly price the L40S decodes long contexts as cheaply as the H100 | [`ex03_break_even_price.py`](solutions/ex03_break_even_price.py) |
| 14.4 | What finer groups cost in megabytes and bring in divergence | [`ex04_price_of_a_scale.py`](solutions/ex04_price_of_a_scale.py) |
| 14.5 | What calibration gains when the inputs are unrelated | [`ex05_unrelated_inputs.py`](solutions/ex05_unrelated_inputs.py) |
| 14.6 | What one fixed scale for all tokens does to INT8 and FP8 | [`ex06_one_scale_for_all.py`](solutions/ex06_one_scale_for_all.py) |
| 14.7 | How much shorter a step gets if the output layer is rounded too | [`ex07_output_layer.py`](solutions/ex07_output_layer.py) |
| 14.8 | How many tasks it takes to detect a loss of one point, and whether more trials help | [`ex08_tasks_for_a_point.py`](solutions/ex08_tasks_for_a_point.py) |
| 14.9 | Whether the judge needs the features that show a lost model, or only the number of tickets | [`ex09_judge_without_effort.py`](solutions/ex09_judge_without_effort.py) |
| 14.10 | How the count draft's acceptance changes when the model writes greedily | [`ex10_greedy_drafts.py`](solutions/ex10_greedy_drafts.py) |
| 14.11 | At how many guesses the trained layer would be fastest | [`ex11_longer_guesses.py`](solutions/ex11_longer_guesses.py) |
| 14.12 | How much faster a busy run gets if decoding is free | [`ex12_free_decoding.py`](solutions/ex12_free_decoding.py) |
| 14.13 | How many prompt tokens per second each card can read with a given budget | [`ex13_reading_limit.py`](solutions/ex13_reading_limit.py) |
| 14.14 | By how much chapter 13's straight line misses this engine's steps | [`ex14_straight_line.py`](solutions/ex14_straight_line.py) |
| 14.15 | Over which link moving a cache takes as long as one token may | [`ex15_slowest_link.py`](solutions/ex15_slowest_link.py) |
| 14.16 | From which load each card is cheaper over a whole day | [`ex16_whole_day.py`](solutions/ex16_whole_day.py) |

```bash
make exercises CHAPTER=14
```

## Interview exercise (without AI)

A layer has 4,096 inputs and 4,096 outputs. In INT4 with one 16-bit scale per group of 128 weights, how many bytes does it take, and what is that per weight? How much smaller than in bf16 is a model in which a quarter of the weights stay in bf16? In NumPy, quantize a matrix to INT4 with symmetric group scales, dequantize it, and compute the relative error; then put one weight ten times larger than the largest into each row: what happens to the relative error of the other weights with one scale per row, and with groups of 32? A draft's guesses are accepted with probability 0.7 each, given that all before were: how many tokens does a step write with 3 guesses? A step takes 10 ms, one guess costs 1 ms, and every guessed token makes the step 0.2 ms longer: which number of guesses is the fastest, and by how much? The same endpoint fills its GPU, and at a batch of 256 every token in the step costs time, 10 ms plus 0.05 ms per sequence and token: is speculation still worth it? Reference solution: [`solutions/interview_efficiency.py`](solutions/interview_efficiency.py).

## The next question

The tickets' objective is met, and by the engine rather than by the bits: a step fell from 27 to 2 ms with the same weights. One L40S now carries 32 times the customer's load within every objective, and at that load a token costs a fifth of the API's price. The customer is not there. Its model solves 64 percent of the installer batches with two tickets and few with three or four, so a person still takes them (lesson 14.9); once it solves enough, they need 0.19 hours of the card a night. Its chat and its tickets are cheaper on the API, and a card that runs all day would mostly wait. The price per token therefore no longer depends on the engine. It depends on how full the card is, on when it is started and stopped, on what happens when it fails, and on who pays for the hours it waits. Chapter 15 puts the model and its router on a cluster the customer controls and measures the price at an objective that has to hold every day.

## Design doc

[design/14-inference-efficiency.md](../../design/14-inference-efficiency.md): which engine, card, format and settings serve the customer's requests, and why the levers with the largest factors are not among them.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): rounding and speculative decoding are correct, the tickets' objective is met on both cards, FP8 and INT8 lose no measurable pass^k, the judge lets no new failures through, the simulator predicts the engine up to its limit, and the price per million tokens holds at the objective.

```bash
make checkpoint CHAPTER=14
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/infer/quant.py` | rounding with a scale per group, FP8, calibrated rounding (GPTQ), the errors of weights and outputs, packed integers |
| `src/lab/infer/checkpoint.py` | the rounded model as a checkpoint the production engine reads, and the bytes a step reads |
| `src/lab/infer/speculate.py` | speculative decoding: three drafts, the acceptance test, the expected tokens per step |
| `src/lab/infer/production.py` | the driver of the production engine: requests in, chapter 13's traces of requests and steps out |
| `src/lab/infer/steptime.py` | the engine's step time from single steps, and chapter 13's simulator on top of it |
| `src/lab/infer/disagg.py` | two GPUs: one for prompts and one for tokens, or half of the conversations each |
| `src/lab/infer/costs.py` | the price per million tokens, the load at which a card meets the API, the time for the night's batches |
| `src/lab/infer/gpu.py`, `examples.py` | the GPU plan `ie-bench`, and the recordings the lessons read |
| `scripts/inference_gpu.py` | the plan `ie-bench`, started by the workflow *Train on GPU* (`docs/gpu-providers.md`) |
| `scripts/simulate_chapter14.py` | the simulated loads, the split and the pair |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Frantar et al.: GPTQ](https://arxiv.org/abs/2210.17323): the calibrated rounding of lesson 14.5
- [Lin et al.: AWQ](https://arxiv.org/abs/2306.00978) and [Xiao et al.: SmoothQuant](https://arxiv.org/abs/2211.10438): scaling the inputs instead, the other answer to the outliers of lesson 14.6
- [Micikevicius et al.: FP8 formats for deep learning](https://arxiv.org/abs/2209.05433): the 8-bit format with an exponent
- [Leviathan et al.: Fast inference from transformers via speculative decoding](https://arxiv.org/abs/2211.17192) and [Chen et al.: Accelerating large language model decoding with speculative sampling](https://arxiv.org/abs/2302.01318): the acceptance test of lesson 14.10
- [Gloeckle et al.: Better and faster large language models via multi-token prediction](https://arxiv.org/abs/2404.19737): the trained draft layer of lesson 14.11
- [Agrawal et al.: Sarathi-Serve](https://arxiv.org/abs/2403.02310), [Zhong et al.: DistServe](https://arxiv.org/abs/2401.09670) and [Patel et al.: Splitwise](https://arxiv.org/abs/2311.18677): prompts in chunks and on separate GPUs, at loads where they pay
- [Kwon et al.: Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180): the engine measured here
