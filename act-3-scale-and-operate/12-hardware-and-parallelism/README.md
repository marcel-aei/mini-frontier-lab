# Chapter 12 · Hardware and Parallelism

**Act III · Scale and Operate** · 17 lessons, 1 build session, 17 exercises, 1 checkpoint · branch `stage/12-hardware-and-parallelism`

## The customer's problem

Chapter 10's model takes the customer's tickets, and chapter 11 found that it costs about 18 times as much per request as the API. The customer's suite grows every week, and each retraining runs again on rented GPUs: 5.4 hours on one H100 for 24.40 USD today, more every week. Before the customer signs up for serving its own model or for a bigger one, the lab has to say which accelerator the model needs, where the hours of a retraining go, what a token of the model can cost at best and what it costs as the code runs today, and when a model needs more than one GPU.

## The problem

A GPU is two numbers, arithmetic per second and bytes per second, and a kernel is limited by whichever it runs out of first: the roofline. Measured on an H100, the numbers are close to the datasheet, but whole steps of the customer's model are far from them, because time goes to launching small kernels, to formats the fast units do not support, and to bytes that a fused kernel would not move. A profile shows which; fusion, tiled attention and lower precision are the levers, each measured against what it costs in quality.

More than one GPU adds communication: the collectives that data parallelism, sharded optimizer states and split layers need, each with a cost the bandwidth between GPUs sets. And a run on rented machines must survive losing one: checkpoints at an interval chosen from the cost of saving and the rate of preemption, and a monitor that sees a run going wrong.

## What the lab can do afterwards

Read a datasheet for the number that decides; measure a GPU's roofline and place every kernel on it; profile a step and say where its time goes; write a fused kernel in Triton and an attention in tiles; train in fp8 and compare it with the seed's noise; plan a training step's memory for full fine-tuning, LoRA and the ZeRO stages; write ring collectives, data parallelism and a sharded optimizer from scratch and check them against one process; decide when a model has to be split; choose a checkpoint interval; watch a run; and price a token of the own model against the API.

```mermaid
flowchart LR
    retrain["one retraining<br/>chapter 10"] --> hours["where the hours go<br/>88 percent sampling"]
    sheet["datasheet"] --> roof["roofline<br/>measured on an H100"]
    roof --> decode["decode step<br/>launch-bound"]
    roof --> step["training step<br/>profile and MFU"]
    step --> kernels["fusion, tiled attention, fp8"]
    step --> plan["memory planner<br/>LoRA, full, ZeRO"]
    plan --> multi["collectives, DDP, ZeRO-3<br/>8 H100"]
    multi --> split["when to split a model"]
    multi --> ops["checkpoints and monitoring"]
    decode --> cost["cost per token<br/>against the API"]
```

## Prerequisites

Chapter 07 (the transformer), chapter 09 (pretraining, its main run on 8 H100 and its logs), chapter 10 (the customer's model and its retraining). No API key and no GPU. Every lesson runs on a CPU: the fp8 runs are CPU runs that `scripts/train_chapter12.py` repeats, and the GPU measurements were made with the workflow *Train on GPU* (plans `hw-bench` on one H100 and `hw-multi` on eight).

## Lessons

### Where the time goes

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 12.1 | [Where the Hours of a Retraining Go](lessons/01-where-the-hours-of-a-retraining-go.ipynb) | What does a retraining of chapter 10's model spend its 5.4 hours on? | 88 percent of GRPO is sampling episodes; halving the update would save 5 percent, halving sampling 39 |
| 12.2 | [The Datasheet: Which Number Decides](lessons/02-the-datasheet-which-number-decides.ipynb) | Which number of a datasheet decides what a token of the customer's model costs? | Bandwidth per dollar; the H100 leads, with a floor of 0.035 USD per million tokens (a calculation) |
| 12.3 | [The Roofline, Measured on an H100](lessons/03-the-roofline-measured-on-an-h100.ipynb) | How much of its datasheet does an H100 deliver? | 90 percent of the bandwidth, 79 percent of the bf16 FLOPs; a product with a small batch takes the same time up to batch 128 |
| 12.4 | [Why Sampling Takes Most of the Hours](lessons/04-why-sampling-takes-most-of-the-hours.ipynb) | Why is decoding the customer's model so slow? | A step takes 31 ms at every batch from 1 to 256, 26 times the bound: the GPU is busy 16 percent of the time, launching 1,583 kernels |
| 12.5 | [Where a Training Step's Time Goes](lessons/05-where-a-training-steps-time-goes.ipynb) | What does a profile say a training step spends its time on? | Without TF32, Muon's fp32 products are half the step; TF32 and compile take the MFU from 13 to 32 percent |

### Kernels and precision

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 12.6 | [Fusion: One Kernel Instead of Five](lessons/06-fusion-one-kernel-instead-of-five.ipynb) | How much does fusing a normalization into one kernel save? | 9.7 times at 65,536 rows, as the bytes predict; `torch.compile` gets within 4 to 9 percent |
| 12.7 | [The Online Softmax](lessons/07-the-online-softmax.ipynb) | Can attention be computed in blocks without the full score matrix? | Yes, exactly: the difference is rounding, and memory stays one block at every length |
| 12.8 | [FlashAttention: What the Tiles Save](lessons/08-flashattention-what-the-tiles-save.ipynb) | How much faster is attention in tiles on an H100? | 27 times at 4,096 tokens, with 7.4 times fewer bytes; PyTorch's kernel is another 1.5 to 1.7 times faster |
| 12.9 | [fp8 Training against Seed Noise](lessons/09-fp8-training-against-seed-noise.ipynb) | Does training in fp8 cost quality? | With scales, 1.5 to 5 times less than a change of seed; without, 0.63 bits per byte |

### Memory and many GPUs

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 12.10 | [The Memory of a Fine-Tuning Step](lessons/10-the-memory-of-a-fine-tuning-step.ipynb) | Does full fine-tuning of the customer's model fit on one H100, and can a plan say so in advance? | Yes, 38 to 45 GB; the plan matches LoRA to 0.5 percent and is 11 to 16 percent low for full fine-tuning |
| 12.11 | [Collectives on Eight GPUs](lessons/11-collectives-on-eight-gpus.ipynb) | How fast do eight H100 exchange a tensor? | 343 to 473 GB/s bus bandwidth for large messages, a fixed 30 to 40 microseconds per call for small ones; the own ring is 3.5 times slower |
| 12.12 | [Data Parallelism from Scratch](lessons/12-data-parallelism-from-scratch.ipynb) | How much of eight GPUs does data-parallel training keep? | 92 to 93 percent on chapter 09's model, with the own fifty lines as with PyTorch's DDP |
| 12.13 | [Sharding the Optimizer State](lessons/13-sharding-the-optimizer-state.ipynb) | How much memory per GPU does ZeRO-3 save? | The states fall from 14.5 to 1.8 GiB, the step's peak only from 41 to 29 GiB, because the activations stay |
| 12.14 | [When a Model Has to Be Split](lessons/14-when-a-model-has-to-be-split.ipynb) | Does the customer's model need tensor or pipeline parallelism? | No: it fits on one H100; splitting it would cost 6 to 43 percent in traffic or idle time (a calculation) |

### Operating runs and their cost

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 12.15 | [How Often to Save a Checkpoint](lessons/15-how-often-to-save-a-checkpoint.ipynb) | Was saving every ten minutes right for chapter 09's run? | Only if preemptions came about hourly; the saves cost 7.4 percent of a run that was never preempted |
| 12.16 | [Watching a Run](lessons/16-watching-a-run.ipynb) | What would a monitor have seen in chapter 09's main run? | Eight slow steps (the saves) and three loss spikes that recovered; a run that is bad from the start goes unnoticed |
| 12.17 | [What a Token of Our Own Model Costs](lessons/17-what-a-token-of-our-own-model-costs.ipynb) | When is a token of the own model cheaper than the API's? | At batch 256 and a GPU busy more than 31 percent of the hours; at chapter 10's batch of 8, never |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 12.18 | [Build: The Hardware Toolkit](lessons/18-build-the-hardware-toolkit.py) | How is the hardware toolkit built? | `lab.hardware` in six commits, accepted against the recorded runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 12.1 | What the retraining costs in week 8, from scratch and continued | [`ex01_weekly_cost.py`](solutions/ex01_weekly_cost.py) |
| 12.2 | Whether a decode step of the customer's model ever becomes compute-bound | [`ex02_intensity_ceiling.py`](solutions/ex02_intensity_ceiling.py) |
| 12.3 | Where the skinny product leaves the memory roof | [`ex03_measured_ridge.py`](solutions/ex03_measured_ridge.py) |
| 12.4 | How fast decode would be if launching kernels cost nothing | [`ex04_free_launches.py`](solutions/ex04_free_launches.py) |
| 12.5 | What MFU the SFT step would reach if the GPU never waited | [`ex05_sft_without_waiting.py`](solutions/ex05_sft_without_waiting.py) |
| 12.6 | How much of a small fused kernel's time is a fixed cost | [`ex06_launch_cost.py`](solutions/ex06_launch_cost.py) |
| 12.7 | What goes wrong without the rescaling | [`ex07_no_rescaling.py`](solutions/ex07_no_rescaling.py) |
| 12.8 | How fast naive attention would be at the memory roof | [`ex08_naive_at_the_memory_roof.py`](solutions/ex08_naive_at_the_memory_roof.py) |
| 12.9 | How many gradient entries vanish in e5m2 | [`ex09_gradient_underflow.py`](solutions/ex09_gradient_underflow.py) |
| 12.10 | Where the peak of a full fine-tuning step is | [`ex10_where_the_peak_is.py`](solutions/ex10_where_the_peak_is.py) |
| 12.11 | From which message size on an all-reduce pays more for bytes than for latency | [`ex11_bucket_size.py`](solutions/ex11_bucket_size.py) |
| 12.12 | How much of the cost of data parallelism the gradient exchange explains | [`ex12_exposed_exchange.py`](solutions/ex12_exposed_exchange.py) |
| 12.13 | How deep the model can grow before a step no longer fits, with and without ZeRO-3 | [`ex13_largest_model.py`](solutions/ex13_largest_model.py) |
| 12.14 | From what size on ZeRO-3 on 8 H100 is not enough | [`ex14_when_zero_is_not_enough.py`](solutions/ex14_when_zero_is_not_enough.py) |
| 12.15 | How rare preemptions must be for a preemptible machine to pay, at three prices | [`ex15_spot_or_on_demand.py`](solutions/ex15_spot_or_on_demand.py) |
| 12.16 | A rule that compares the loss with a reference run | [`ex16_reference_rule.py`](solutions/ex16_reference_rule.py) |
| 12.17 | What a month of batch requests costs on a rented H100 | [`ex17_monthly_load.py`](solutions/ex17_monthly_load.py) |

```bash
make exercises CHAPTER=12
```

## Interview exercise (without AI)

An H100 does 989 dense bf16 TFLOP/s and reads 3.35 TB/s: for a bf16 product $(m \times 4096) \cdot (4096 \times 4096)$ at $m$ = 1, 64 and 4,096, how many FLOPs per byte, and which are limited by memory? What is the upper bound on tokens per second for a 7-billion-parameter model decoding in bf16 at batch 1, and at batch 32 with a small cache? Write a ring all-reduce in NumPy with one chunk sent to the right neighbour per round; how many numbers does each worker send? Full fine-tuning with AdamW in mixed precision keeps 18 bytes per parameter: for 7 billion parameters on 8 GPUs, how many GB per GPU without ZeRO and with stages 1, 2 and 3? A checkpoint takes 60 seconds and preemptions come every 6 hours: how often do you save, and what share of the time is lost? Reference solution: [`solutions/interview_hardware.py`](solutions/interview_hardware.py).

## The next question

The hardware does not make the customer's model expensive: a decode step on an H100 takes 26 times its bound because the code launches kernels one by one and decodes eight episodes where hundreds would cost the same, and an agent's turn sends the whole conversation through the model again. A token of the own model is cheaper than the API's only with a large batch kept full and a GPU that is busy. Both are the work of a serving engine: continuous batching, a cache that pages and shares prompts, and a scheduler that keeps the batch full under the customer's latency targets. Chapter 13 builds one from scratch.

## Design doc

[design/12-hardware-and-parallelism.md](../../design/12-hardware-and-parallelism.md): which accelerator the customer's model needs, what a retraining and a token cost, and when the lab needs more than one GPU.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): tiled attention is exact, the memory planner counts what autograd saves, the parallel code computes what one process computes, the roofline is a bound that every measurement on the H100 stays behind, fp8 costs less than the seed, the monitor and the checkpoint interval read chapter 09's run correctly, and the profiles say where the time goes.

```bash
make checkpoint CHAPTER=12
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/hardware/specs.py` | accelerators from their datasheets, with prices from `lab.core.cost` |
| `src/lab/hardware/roofline.py` | the bound of a kernel and of a decode step, the largest batch that fits, the floor of a token's cost |
| `src/lab/hardware/budget.py` | what one retraining of chapter 10 costs, per week as the suite grows |
| `src/lab/hardware/bench.py`, `kernels.py` | timed copies and products, the fused normalization in Triton |
| `src/lab/hardware/flash.py` | the online softmax, tiled attention, and the bytes each attention moves |
| `src/lab/hardware/fp8.py` | fp8 linear layers with and without a scale per tensor |
| `src/lab/hardware/memory.py` | the planner of a training step's memory, LoRA, full fine-tuning and ZeRO |
| `src/lab/hardware/collectives.py` | ring reduce-scatter, all-gather and all-reduce, and their cost model |
| `src/lab/hardware/parallel.py`, `tensor.py` | data parallelism with buckets and overlap, ZeRO-3, a tensor-parallel MLP, the pipeline's bubble |
| `src/lab/hardware/checks.py` | the parallel code against one process, on CPU processes |
| `src/lab/hardware/spot.py`, `monitor.py` | the checkpoint interval, preemptible or on demand, the monitor's rules and the MFU |
| `src/lab/hardware/gpu.py`, `examples.py` | the GPU plans and the measurements of the lessons |
| `scripts/hardware_gpu.py` | the plans `hw-bench` and `hw-multi`, started by the workflow *Train on GPU* (`docs/gpu-providers.md`) |
| `scripts/train_chapter12.py` | trains the recorded fp8 runs again |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Williams et al.: Roofline: an insightful visual performance model](https://doi.org/10.1145/1498765.1498785) and [He: Making deep learning go brrrr from first principles](https://horace.io/brrr_intro.html): the roofline and the three regimes of a step
- [Dao et al.: FlashAttention](https://arxiv.org/abs/2205.14135), [Dao: FlashAttention-2](https://arxiv.org/abs/2307.08691) and [Milakov and Gimelshein: Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867): tiled attention and the online softmax
- [Tillet et al.: Triton](https://doi.org/10.1145/3315508.3329973): the kernel language of lesson 12.6
- [Micikevicius et al.: FP8 formats for deep learning](https://arxiv.org/abs/2209.05433) and [Peng et al.: FP8-LM](https://arxiv.org/abs/2310.18313): fp8 training and its scales
- [Rajbhandari et al.: ZeRO](https://arxiv.org/abs/1910.02054), [Zhao et al.: PyTorch FSDP](https://arxiv.org/abs/2304.11277) and [Li et al.: PyTorch distributed](https://arxiv.org/abs/2006.15704): sharded states and data parallelism with buckets
- [Shoeybi et al.: Megatron-LM](https://arxiv.org/abs/1909.08053), [Huang et al.: GPipe](https://arxiv.org/abs/1811.06965) and [Narayanan et al.: Efficient large-scale language model training on GPU clusters](https://arxiv.org/abs/2104.04473): tensor and pipeline parallelism
- [Young: A first order approximation to the optimum checkpoint interval](https://doi.org/10.1145/361147.361115) and [Daly: A higher order estimate of the optimum checkpoint interval](https://doi.org/10.1016/j.future.2004.11.016): the checkpoint interval
- [Kwon et al.: Efficient memory management for large language model serving with PagedAttention](https://arxiv.org/abs/2309.06180): where chapter 13 starts
