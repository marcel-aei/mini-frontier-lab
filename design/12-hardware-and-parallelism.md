# Design Doc 12 · Which Hardware the Customer's Model Needs, and What Its Hours Buy

**Chapter:** [12 Hardware and Parallelism](../act-3-scale-and-operate/12-hardware-and-parallelism/) · **As of:** 2026-12-21 · **Customer:** the model of chapter 10 is retrained every week as the suite grows and is to serve requests; which accelerator does it need, where do its GPU hours go, what can a token cost, and when does the lab need more than one GPU?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The GPU measurements are recorded runs on one H100 SXM (Nebius, plan `hw-bench`) and eight H100 in one machine (plan `hw-multi`); the fp8 runs are CPU runs of chapter 09's model against its three seeds. Timings are medians of repeated runs on one machine and carry no interval; they say what this machine did, not what every H100 does.

## 1. Problem and requirements

- **Functional:** a lower bound on the time and cost of every step that matters to the customer (a retraining, a decode step, a token) from the datasheet; a measurement of how far the code is from it and why; a memory plan for fine-tuning the customer's model before a machine is rented; parallel training code checked against one process; a checkpoint interval and a monitor for runs on rented machines.
- **Non-functional:** every lever (a format, a kernel, a setting) is measured against what it costs in quality, against the noise of the seed where the effect is small; prices only from `lab.core.cost`; no claim about a GPU the lab has not measured is presented as a measurement.
- **Out of scope:** serving with continuous batching and a paged cache (chapter 13), quantization for inference and speculative decoding (chapter 14), the customer's cluster (chapter 15). TPUs are priced and placed on the roofline, not measured.

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| One retraining today | SFT 1,926 s and GRPO 17,596 s on one H100 at 4.50 USD per hour (chapter 10's runs) | 19,522 s x 4.50 / 3,600 | 24.40 USD (calculation from measured hours) |
| Retraining in week 8 | from scratch, GRPO seconds per task as recorded, 96 new tasks a week | lesson 12.1 | 94.79 USD from scratch, 8.80 USD per week continued (calculation) |
| Decode bound of the customer's model at batch 1 | 3.76 GB of bf16 weights at 3.35 TB/s | 3.76 / 3,350 | 1.14 ms per step (calculation) |
| Decode intensity ceiling | Qwen3.5-2B, its cache and DeltaNet state | lesson 12.2 | 95, 44 and 12 FLOPs per byte at contexts 0, 4,096 and 32,768, below the H100's ridge of 295: never compute-bound (calculation) |
| Floor of a token's cost | the largest batch that fits at context 2,048 (1,518), H100 at 4.50 USD per hour, fully busy | price over the roofline's tokens per second | 0.025 USD per million generated tokens (calculation) |
| Full fine-tuning's states | AdamW, mixed precision, 18 bytes per parameter, 1.88 billion | 18 x 1.88 | 34 GB before the first token (calculation) |
| Tensor parallelism of the customer's model | 393 KB of all-reduce per token, 40 percent MFU | lesson 12.14 | 6, 18 and 43 percent of the arithmetic time at 2, 4 and 8 H100 (calculation) |
| Checkpoint interval of chapter 09's run | 56 s per save, preemption every 4 hours | Young and Daly | 1,270 s instead of 600 (calculation) |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| L4 | 24 GB, 300 GB/s, cheap per hour | 0.087 USD per million tokens at the floor (calculation) | the customer's model and a batch barely fit; full fine-tuning does not |
| A100 80 GB | the previous generation | 0.071 at the floor | no fp8 units |
| H100 80 GB | the most bandwidth per dollar of the priced accelerators | 0.025 to 0.035 at the floor | idle hours are paid too |
| TPU v5e, v6e | Google's accelerators, priced by the chip | 0.061 and 0.051 at the floor | not measured; a second software stack |
| Faster kernels first | TF32, `torch.compile`, fusion, tiled attention, before more hardware | engineering time | none for quality, measured |
| fp8 training | e4m3 forward, e5m2 gradients, a scale per tensor | half the bytes, twice the FLOPs on H100 | quality, measured against seeds |
| Data parallelism with ZeRO | the states sharded over the GPUs | communication | none for a model that fits on one GPU |
| Tensor or pipeline parallelism | the layers split over GPUs | 6 to 43 percent in traffic or idle time | not needed for a model that fits |

## 4. Decision

One H100 per run, on demand at Nebius, for training and for the measurements; the customer's model is fine-tuned on one GPU, with LoRA where its quality suffices and fully where it does not, since both fit. Before any hardware is added, the code is brought to the roofline: TF32 and `torch.compile` for training (13 to 32 percent MFU on chapter 09's step), batching for decode, where the step is launch-bound and a batch of 256 costs what a batch of 8 does. fp8 is allowed for training the lab's own models, with a scale per tensor, because its cost stayed below a change of seed; that evidence is a small model on a CPU with emulated rounding, so a GPU run at a larger size has to confirm it before the decision holds there. Data parallelism with sharded states is the tool when one GPU is too slow, never tensor or pipeline parallelism for a model that fits; on eight H100 it kept 93 percent of linear scaling (lesson 12.12). Checkpoints are saved at Young and Daly's interval for the provider's measured preemption rate, and every run is watched by rules on its own log.

```mermaid
flowchart LR
    q["a GPU question"] --> bound["roofline bound<br/>from the datasheet"]
    bound --> measure["measure on one H100"]
    measure --> gap{"far from<br/>the bound?"}
    gap -- yes --> profile["profile:<br/>waiting, format, bytes"]
    profile --> lever["setting, fusion, batch"]
    lever --> measure
    gap -- no --> fits{"fits on<br/>one GPU?"}
    fits -- yes --> one["one GPU,<br/>data parallel when too slow"]
    fits -- no --> zero["ZeRO-3<br/>then split layers"]
```

**The bound** comes first, because it says what no code can beat and how much a lever can win at most. **The measurement** places the code against it. **The profile** says where the gap is: the GPU waiting for the Python process, fp32 work on the slow path, or bytes a fused kernel would not move. **The memory plan** decides whether one GPU is enough before a machine is rented.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Copy bandwidth, H100 | 8 GB copy, repeated | 3.01 TB/s, 90 percent of the datasheet | lesson 12.3 |
| Best bf16 and fp8 matrix product, H100 | square products up to 16,384 | 785 TFLOP/s (79 percent), fp8 1,432 (72 percent); measured ridge 261 FLOPs per byte | lesson 12.3 |
| Decode step of Qwen3.5-2B | batches 1 to 256, contexts 512 and 2,048 | 30 to 32 ms at every batch, 26 times the bound at batch 1, 5.3 times at 256 | lesson 12.4 |
| Decode profile | batch 32, context 2,048, 8 steps | GPU busy 16 percent; 1,583 kernel launches per step | lesson 12.4 |
| Replayed GRPO group | 8 episodes, one task | 43,881 prompt and 2,002 generated tokens in 14.3 s, 7 of 8 passed | lesson 12.17 |
| Training step of chapter 09's model | 3 settings, 32,768 tokens | fp32 0.83 s (13 percent MFU), TF32 0.55 s (20), TF32 and compile 0.33 s (32); Muon's fp32 products 0.39 s without TF32 | lesson 12.5 |
| SFT step of chapter 10 | 3 steps of 16 episodes | 5.25 s, 8 percent MFU, GPU busy 34 percent, 161,977 launches | lesson 12.5 |
| Fused RMSNorm in Triton | 65,536 x 2,048 | 9.7 times faster than eager, 88 percent of copy bandwidth; `torch.compile` 4 to 9 percent slower | lesson 12.6 |
| Tiled against naive attention | lengths 512 to 16,384 | 27 times faster at 4,096 with 7.4 times fewer bytes; PyTorch's kernel another 1.5 to 1.7 times | lesson 12.8 |
| fp8 with scales against full precision | 3 seeds, paired on chapter 09's validation text | +0.0017, +0.0018, +0.0022 bits per byte; seeds differ by 0.0034 to 0.0093 | lesson 12.9 |
| fp8 without scales | 1 seed | +0.63 bits per byte (0.615 to 0.644), 1.6 percent of block weights rounded to zero | lesson 12.9 |
| Peak memory, fine-tuning Qwen3.5-2B | 9 cases | LoRA 7.1 to 28.6 GB, plan within 0.5 percent; full fine-tuning 37.6 to 44.9 GB, plan 11 to 16 percent low | lesson 12.10 |
| All-reduce on 8 H100 with NVLink | 2, 4 and 8 GPUs, 1 KB to 2 GB | 343, 361 and 473 GB/s bus bandwidth at 2 GB; 31 to 42 microseconds per call for small messages, nearly independent of the GPUs; the own ring 3.5 times slower at 1 GB | lesson 12.11 |
| Data-parallel training of chapter 09's model | 1 to 8 GPUs, 10 steps each | 92 to 93 percent scaling efficiency on 8 GPUs (552,000 tokens per second); own code as fast as PyTorch's DDP; overlap changes the step by about 1 ms | lesson 12.12 |
| ZeRO-3 on 8 H100, d26 with AdamW | 5 steps each | states 14.5 to 1.8 GiB per GPU; step peak 41.0 to 28.7 GiB, both about 10 percent above the plan; 0.242 against 0.249 s per step | lesson 12.13 |
| Checkpoint saves of chapter 09's main run | 8 saves | 56 s each, 7.4 percent of the run | lesson 12.15 |
| Monitor on chapter 09's main run | 8,316 steps | 8 slow steps (the saves), 3 loss spikes that recovered; 34 percent MFU on 8 H100 in a typical step, 31 over the whole run with saves and evaluations | lesson 12.16 |

What would have changed the decision: a decode step at its bound would have made a larger GPU the lever instead of batching; fp8's paired differences above the seeds' would have kept training in bf16; a full fine-tuning step above 80 GB would have made ZeRO-3 on several GPUs necessary for the customer's model.

## 6. Cost and operations

A retraining costs 24.40 USD today and grows with the suite; 88 percent of its GRPO time is sampling, which runs at a batch of 8 where 32 would take the same step time, so the first saving is in the sampler, not the GPU (lesson 12.4, a calculation: about a quarter of the sampling time). A generated token of the customer's model costs 4.86 USD per million at chapter 10's batch and 0.16 at batch 256 on an H100 that is busy every hour, against 0.50 for Haiku's output; per agent episode the replayed group cost 3.3 times Haiku's list price, because an episode reads 22 prompt tokens per generated one. Serving is cheaper than the API only with a full batch, a cache that does not recompute prompts and a GPU busy most of its hours: the requirements of chapter 13. Work that can wait runs as a job on a rented GPU, not on a server that idles.

The eight-GPU run showed a leak in the lab's own code: the gradient hooks of `DataParallel` and `Sharded` live in autograd, where the garbage collector cannot see that they keep the wrapper and its model alive, so every finished measurement left its model and gradients on the GPU (21 and 29 GiB before the two ZeRO cases). Both wrappers now have `close()`, which removes the hooks; lesson 12.13 reports each step's peak minus what the GPU held before, which is exact because the leftover tensors stayed allocated.

Operations: every run saves at Young and Daly's interval for the provider's preemption rate (measured from preemption notices, not assumed), and its log is watched for non-finite and spiking losses, gradient-norm spikes and slow steps; a run that is worse from the start is caught only against a reference run, which the monitor does not have.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Settings and batching before more GPUs | a second GPU | the step is launch-bound and fp32-bound; a second GPU would wait as much |
| H100 | A100, L4 or a TPU | the most bandwidth per dollar of the accelerators lesson 12.2 compares, and rentable in the EU by the hour |
| fp8 for the lab's own training | bf16 everywhere | its cost is below the seed's noise with scales |
| LoRA by default, full fine-tuning allowed | LoRA only | both fit on one H100 (lesson 12.10) |
| Data parallelism with ZeRO | tensor or pipeline parallelism | the customer's model fits on one GPU |
| Checkpoint interval from the preemption rate | a fixed ten minutes | ten minutes is right only at a preemption about every hour |

Open: the overlap of the gradient exchange could not be shown on NVLink, where the exchange is 4 percent of the step; between machines it would matter, and the lab has not measured a run across machines. The eight-GPU run used a preemptible machine, because no regular one was free on three attempts. The decode step was measured with Hugging Face's eager code; how close a serving engine with CUDA graphs and continuous batching comes to the bound is chapter 13's measurement. fp8 was measured on a small model on a CPU with emulated rounding; whether its quality holds at the customer's model's size, and what it saves in time there, was not measured. The planner is a lower bound for full fine-tuning; its missing moments (the optimizer step's temporaries, the backward pass's peak) are described, not yet modelled. The preemption rate of preemptible capacity was not measured.
