# Design Doc 09 · Pretraining the Lab's Own Model

**Chapter:** [09 Pretraining](../act-2-a-model-of-our-own/09-pretraining/) · **As of:** 2026-12-13 · **Customer:** how much model does the customer get for how much money, which architecture is cheap to serve, and can the model read the long conversations of its support team?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The measurements are the chapter's own: 55 training runs on a CPU of a GPT with four blocks of width 128 and a vocabulary of 4,096 tokens, on FineWeb-Edu text with 5 percent of chapter 08's domain text, each scored on the same 256 held-out windows; the CORE scores of GPT-2 and of four of these models; and, on rented GPUs, the smoke test, the sweep and the main run of lessons 09.14 to 09.18.

## 1. Problem and requirements

- **Functional:** a base model trained on the data of chapter 08, with an optimizer, a schedule and a size chosen from measurements on the lab's own setup; an architecture chosen with its serving cost in view (parameters, cache per token); a context long enough for the support conversations; the chapter's number, CORE per dollar of training, next to nanochat's.
- **Non-functional:** every comparison at equal compute, on the same evaluation windows, with a paired interval and the noise of another seed next to it; every GPU run with a budget limit, an abort guard, a prior smoke test and a cost estimate approved by the owner of the project before it starts; the CPU runs reproducible from the recordings.
- **Out of scope:** instruction tuning and reinforcement learning (chapter 10), serving (chapter 13), quantization (chapter 14), multi-node training (not part of the course).

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Compute of a CPU run | 1.33 M scaling parameters, 4.1 M tokens, 6 FLOPs per parameter and token plus attention | `lab.pretrain.scaling.flops_per_token` x tokens | 3.9e13 FLOPs per run (calculation) |
| All CPU runs | 55 runs | sum of the plan | about 2e15 FLOPs, a few hours on four cores (calculation) |
| Worst case of all GPU plans | prep 2 h at 0.15 USD, smoke 1.5 h at 0.54, sweep 0.75 h at 67.50, main 2.5 h at 67.50 (Spot, europe-west4) | hours x price per plan | 0.30 + 0.81 + 50.62 + 168.75 = 220.48 USD, below the budget of 230 (calculation; a test holds it) |
| Worst case on Nebius, where the GPU runs went | prep on GCP as above; smoke 1.5 h at 4.50 USD (one H100), sweep 0.75 h and main 2.5 h at 36.00 (eight H100, on demand) | hours x price per plan | 0.30 + 6.75 + 27.00 + 90.00 = 124.05 USD (calculation; a test holds it) |
| nanochat's entry at the lab's price | 2.76 h on eight H100, CORE 0.2602 (leaderboard entry 3, the last one on FineWeb-Edu; later entries train on a ClimbMix-based mixture) | 2.76 x 67.50 | 186.30 USD, 0.00140 CORE per USD (calculation) |
| Cache per token and layer, width 128, 16-bit | 4 heads of 32 (full), 1 key-value head (GQA), latent 32 + rotary key 16 (MLA) | 2 x heads x 32 x 2 bytes; latent + key | 512 / 128 / 96 bytes per token and layer (calculation) |
| Seed noise in bits per token | 0.009 bits per byte, 3.4 bytes per token | 0.009 x 3.4 | lessons 09.2, 09.7 |
| Pretraining an open-weight candidate again | Qwen3-4B, the predecessor of the Qwen3.5 candidates and the one whose report states its tokens: 4e9 parameters, 36e12 tokens (technical report, arXiv 2505.09388), eight H100 at 989 TFLOP/s and 40 percent utilization, 67.50 USD per machine hour | 6 N D; FLOPs / (8 x 989e12 x 0.4) | 8.6e23 FLOPs, about 76,000 machine hours, about 5.1 million USD (6.6 million at the main run's measured 31 percent), some sixty thousand times the main run's 1.4e19 FLOPs (calculation, `lab.pretrain.gpu.pretraining_cost`, lesson 09.19) |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| AdamW | per-entry step scaled by the second moment | none | needs more steps for the same loss |
| Muon on the block matrices | the orthogonalized momentum as the step, five Newton-Schulz iterations | three small matrix products per Newton-Schulz step, fifteen per matrix and training step | a new optimizer with its own learning rate |
| Cosine schedule | decays over the whole run | one run per length | the length must be fixed in advance |
| Warmup-stable-decay | constant rate, decay over the last 20 percent | branches give several lengths from one run | the decay phase has to be long enough |
| Dense model | one MLP per block | baseline | none |
| Mixture of experts, 8 of half width, 2 per token | a router with a balancing bias | twice the parameters at the same FLOPs; gathering tokens per expert | dead experts without balancing |
| GQA, 1 key-value head | four queries share keys and values | a quarter of the cache | quality |
| MLA, latent 32 | keys and values from a cached latent, absorption | under a fifth of the cache | quality at this size |
| Pretraining at the long context | every step on long windows | attention cost grows with the window | most of what a model learns is local |
| Mid-training at the long context | short continuation on long windows: positions as they are, interpolated, or a raised RoPE base | a small fraction of pretraining | the remedy may hold only to the length it was set for |

## 4. Decision

Muon on the block matrices with AdamW on embeddings, unembedding and norms, at the learning rate a sweep finds for each; QK-norm and a logit cap of 15; a warmup-stable-decay schedule, so that one run gives several lengths. The dense model with full attention is the main run's architecture, because the main run is compared with nanochat's dense model and its result is the chapter's number; the mixture of experts is the first change to try at scale, because it is the one ablation that gained at equal compute: in each of three seeds, with a mean gain of 0.022 whose interval over the seeds (0.007 to 0.036) excludes zero. GQA is the serving choice when the cache matters, because the lab could not measure a cost; MLA at this latent size is not, because it cost eight seed noises. The context is extended in mid-training, measured by the loss at each position, and recall is measured where the model can copy. The size and number of tokens of the main run come from the GPU sweep, the tokens per parameter at its largest bracketed minimum checked against its IsoFLOP fit, not from the CPU fit, which spans three budgets five to six orders of magnitude below the main run. For the customer, the lab does not pretrain: pretraining an open-weight candidate of 4 billion parameters again would cost about 5.1 million USD at the lab's price (§2), so chapter 10 post-trains an open-weight model on the customer's environment and runs the same pipeline first on the lab's own model, whose data and training are known.

```mermaid
flowchart LR
    data["data of chapter 08"] --> cpu["55 CPU runs<br/>same windows, two or three seeds"]
    cpu --> opt["optimizer, schedule,<br/>stability"]
    cpu --> arch["architecture<br/>at equal compute"]
    cpu --> ctx["mid-training<br/>loss by position"]
    smoke["GPU smoke test<br/>guard, resume"] --> sweep["GPU sweep<br/>IsoFLOP fit"]
    opt --> main
    arch --> main
    sweep --> main["main run<br/>8 x H100, guard"]
    main --> act["CORE per dollar<br/>against nanochat"]
```

The CPU runs decide everything that can be decided at small scale with an interval: the optimizer and its rate, the schedule, stability, and the sign of each architecture change. The GPU smoke test checks that the code path survives a resume and stops on the guard before money is spent on the sweep. The sweep measures throughput and the IsoFLOP valleys on the GPU, at budgets close enough to the main run to size it. The main run spends the rest of the budget and records CORE, the customer's loss and its facts, and recall.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Newton-Schulz on the base model's gradient | one MLP matrix, 128 x 512 | effective rank 62 of 128 for the gradient, 94 for AdamW's first step, 124 for Muon's; Muon's smallest singular value 0.60 of the largest | lesson 09.1 |
| Learning-rate sweep, 1,000 steps | 7 Muon and 5 AdamW rates, 256 windows | best Muon 0.005 (1.980 bits per byte, 0.0025 as good, 0.00125 and 0.01 worse by 0.034 and 0.037), best AdamW 0.001 (2.111, 0.002 as good, 0.0005 and 0.004 worse by 0.054 and 0.15), both bracketed; Muon - AdamW -0.131 (-0.136 to -0.127); Muon reaches AdamW's final loss at step 700 | lesson 09.2 |
| Seed noise | base model, seeds 0 and 1, 256 windows | 0.009 (0.007 to 0.012) bits per byte (seed 2 within 0.003 of seed 0); the mixture's seeds spread over 0.021; the window bootstrap of a single comparison is about a third as wide | lessons 09.2, 09.7 |
| Stability, 600 steps without QK-norm | 4 AdamW rates | attention entropy falls from 6.7 bits to below 0.1 by step 200 at 0.01 and above, loss 2.57 / 2.73 / 2.87; with QK-norm 2.44 to 2.48 and entropy 3.9 to 4.2 bits; plain attention at 0.003 ends at 1.5 bits; at 0.003 plain attention is better (2.23 against 2.36); no run diverged | lesson 09.3 |
| WSD against cosine | lengths 500 / 1,000 / 1,500, at Muon 0.02 | +0.001 (-0.001 to +0.003) / -0.013 (-0.015 to -0.011) / -0.015 (-0.017 to -0.013); WSD with branches 1,800 steps against 3,000 | lesson 09.4 |
| IsoFLOP valleys | 3 budgets (1e13, 3e13, 1e14), 5 shapes each, at Muon 0.02 | best size 196k / 422k / 756k scaling parameters; exponent 0.58; parametric fit E 1.47, alpha 0.86, beta 0.34 | lessons 09.5, 09.6 |
| Mixture of experts against dense | seeds 0, 1 and 2, Muon 0.005 | -0.028 (-0.031 to -0.025), -0.017 (-0.019 to -0.014) and -0.021 (-0.023 to -0.018); mean over seeds -0.022 (-0.036 to -0.007, t with two degrees of freedom); three seeds spread over 0.021 for the mixture, 0.009 for the dense model; customer's documents -0.036 (-0.042 to -0.030); facts -0.09 (-0.24 to +0.06), not distinguishable; without balancing +0.008 (+0.006 to +0.010, inside the mixture's seed spread), three of eight experts below 2 percent of the tokens | lessons 09.7, 09.8 |
| GQA and MLA against full attention | seeds 0 and 1, Muon 0.005 | GQA +0.007 (+0.004 to +0.009) and -0.001 (-0.003 to +0.002), inside the seed noise; MLA +0.091 (+0.087 to +0.095) and +0.074 (+0.070 to +0.077) | lessons 09.9, 09.10 |
| Loss by position at 1,024 tokens | 64 windows | base model: last quarter minus first +0.55 (0.43 to 0.66) bits per token; continued as they are / interpolated / raised base: -0.01 / -0.02 / -0.02, each interval containing zero | lesson 09.11 |
| Loss by position at 2,048 tokens | 32 windows | rise 0.67 / 0.29 / 0.51 / 0.44 (base, as they are, interpolated, raised base); raised base minus as they are +0.15 (0.13 to 0.17) | exercise 09.11 |
| Recall and copying | 64 trials per length, 5 lengths; 32 copy trials | 0 of 64 codes at every length for every model (0 to 6 percent); a repeated passage saves 0.01 to 0.09 bits per token of 6.7: the models do not copy | lesson 09.12 |
| CORE port against nanochat on GPT-2 | 22 tasks, 100 items each (32 for the smallest) | 0.109 (plus or minus 0.027) against nanochat's 0.114 on all items; 21 of 22 task accuracies inside their 95 percent Wilson interval of nanochat's (LAMBADA 0.42 against 0.32 outside) | lesson 09.13 |
| CORE of four CPU models | 22 tasks, 500 items each, the same items | base 0.018 (0.004 to 0.033), mixture 0.013, MLA 0.015, base at Muon 0.02 0.024; paired differences to the base -0.005 / -0.003 / +0.006, each interval about plus or minus 0.011 containing zero, where bits per byte separates all three (the mixture over three seeds) | lesson 09.13 |
| CORE items in the training documents | 69,657 items with at least one 13-gram, 22 tasks, against the 51,248 training documents of the shard | 151 share a 13-gram: 0.22 percent (0.18 to 0.25), 144 of them in SQuAD, CoQA and BoolQ, whose passages come from the web; 18 share half of theirs | lesson 09.13 |
| GPU smoke test | GPT-2 small, 22 tasks, at most 500 items each; 200 steps of a depth-8 model | CORE 0.124 (0.109 to 0.140) against the published 0.114; resume from step 100 and the guard's stop both worked; 195,000 tokens per second on one H100 | lesson 09.14 |
| GPU IsoFLOP sweep | 3 budgets (3e16, 1e17, 3e17), depths 6 to 14, one run each, 256 windows of 2,048 tokens | best size 15 M (not bracketed: below the smallest model) / 34 M / 62 M; exponent 0.60 with all three, 0.53 with the two bracketed; at 3e17 the models of 42 M and 71 M within 0.005 bits per byte; about 10 tokens per parameter at the largest minimum | lesson 09.14 |
| Main run | one run, depth 20, 8 x H100 | 436 M parameters, 4.36 B tokens, 1.41e19 FLOPs, 5,726 s of training, 761,000 tokens per second, MFU 31 percent (calculation against 989 TFLOP/s); validation 0.848 bits per byte on 1,024 windows, customer's documents 0.822, digits 2.50; the fits put the best size at 480 to 650 M (extrapolation) | lesson 09.15 |
| CORE of the main run | 22 tasks, all items (32 to 20,321 per task) | 0.191 (0.179 to 0.204); against GPT-2 small on the same first 500 items +0.073 (0.056 to 0.089), better in 12 tasks, worse in 1 (Dyck languages), 9 unresolved; nanochat's entry 3 0.260 | lesson 09.16, exercise 09.16 |
| Recall and copying, main run | 64 trials per length, 4 lengths | codes found 63/64 at 256, 64/64 at 512 and 1,024, 35/64 (0.43 to 0.66) at 2,048; a passage seen before costs 0.48 bits per token against 5.67 for a new one at 256 tokens (CPU model: 6.78 against 6.80) | lesson 09.17 |
| CORE items in the GPU training data | 69,657 items with at least one 13-gram, against all 120 training files (6.4 million documents) | 8,361 share a 13-gram: 12.0 percent (11.8 to 12.3), 8,108 of them in SQuAD, CoQA and BoolQ, whose passages the prompt contains anyway; 4,357 share half. Accuracy on half-shared against clean items: SQuAD 0.20 (0.18 to 0.21) against 0.21 (0.20 to 0.22), CoQA and BoolQ alike; zero-shot HellaSwag 0.55 (0.41 to 0.69, n = 47) against 0.39. CORE without any touched item 0.190 (0.178 to 0.203) against 0.191 | lesson 09.18 |
| The chapter's number | the main run against nanochat's entry 3, both priced at 67.50 USD per machine hour | 107.36 against 186.30 USD; 0.00178 against 0.00140 CORE per USD; ratio 1.27 (1.19 to 1.36 from the lab's CORE interval alone); calculation from measured hours, favors the shorter run | lesson 09.18 |

What would have changed the decision: AdamW within the seed noise of Muon at its best rate (then the simpler optimizer), a mixture of experts whose gain over seeds includes zero (then dense without discussion), GQA clearly worse (then full attention for serving as well), or a continuation whose loss still rose with the position (then a longer mid-training phase).

## 6. Cost and operations

The CPU runs cost no money: 55 runs of about 15 minutes each, four at a time on four cores, recorded with their logs and, for the models the lessons load, their weights. Every GPU run goes through the workflow *Train on GPU*, behind an interface that lets the provider change (`lab.core.compute`, `docs/gpu-providers.md`), which the owner of the project starts by hand; starting it is the approval of the run's estimate. On GCP the VM is a Spot VM with a maximum run duration after which Google deletes it; GCP's quota for GPUs stayed at zero, so the smoke test, the sweep and the main run went to Nebius, where the machine is rented on demand, powers itself off at its deadline and is deleted by the workflow. On both, the training loop stops itself at a time limit derived from the money the run may spend and on a loss that is not finite or jumps, checkpoints go to the bucket every few minutes so that a preemption loses at most that much, and when the project's budget alert reports the budget spent, a function deletes every training VM; billing data arrive hours late, so this is the last of the three safeguards, not the first. The worst case of all plans together is 220.48 USD (calculation in §2). Quotas are the operational risk: a new project receives two preemptible H100 and two L4 in europe-west4; the plans run on a machine with two GPUs at four times the hours and the same cost until the quota for eight is granted.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Compare at each optimizer's best rate | one shared rate | at AdamW's rate Muon would look worse, at Muon's AdamW; the sweep brackets both optima, each to within a factor of two |
| Ablations re-run at the tuned rate | keep the untuned base run | an advantage measured against an untuned baseline can be too large or too small; both sides use the best rate of the sweep |
| Seed noise as the yardstick | the window bootstrap of one comparison | lessons 09.2, 09.7 |
| Schedules and IsoFLOP runs at Muon 0.02 | re-run them at 0.005 | they compare runs at the same rate with each other; named in their lessons |
| Post-train an open-weight model for the customer (chapter 10), keep the own model as the test bench | pretrain the customer's model in the lab | an open model that read 36 trillion tokens would cost about 5.1 million USD to pretrain again (§2), and no budget of the course comes close; the own model is the one whose data and training are fully known, so post-training is tried on it first |
| Dense main run | mixture of experts | comparable with nanochat's entry; the mixture is the first change for a second run |
| Loss by position for mid-training | the recall test | the CPU models cannot copy, so recall fails at every length; the main run measures recall on a model that can |
| Evaluation as its own job from the checkpoint | evaluate at the end of the training job | the main run's final evaluation on rank 0 took 3,273 s while seven ranks waited at a barrier with a 600 s timeout, and the job died after training was complete; the checkpoint was already stored, and the plan `evaluate` ran the evaluations on one H100 |
| Main run at 10 tokens per parameter (436 M) | the size the fits extrapolate (480 to 650 M) | the ratio is what the sweep measured at its largest bracketed minimum, the valleys are flat at the bottom, and the smaller size is the cautious side of an extrapolation over a factor of 47 in compute |

Open: how far the open-weight candidate's base is ahead of the lab's own model on CORE, measured with the same port; why recall falls to 35 of 64 at the full length of the training window; the mixture of experts at the main run's scale.
