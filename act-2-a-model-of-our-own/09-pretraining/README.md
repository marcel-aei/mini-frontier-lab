# Chapter 09 · Pretraining

**Act II · A Model of Our Own** · 9 lessons, 1 build session, 9 exercises, 1 checkpoint · branch `stage/09-pretraining`

## The customer's problem

Chapter 08 gave the lab a tokenizer, a data pipeline and an answer to what of the customer's text may go into a model. The customer's management now asks the question it asks of every investment: how much model does it get for how much money? A training run is bought by the hour of a GPU machine, and the same hours can buy a large model that has read little or a small one that has read much, an architecture that is cheap to train or one that is cheap to serve. Chapter 08 ended with the model's loss on the facts in the customer's documents (the digits of error codes, values and serial numbers) far above its loss on the rest; the runs of this chapter report it separately. The support team adds a second question: the conversations of chapter 02 are long, and a model that reads 256 tokens at a time cannot follow them. And behind both stands the decision this act has to deliver: should the lab pretrain the customer's model itself, or take an open-weight model, which the customer may run on its own hardware, and post-train that? The chapter answers it with a calculation from its own measurements.

## The problem

Every choice in pretraining is a trade between compute, loss and cost elsewhere, and most of them cannot be undone after the run. The optimizer and the schedule decide how much loss the compute buys. Stability decides whether the run finishes at all. The size of the model and the number of tokens have to be balanced for the budget, which needs a scaling law measured on the lab's own setup. The architecture decides what serving costs later: a mixture of experts stores more parameters at the same compute, grouped-query and latent attention shrink the cache. The context length is set in a brief phase at the end. And each of these comparisons is only worth something at equal compute, on the same evaluation data, with the noise of another seed next to the difference.

In the course's loop (eval, verifier, environment, training, eval again), this chapter is the training step at its largest and least specific, judged by an eval (CORE) and by bits per byte; chapter 10 closes the loop by training against the verifiers of chapter 05.

## What the lab can do afterwards

Train a GPT with Muon and a warmup-stable-decay schedule, keep it trainable over a wide range of learning rates, and branch one run into several lengths; fit its own scaling law from IsoFLOP runs and say how far it extrapolates; compare a mixture of experts and two cache-saving attention variants with the dense model at equal compute, each difference with a paired interval and the seed noise; extend the context in mid-training and measure it by the loss at each position, and say when chapter 02's recall test can measure it; evaluate a base model with CORE; and run all of it on rented GPUs with a budget limit, an abort guard and a cost estimate approved before every run.

```mermaid
flowchart LR
    data["data of chapter 08<br/>FineWeb-Edu + 5% domain"] --> cpu["CPU runs<br/>4 layers, width 128"]
    cpu --> opt["Muon vs AdamW<br/>stability, WSD"]
    cpu --> law["IsoFLOP valleys<br/>scaling law"]
    cpu --> arch["dense vs MoE<br/>MHA vs GQA vs MLA"]
    cpu --> ctx["mid-training<br/>256 to 1,024 tokens"]
    law --> sweep["GPU sweep<br/>8x H100"]
    sweep --> main["main run<br/>436 M, sized by the sweep"]
    main --> core["CORE per dollar<br/>against nanochat"]
```

## Prerequisites

Chapter 07 (the GPT, its FLOPs and its cache), chapter 08 (the tokenizer, the domain text, bits per byte and the loss on digits), the recall test of chapter 02, and the statistics of chapters 05 and 06. No API key. Every lesson runs on a CPU from the recordings; the GPU runs of lessons 09.8 and 09.9 were trained on rented H100s and are recorded; training them again needs a GPU provider (`docs/gpu-providers.md`), and loading the main run's model from Hugging Face needs `uv sync --extra train`.

## Lessons

| No. | Lesson | Format | Core idea |
|---|---|---|---|
| 09.1 | [Muon from Scratch](lessons/01-muon-from-scratch.ipynb) | Concept | Newton-Schulz in the notebook, the spectrum of a gradient and of the first step of AdamW and Muon, a learning-rate sweep of both at equal compute |
| 09.2 | [Stability and Schedules](lessons/02-stability-and-schedules.ipynb) | Concept | Why attention scores grow, QK-norm measured as a learning-rate sweep; WSD branches give three run lengths for the price of one |
| 09.3 | [The Lab's Own Scaling Law](lessons/03-the-labs-own-scaling-law.ipynb) | Concept | Compute per token, IsoFLOP valleys at three budgets, the best size as a power of compute, the parametric law, and how far it may be extrapolated |
| 09.4 | [Mixture of Experts](lessons/04-mixture-of-experts.ipynb) | Concept | A router with a balancing bias, eight experts of half width and two per token against the dense model at equal compute; what happens without balancing |
| 09.5 | [Attention for the Cache: GQA and MLA](lessons/05-attention-for-the-cache.ipynb) | Concept | Shared key-value heads and a cached latent with absorption, each against full attention at equal steps, with the cache it saves |
| 09.6 | [Mid-Training: A Longer Context](lessons/06-mid-training-a-longer-context.ipynb) | Concept | RoPE's slow pairs, three ways to continue at 1,024 tokens, measured by the loss at each position; why chapter 02's recall test needs a model that copies |
| 09.7 | [Evals During Training](lessons/07-evals-during-training.ipynb) | Concept | CORE with nanochat's prompts, checked task by task against GPT-2; why bits per byte ranks small models where CORE cannot |
| 09.8 | [The Main Run](lessons/08-the-main-run.ipynb) | Concept | From the CPU to eight H100: a smoke test that checks the measurement, the IsoFLOP sweep that sized the run, its learning curve and cost, and the failure that separated evaluation from training |
| 09.9 | [What the Main Run Learned](lessons/09-what-the-main-run-learned.ipynb) | Concept | Each measure of the chapter and what it asks; the main run against GPT-2 and nanochat, copying from the context, contamination, the chapter's number, and the model loaded from Hugging Face |
| 09.10 | [Build: The Pretraining Stack](lessons/10-build-the-pretraining-stack.py) | Build session | `lab.pretrain` in seven commits, accepted against the recorded runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 09.1 | How many Newton-Schulz steps lift the smallest singular value above one half, and what more steps do, predicted, then measured | [`ex01_newton_schulz_steps.py`](solutions/ex01_newton_schulz_steps.py) |
| 09.2 | How far a WSD branch falls below the flat long run in each half of its decay, predicted, then measured | [`ex02_decay.py`](solutions/ex02_decay.py) |
| 09.3 | What dropping the smallest shape does to the best size and the exponent, predicted, then measured | [`ex03_fewer_points.py`](solutions/ex03_fewer_points.py) |
| 09.4 | How many experts starve without balancing, and whether the loss shows it, predicted, then measured | [`ex04_starved_experts.py`](solutions/ex04_starved_experts.py) |
| 09.5 | The trained latent attention's scores computed by absorption, without unpacking a key, predicted, then checked | [`ex05_absorbed_scores.py`](solutions/ex05_absorbed_scores.py) |
| 09.6 | Whether the models continued at 1,024 tokens keep their loss flat to 2,048, and which rises least, predicted, then measured | [`ex06_twice_as_long.py`](solutions/ex06_twice_as_long.py) |
| 09.7 | How wide CORE's interval is with 500 items per task, and how many items a difference of 0.01 needs, predicted, then measured | [`ex07_core_noise.py`](solutions/ex07_core_noise.py) |
| 09.8 | The best size at twice the main run's compute from the bracketed budgets only, and the tokens per parameter it implies, predicted, then measured | [`ex08_twice_the_budget.py`](solutions/ex08_twice_the_budget.py) |
| 09.9 | In which of the 22 tasks the main run beats GPT-2 small beyond the noise of the items, and in which it loses, predicted, then measured | [`ex09_against_gpt2.py`](solutions/ex09_against_gpt2.py) |

```bash
make exercises CHAPTER=09
```

## Interview exercise (without AI)

A model of 560 million parameters (the matrices that multiply a token) trains on 10.5 tokens per parameter: how many tokens and FLOPs, how many hours on eight H100 at 989 TFLOP/s and 40 percent utilization, and what does it cost at 67.50 USD per machine hour? One Newton-Schulz step with Muon's coefficients on diag(1, 0.1): the two singular values afterwards, and how much the ratio between them shrank. A layer of 64 experts of width 1,024 at model width 2,048, 8 per token: its parameters, the parameters a token passes through, and their share. The cache per token and layer in bfloat16 for 32 heads of 128, for 8 key-value heads, and for a latent of 512 with a rotary key of 64; for 60 layers and 32,768 tokens, how many GiB per sequence? Three runs of 2,500, 5,000 and 10,000 steps: with WSD and a decay over the last 20 percent, where do the short runs branch off, and how many steps do all three cost, against three cosine runs? Reference solution for comparing afterwards: [`interview_pretraining.py`](solutions/interview_pretraining.py).

## The next question

The facts in the customer's documents stay the expensive part. In the comparisons of lessons 09.1, 09.4 and 09.5 the digits of error codes, values and serial numbers cost between 2.7 and 3.5 bits per byte, about eight times the customer's text as a whole, and even the largest budget of the scaling sweep only brings them to 2.5; the optimizer moved them most (3.52 with AdamW, 2.93 with Muon), the mixture of experts perhaps a little (2.78 to 2.87 against 2.90 to 2.94, a difference its own seeds do not resolve), and no choice made them cheap. The main run, which never read the customer's documents, predicts their text at 0.822 bits per byte and their digits at 2.50, more than three times the rest (lesson 09.9), and when asked for a rating it invents one. A fact read a few times in pretraining is not a fact the model can state reliably, so the customer's numbers will come from the documents at answer time, as in chapter 03, and not from the weights.

The answer to the customer's decision is a calculation. A candidate the customer could run on its own hardware is Qwen3-4B: 4 billion parameters, pretrained on 36 trillion tokens according to its technical report, under the Apache 2.0 license. Pretraining it again would take $6ND$ = 8.6e23 FLOPs, about 76,000 hours of an eight-H100 machine at 40 percent of the GPUs' peak, and about 5.1 million USD at the lab's price (`lab.pretrain.gpu.pretraining_cost`; the utilization is an assumption, attention is left out). The lab's main run spent 1.4e19 FLOPs, some sixty thousand times less. The lab's scaling law cannot say how much worse a model of that budget would be: it was measured between 1e13 and 3e17 FLOPs, more than six orders of magnitude below the open model's budget. What it can say is that no budget of this course buys a base model comparable to one that read 36 trillion tokens.

So chapter 10 post-trains an open-weight model on the customer's environment from chapter 05, and keeps the lab's own model as the test bench: a model whose data, steps and every training choice are known and measured, on which the same post-training pipeline is first run on verifiable tasks, where its effect can be read without the unknowns of someone else's pretraining. A base model of either kind continues text; it does not answer the customer's questions, call the tools of chapter 04 or stop when it should. Chapter 10 asks how much of what the customer needs comes from post-training.

## Design doc

[design/09-pretraining.md](../../design/09-pretraining.md): the size, data, architecture and schedule of the lab's model, and the evidence for each decision.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the optimizer orthogonalizes, every ablation is reported with its paired interval and the seed noise, the scaling fit has valleys and a sensible exponent, the continued models hold their loss beyond the base model's length, CORE equals nanochat's on GPT-2, and the chapter's number is computed from the main run's recorded CORE and cost.

```bash
make checkpoint CHAPTER=09
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/model/gpt.py` | new options: normalized queries and keys, logit cap, interpolated positions, fused attention |
| `src/lab/model/moe.py` | the mixture of experts, its router and the balancing bias |
| `src/lab/model/mla.py` | multi-head latent attention and the cache per token |
| `src/lab/pretrain/muon.py` | Newton-Schulz, Muon, the split between Muon and AdamW |
| `src/lab/pretrain/schedule.py` | cosine and warmup-stable-decay |
| `src/lab/pretrain/data.py` | the FineWeb-Edu shard, the stored head of the stream, the mixture with chapter 08's domain text |
| `src/lab/pretrain/train.py` | the training loop, its guard, snapshots, bits per byte per window, the recorded runs |
| `src/lab/pretrain/scaling.py` | parameters and FLOPs, IsoFLOP valleys, the power fit and the parametric law |
| `src/lab/pretrain/runs.py` | the plan of every recorded CPU run |
| `src/lab/pretrain/context.py` | chapter 02's recall test for a base model |
| `src/lab/pretrain/core.py` | CORE with nanochat's prompts |
| `src/lab/pretrain/gpu.py` | tokenizer and shards for the GPU run, the distributed trainer, the plans and their costs |
| `src/lab/pretrain/examples.py` | the measurements of the chapter |
| `scripts/sample_chapter09.py` | downloads the FineWeb-Edu shard and tokenizes it |
| `scripts/train_chapter09.py` | trains the recorded CPU runs again |
| `scripts/record_chapter09.py` | records recall, copying, the loss by position and CORE of the trained models |
| `scripts/check_core_gpt2.py` | scores GPT-2 with the lab's CORE against nanochat's numbers |
| `scripts/pretrain_gpu.py` | the GPU runs, started by the workflow *Train on GPU* (`docs/gpu-providers.md`) |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Keller Jordan: Muon, an optimizer for hidden layers](https://kellerjordan.github.io/posts/muon/) and [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt): the origin of lesson 09.1
- [Liu et al.: Muon is scalable for LLM training](https://arxiv.org/abs/2502.16982): Muon at billions of parameters, weight decay and update scale
- [Hu et al.: MiniCPM](https://arxiv.org/abs/2404.06395) and [Hägele et al.: Scaling laws and compute-optimal training beyond fixed training durations](https://arxiv.org/abs/2405.18392): warmup-stable-decay and its branches
- [Wortsman et al.: Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322): attention logit growth, QK-norm and the learning-rate sweep of lesson 09.2
- [Kaplan et al.: Scaling laws for neural language models](https://arxiv.org/abs/2001.08361) and [Hoffmann et al.: Training compute-optimal large language models](https://arxiv.org/abs/2203.15556): power laws, IsoFLOP valleys and the parametric fit
- [Fedus et al.: Switch Transformers](https://arxiv.org/abs/2101.03961), [Wang et al.: Auxiliary-loss-free load balancing](https://arxiv.org/abs/2408.15664) and [DeepSeek-V3](https://arxiv.org/abs/2412.19437): routing and balancing
- [Shazeer: Fast transformer decoding](https://arxiv.org/abs/1911.02150), [Ainslie et al.: GQA](https://arxiv.org/abs/2305.13245) and [DeepSeek-V2](https://arxiv.org/abs/2405.04434): shared key-value heads and latent attention
- [Su et al.: RoFormer](https://arxiv.org/abs/2104.09864), [Chen et al.: Position interpolation](https://arxiv.org/abs/2306.15595) and [Peng et al.: YaRN](https://arxiv.org/abs/2309.00071): rotary positions and their extension
- [Olsson et al.: In-context learning and induction heads](https://arxiv.org/abs/2209.11895): the copying the CPU models of lesson 09.6 lack
- [Li et al.: DataComp-LM](https://arxiv.org/abs/2406.11794): the CORE tasks; [Schaeffer et al.: Are emergent abilities a mirage?](https://arxiv.org/abs/2304.15004): thresholded metrics against continuous ones
- [karpathy/nanochat](https://github.com/karpathy/nanochat): the reference run of the chapter's number and its leaderboard
