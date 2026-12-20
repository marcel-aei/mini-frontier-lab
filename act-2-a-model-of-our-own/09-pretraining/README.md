# Chapter 09 · Pretraining

**Act II · A Model of Our Own** · 19 lessons, 1 build session, 19 exercises, 1 checkpoint · branch `stage/09-pretraining`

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

Chapter 07 (the GPT, its FLOPs and its cache), chapter 08 (the tokenizer, the domain text, bits per byte and the loss on digits), the recall test of chapter 02, and the statistics of chapters 05 and 06. No API key. Every lesson runs on a CPU from the recordings; the GPU runs of lessons 09.14 to 09.18 were trained on rented H100s and are recorded; training them again needs a GPU provider (`docs/gpu-providers.md`), and loading the main run's model from Hugging Face needs `uv sync --extra train`.

## Lessons

| No. | Lesson | Format | Core idea |
|---|---|---|---|
| 09.1 | [Muon from Scratch](lessons/01-muon-from-scratch.ipynb) | Concept | Newton-Schulz in the notebook and what it does to the spectrum of a gradient and of the first step of AdamW and Muon |
| 09.2 | [Muon against AdamW](lessons/02-muon-against-adamw.ipynb) | Concept | A learning-rate sweep of both optimizers at equal compute, each at its own best rate, with the seed noise next to the difference |
| 09.3 | [Capping the Logits](lessons/03-capping-the-logits.ipynb) | Concept | Why attention scores grow, and QK-norm with a capped output measured as a learning-rate sweep |
| 09.4 | [Schedules: Cosine and WSD](lessons/04-schedules-cosine-and-wsd.ipynb) | Concept | Warmup-stable-decay against cosine at three lengths; branches give three run lengths for the price of one |
| 09.5 | [IsoFLOP Valleys](lessons/05-isoflop-valleys.ipynb) | Concept | Five sizes at each of three budgets, the best size in each valley, and the best size as a power of compute |
| 09.6 | [A Parametric Law](lessons/06-a-parametric-law.ipynb) | Concept | Loss as a function of size and data fitted to all fifteen runs, and how far it may be extrapolated |
| 09.7 | [Mixture of Experts](lessons/07-mixture-of-experts.ipynb) | Concept | Eight experts of half width, two per token, against the dense model at equal compute, three seeds each |
| 09.8 | [Balancing the Experts](lessons/08-balancing-the-experts.ipynb) | Concept | A bias that only chooses keeps the router from starving its experts; what the balanced experts specialize in |
| 09.9 | [Grouped-Query Attention](lessons/09-grouped-query-attention.ipynb) | Concept | Four query heads share one key-value head: what the four times smaller cache costs, two seeds each |
| 09.10 | [Latent Attention](lessons/10-latent-attention.ipynb) | Concept | A cached latent per token, scores by absorption, and what the smaller cache costs against full attention |
| 09.11 | [A Longer Context](lessons/11-a-longer-context.ipynb) | Concept | RoPE's slow pairs, three ways to continue at 1,024 tokens, measured by the loss at each position |
| 09.12 | [Recall in a Long Window](lessons/12-recall-in-a-long-window.ipynb) | Concept | Chapter 02's recall test and a copy test on the CPU models; why recall needs a model that copies |
| 09.13 | [Evals During Training](lessons/13-evals-during-training.ipynb) | Concept | CORE with nanochat's prompts, checked task by task against GPT-2; why bits per byte ranks small models where CORE cannot |
| 09.14 | [From CPU to GPU](lessons/14-from-cpu-to-gpu.ipynb) | Concept | A smoke test that checks the measurement, and the IsoFLOP sweep on eight H100 that sized the main run |
| 09.15 | [The Main Run](lessons/15-the-main-run.ipynb) | Concept | The run on eight H100: what changes from the CPU, the learning curve and the bill, and the failure that separated evaluation from training |
| 09.16 | [Loss and CORE](lessons/16-loss-and-core.ipynb) | Concept | The main run's loss on web text, the customer's documents and their digits, and its CORE against GPT-2 small |
| 09.17 | [Recall and Copying](lessons/17-recall-and-copying.ipynb) | Concept | The recall and copy tests every CPU model failed, put to the main run; a fact in the context against one it never read |
| 09.18 | [CORE per Dollar](lessons/18-core-per-dollar.ipynb) | Concept | A contamination check, the chapter's number against nanochat, and the model loaded from Hugging Face |
| 09.19 | [Pretrain or Post-Train](lessons/19-pretrain-or-post-train.ipynb) | Concept | What pretraining an open-weight candidate again would cost against the main run and against post-training, and the decision for the customer |
| 09.20 | [Build: The Pretraining Stack](lessons/20-build-the-pretraining-stack.py) | Build session | `lab.pretrain` in seven commits, accepted against the recorded runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 09.1 | How many Newton-Schulz steps lift the smallest singular value above one half, and what more steps do, predicted, then measured | [`ex01_newton_schulz_steps.py`](solutions/ex01_newton_schulz_steps.py) |
| 09.2 | Over how wide a range of learning rates each optimizer stays within 0.04 bits per byte of its best, predicted, then measured | [`ex02_rate_tolerance.py`](solutions/ex02_rate_tolerance.py) |
| 09.3 | When the plain model's attention entropy falls below one bit at each rate, and how low QK-norm lets it go, predicted, then measured | [`ex03_entropy_collapse.py`](solutions/ex03_entropy_collapse.py) |
| 09.4 | How far a WSD branch falls below the flat long run in each half of its decay, predicted, then measured | [`ex04_decay.py`](solutions/ex04_decay.py) |
| 09.5 | What dropping the smallest shape does to the best size and the exponent, predicted, then measured | [`ex05_fewer_points.py`](solutions/ex05_fewer_points.py) |
| 09.6 | The law fitted on the two smaller budgets, predicting the five runs of the largest, predicted, then measured | [`ex06_extrapolate_the_law.py`](solutions/ex06_extrapolate_the_law.py) |
| 09.7 | From which step the mixture stays below the dense model in all three seeds, predicted, then measured | [`ex07_when_the_mixture_leads.py`](solutions/ex07_when_the_mixture_leads.py) |
| 09.8 | How many experts starve without balancing, and whether the loss shows it, predicted, then measured | [`ex08_starved_experts.py`](solutions/ex08_starved_experts.py) |
| 09.9 | Whether GQA loses on the customer's digits beyond the seed noise, predicted, then measured | [`ex09_gqa_on_the_facts.py`](solutions/ex09_gqa_on_the_facts.py) |
| 09.10 | The trained latent attention's scores computed by absorption, without unpacking a key, predicted, then checked | [`ex10_absorbed_scores.py`](solutions/ex10_absorbed_scores.py) |
| 09.11 | Whether the continued models keep their loss flat to 2,048, and which rises least, predicted, then measured | [`ex11_twice_as_long.py`](solutions/ex11_twice_as_long.py) |
| 09.12 | The bits a code costs a model that knows only its format, against the CPU models, predicted, then computed | [`ex12_bits_for_a_code.py`](solutions/ex12_bits_for_a_code.py) |
| 09.13 | How wide CORE's interval is with 500 items per task, and how many items a difference of 0.01 needs, predicted, then measured | [`ex13_core_noise.py`](solutions/ex13_core_noise.py) |
| 09.14 | The best size at twice the main run's compute from the bracketed budgets only, and its tokens per parameter, predicted, then measured | [`ex14_twice_the_budget.py`](solutions/ex14_twice_the_budget.py) |
| 09.15 | What the evaluation would have cost with seven GPUs waiting, against a job of its own, predicted, then computed | [`ex15_waiting_ranks.py`](solutions/ex15_waiting_ranks.py) |
| 09.16 | In which of the 22 tasks the main run beats GPT-2 small beyond the noise of the items, and in which it loses, predicted, then measured | [`ex16_against_gpt2.py`](solutions/ex16_against_gpt2.py) |
| 09.17 | By how many bits the fact in the context lowers the cost of the code at each length, predicted, then computed | [`ex17_context_lowers_the_code.py`](solutions/ex17_context_lowers_the_code.py) |
| 09.18 | The ratio with each run priced at what it paid, and why that is not the chapter's number, predicted, then computed | [`ex18_price_per_provider.py`](solutions/ex18_price_per_provider.py) |
| 09.19 | What a model of Qwen3-4B's size costs at 20 tokens per parameter, and why that is not the alternative, predicted, then computed | [`ex19_tokens_not_size.py`](solutions/ex19_tokens_not_size.py) |

```bash
make exercises CHAPTER=09
```

## Interview exercise (without AI)

A model of 560 million parameters (the matrices that multiply a token) trains on 10.5 tokens per parameter: how many tokens and FLOPs, how many hours on eight H100 at 989 TFLOP/s and 40 percent utilization, and what does it cost at 67.50 USD per machine hour? One Newton-Schulz step with Muon's coefficients on diag(1, 0.1): the two singular values afterwards, and how much the ratio between them shrank. A layer of 64 experts of width 1,024 at model width 2,048, 8 per token: its parameters, the parameters a token passes through, and their share. The cache per token and layer in bfloat16 for 32 heads of 128, for 8 key-value heads, and for a latent of 512 with a rotary key of 64; for 60 layers and 32,768 tokens, how many GiB per sequence? Three runs of 2,500, 5,000 and 10,000 steps: with WSD and a decay over the last 20 percent, where do the short runs branch off, and how many steps do all three cost, against three cosine runs? Reference solution for comparing afterwards: [`interview_pretraining.py`](solutions/interview_pretraining.py).

## The next question

The facts in the customer's documents stay the expensive part. In the comparisons of lessons 09.2, 09.7 and 09.9 the digits of error codes, values and serial numbers cost between 2.7 and 3.5 bits per byte, about eight times the customer's text as a whole, and even the largest budget of the scaling sweep only brings them to 2.5; the optimizer moved them most (3.52 with AdamW, 2.93 with Muon), the mixture of experts perhaps a little (2.78 to 2.87 against 2.90 to 2.94, a difference its own seeds do not resolve), and no choice made them cheap. The main run, which never read the customer's documents, predicts their text at 0.822 bits per byte and their digits at 2.50, more than three times the rest (lesson 09.16), and when asked for a rating it invents one. A fact read a few times in pretraining is not a fact the model can state reliably, so the customer's numbers will come from the documents at answer time, as in chapter 03, and not from the weights.

The answer to the customer's decision is a calculation (lesson 09.19). The candidates the customer could run on its own hardware are open-weight models of a few billion parameters, such as the Qwen3.5 models that chapter 10 post-trains. Their predecessor Qwen3-4B is the one whose technical report states the size of its pretraining: 4 billion parameters, 36 trillion tokens, under the Apache 2.0 license. Pretraining it again would take $6ND$ = 8.6e23 FLOPs, about 76,000 hours of an eight-H100 machine at 40 percent of the GPUs' peak, and about 5.1 million USD at the lab's price (`lab.pretrain.gpu.pretraining_cost`; the utilization is an assumption, attention is left out). The lab's main run spent 1.4e19 FLOPs, some sixty thousand times less. The lab's scaling law cannot say how much worse a model of that budget would be: it was measured between 1e13 and 3e17 FLOPs, more than six orders of magnitude below the open model's budget. What it can say is that no budget of this course buys a base model comparable to one that read 36 trillion tokens.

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
- [Wortsman et al.: Small-scale proxies for large-scale Transformer training instabilities](https://arxiv.org/abs/2309.14322): attention logit growth, QK-norm and the learning-rate sweep of lesson 09.3
- [Kaplan et al.: Scaling laws for neural language models](https://arxiv.org/abs/2001.08361) and [Hoffmann et al.: Training compute-optimal large language models](https://arxiv.org/abs/2203.15556): power laws, IsoFLOP valleys and the parametric fit
- [Fedus et al.: Switch Transformers](https://arxiv.org/abs/2101.03961), [Wang et al.: Auxiliary-loss-free load balancing](https://arxiv.org/abs/2408.15664) and [DeepSeek-V3](https://arxiv.org/abs/2412.19437): routing and balancing
- [Shazeer: Fast transformer decoding](https://arxiv.org/abs/1911.02150), [Ainslie et al.: GQA](https://arxiv.org/abs/2305.13245) and [DeepSeek-V2](https://arxiv.org/abs/2405.04434): shared key-value heads and latent attention
- [Su et al.: RoFormer](https://arxiv.org/abs/2104.09864), [Chen et al.: Position interpolation](https://arxiv.org/abs/2306.15595) and [Peng et al.: YaRN](https://arxiv.org/abs/2309.00071): rotary positions and their extension
- [Olsson et al.: In-context learning and induction heads](https://arxiv.org/abs/2209.11895): the copying the CPU models of lesson 09.12 lack
- [Li et al.: DataComp-LM](https://arxiv.org/abs/2406.11794): the CORE tasks; [Schaeffer et al.: Are emergent abilities a mirage?](https://arxiv.org/abs/2304.15004): thresholded metrics against continuous ones
- [karpathy/nanochat](https://github.com/karpathy/nanochat): the reference run of the chapter's number and its leaderboard
