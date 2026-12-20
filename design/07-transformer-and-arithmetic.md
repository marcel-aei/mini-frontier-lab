# Design Doc 07 · Sizing the Customer's EU Hardware for a Model of Its Own

**Chapter:** [07 Transformer and Arithmetic](../act-2-a-model-of-our-own/07-transformer-and-arithmetic/) · **As of:** 2026-12-11 · **Customer:** the installer batches may be processed only on systems the customer controls in the EU: what hardware does a model of its own need, and what does that model compute?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The measurements are the lab's own model on a CPU (recorded runs of 2026-12-11); the sizing of the candidates is a calculation from their published configurations, with the arithmetic that those measurements confirmed.

## 1. Problem and requirements

- **Functional:** a hardware class for serving an open-weight model of two to four billion parameters on the installer batches, and one for post-training it on the customer's environment (chapter 10); a number format; an answer to the data protection officer's question what the model computes, at the depth that is honest for each model size.
- **Non-functional:** the batches and the model's inputs and outputs stay on accelerators in an EU region that the customer controls; a ten-ticket request of up to 11,637 tokens (the longest context in chapter 06's suite, measured in the provider's tokens) fits with room for concurrent requests; every memory number is a forecast that a measurement on the lab's own model confirmed in kind; the format costs no reliability beyond the interval of a paired measurement.
- **Out of scope:** the choice between the two candidates (chapter 10 measures their success rate on the environment), throughput and latency at an SLO (chapters 13 and 14), prices and the platform (chapter 15), the tokenizer (chapter 08).

## 2. Back of the envelope

All rows are calculations, from the published configurations of [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) and the formulas of `lab.model.count` and `lab.model.sizing`.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Requests per month | installer batches, chapter 06 | assumed | 30,000 |
| Context per request | ten tickets, longest in chapter 06's suite | measured, provider tokens | up to 11,637 tokens |
| Weights in bf16 | 2.27 B and 4.66 B parameters (vision encoder included) | parameters x 2 bytes | 4.2 GiB and 8.7 GiB |
| KV cache per token | full attention in one layer of four: 6 and 8 layers, 2 and 4 key/value heads of 256 | 2 x layers x heads x 256 x 2 bytes | 12 KiB and 32 KiB |
| Fixed state per request | Gated DeltaNet in 18 and 24 layers, 16 and 32 value heads, 128 x 128 per head, bf16 (some runtimes keep it in fp32, which doubles it) | layers x heads x 128 x 128 x 2 bytes, plus the convolution | 9.8 MiB and 25.5 MiB |
| Memory per request | 11,637 tokens | tokens x KV per token + state | 146 MiB and 389 MiB |
| Requests at once on an L4 | 23,034 MiB, a tenth kept free | (memory - weights) / per request | 112 and 30 (105 and 28 with the state in fp32) |
| The same with a KV cache in every layer | a plain transformer of the same shape | four times the cache | 30 and 8 |
| Full fine-tuning state | AdamW, mixed precision | 16 bytes per parameter | 33.9 GiB and 69.4 GiB, before activations |
| LoRA, QLoRA state | adapters of 1 percent of the parameters | frozen weights in bf16 or 4 bits + 16 bytes per adapter parameter | 4.6 and 9.4 GiB; 1.4 and 2.9 GiB |
| Compute per request | the 4B model, every agent turn prefilled again, Haiku's median in chapter 06 of 35,322 input and 4,277 output tokens per ten-ticket request | 2 x 4.66 B x 39,599, a rough estimate: it counts the vision encoder and the embedding lookup as matrix multiplications (too high) and leaves out the attention over the context (too low) | 3.7 x 10^14 FLOPs; 1.1 x 10^19 per month |
| The same in L4 time | 121 TFLOP/s dense bf16 ([NVIDIA](https://www.nvidia.com/en-us/data-center/l4/): 242 with sparsity) | 1.1 x 10^19 / 1.21 x 10^14 | about 25 hours a month at peak |

Memory, not compute, binds the first decision. A month of requests is about a day of an L4's dense bf16 peak; whether it runs at that rate is a question of memory bandwidth during decoding, which chapter 12 bounds and chapters 13 and 14 measure.

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| Qwen3.5-2B on one L4, bf16 | weights 4.2 GiB, 112 requests at once | the smallest accelerator | may not reach the reliability chapter 06 showed; chapter 10 measures it |
| Qwen3.5-4B on one L4, bf16 | weights 8.7 GiB, 30 requests at once | the smallest accelerator | the same question, with more room to reach it; less headroom for long contexts |
| Qwen3.5-4B on one 80 GB accelerator | weights 8.7 GiB, 166 requests at once | the largest accelerator, used mostly as cache | pays for memory that the volume does not need |
| Weights in int4 on an L4 | a quarter of the bytes | the smallest accelerator, more room | the cost in reliability is unmeasured on the candidates; on the lab's model see section 5 |
| A model of the lab's own from scratch | chapter 09's model at about GPT-2 level | training for about 100 USD | far below the needed reliability; it is the lab's test bench, not the customer's model |

## 4. Decision

Serving: one L4 per replica in an EU region, weights in bf16, with either candidate. The argument is memory: both candidates fit with room for dozens of ten-ticket requests at once, because only one layer in four keeps a KV cache; a plain transformer of the same shape would hold a quarter as many. Post-training: LoRA on one L4 or a full fine-tune on one 80 GB accelerator; chapter 10 chooses with the activations of its context length measured. The format stays bf16 until a paired measurement on the customer's environment shows a smaller one costs nothing beyond its interval. Which candidate was left to chapter 10: it post-trains the smaller one, Qwen3.5-2B, and does not measure the 4B model, so whether the larger candidate's extra room buys reliability stays open.

```mermaid
flowchart LR
    batches["installer batches<br/>EU region"] --> queue[("queue")]
    queue --> server["inference server<br/>one L4, bf16"]
    server --> model["open-weight model<br/>2B or 4B, post-trained"]
    model -- "KV cache in 1 of 4 layers<br/>fixed state in the others" --> server
    server --> systems[("customer systems")]
    train["post-training<br/>LoRA on L4 or full on 80 GB"] -- "weights" --> model
```

The queue and the systems are those of chapter 06's deployment, in the same EU region. The inference server keeps the weights once and a cache per request; its memory is the sum of section 2. The post-training job runs on the customer's environment of chapter 05 and writes new weights; nothing leaves the region.

## 5. Measurement

The forecasts of section 2 rest on arithmetic that was checked on the lab's own model, where it can be measured: every forecast equals PyTorch's count exactly, for the documents model and three variants (grouped-query attention with tied embeddings, the modular-addition model, biases). The other rows measure what the lab's model shows about formats, generation and what a model computes.

| Measurement | n | Result | Source |
|---|---|---|---|
| Parameters, FLOPs (forward and training), weights, gradients, AdamW state, activations | 4 configurations x 7 quantities | forecast = measurement, every one | checkpoint 07, lessons 07.5, 07.6 |
| KV cache: tokens and log-probabilities with and without the cache | 248 generated bytes | identical tokens, log-probabilities within 3.0e-6; 493 million FLOPs with the cache against 65.9 billion without (134x), both equal to the forecast; cache 1,048,576 bytes = forecast | lesson 07.9 |
| Documents model on the customer's documents (held out) | 64 windows of 256 bytes | 0.10 bits per byte (0.09-0.11), byte frequencies alone 4.74; digits are 3.5 percent of the bytes and 53 percent of the loss | lessons 07.3, 07.4 |
| Cost of formats on the documents model, paired against fp32 | 64 windows | extra bits per byte: bf16 and fp16 0.0000; int8 per row 0.0001 (0.0000-0.0001); fp8 e4m3 per tensor 0.0004 (0.0002-0.0007); int4 per row 0.0015 (0.0005-0.0025); int4 groups of 32 0.0010 (0.0004-0.0016) | lesson 07.7 |
| A running sum in bf16 (computed in PyTorch) | ones until the sum stops; 4,000 times 0.01 | ones stop at 256, 0.01 stops at 4; a pairwise tree of the same 4,000 values lands within a percent of 40 | exercise 07.8 |
| Calibration of the documents model | 16,384 bytes in 64 windows, of them 568 digits | all bytes: top byte right 97 percent; ECE 0.001 (0.001-0.003) at temperature 1, 0.006 at 0.5, 0.031 (0.029-0.033) at 2; 15,711 bytes in the top bin. Digits only: top byte right 56 percent; ECE 0.029 (0.026-0.066) at temperature 1, 0.074 (0.059-0.105) at 0.5, 0.092 (0.074-0.121) at 2 | lesson 07.10 |
| The notebook's GPT against `lab.model` | 49 positions x 256 logits | largest difference 1.3e-5; layer 1, head 0 puts 0.98 of its weight on the byte after the earlier occurrence (copying head) | lesson 07.1 |
| Modular addition, pairs never seen | 8,939 pairs | seed 0: 8,939 right, lower end of the interval 99.96 percent; seeds 1 and 2 also 100 percent at the end | lesson 07.11 |
| Progress measures, seeds 0-2 | 3 runs, logged every 100 steps | a tenth of the way: weight norm (from its peak) at steps 1,400-1,500, share on the final five frequencies at 2,700-2,900, test accuracy at 6,200-6,600; half of the way: weight norm 7,400-7,700, test accuracy 7,800-8,400, frequency share 8,400-8,900 | lesson 07.12 |
| Grokking with and without weight decay | 3 seeds, 1 control, 1 first recording | 99 percent on the test pairs at steps 9,300, 8,500 and 9,700 (training pairs at 200); without weight decay 1.9 percent after 25,000 steps; with the initialization of GPT-2, no biases and a float32 loss 86 percent at the end, never stable above 99 | lesson 07.11 |
| Probes for cos and sin of w(a+b) after the MLP, every frequency | 56 frequencies, test pairs | key frequencies R^2 0.96-1.00; other frequencies median -0.03; k = 38 (twice the key frequency 19) 0.77 | exercise 07.13 |
| The circuit by patching | 512 pairs | attention output at = 1.000 and MLP at a and b 0.000 (checks of the method); MLP output at = 0.965 (0.964-0.967); single heads 0.12-0.33; the 463 neurons of the four key frequencies 0.937 (0.934-0.940), the other 49 neurons 0.028 (0.026-0.031); restricted loss (only cos and sin of w(a+b) for the key frequencies, all 12,769 pairs) 7 x 10^-8 nats; excluded loss (exactly those removed) 6.57 on the training pairs and 7.03 on the test pairs, guessing 4.73 | lesson 07.14 |

The grokking runs reproduce the reference implementation of [Nanda et al.](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper): its optimizer settings, its initialization (standard deviation one over the square root of the width, the unembedding one over the square root of 114) and biases in the MLP. The loss is computed in float64, as the comment in the reference's loss function asks for, although its code casts to float32. Remaining differences, none of which changes a conclusion: the attention has biases too, starting at zero; the loss is taken over the 113 answers, leaving out the logit of the token =; the warmup starts at a tenth of the learning rate instead of at zero; the split comes from a seeded PyTorch generator and is the same for every run, so a run's seed changes only its initialization (in the reference the seed sets the split); the runs stop after 25,000 instead of 50,000 steps.

What would have changed the decision: a forecast that missed its measurement (then every number of section 2 would be in doubt), or a candidate whose cache per token was that of a plain transformer (then the 4B model would hold 8 requests on an L4 and the 80 GB class would be the default).

## 6. Cost and operations

The cost is accelerator hours, not tokens: one L4 per replica serves the volume with room to spare in memory; its price and the number of replicas for an SLO are chapter 15's calculation, after chapters 13 and 14 measure what one L4 serves per second. The recorded runs of this chapter cost no accelerator time: they ran on four CPU cores. In operation the inference server is sized by section 2; a request longer than the assumed context takes memory from the others, so the server caps the context and rejects what does not fit instead of evicting.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| bf16 weights | int8 or int4 to fit more requests | memory is not short at this volume; a smaller format is a reliability risk that only a paired measurement on the customer's environment can clear |
| One L4 per replica | one 80 GB accelerator | the volume needs memory for dozens of requests, not hundreds; the larger class is the fallback if chapter 10 needs the full fine-tune or longer contexts |
| Forecast per op of the implementation | a rule of thumb per layer | rules of thumb describe another implementation; an exact count can be checked |
| Explain the small model completely, the candidates in parts | claim interpretability for the candidates | for billions of parameters only parts can be read (chapter 11: a refusal direction, SAE features); saying so is the honest answer to the data protection officer |

Open: the tokenizer of the candidates counts the installer requests differently from the providers' (chapter 08); the activations of a fine-tuning run at 11,637 tokens, which decide LoRA on an L4 against an 80 GB accelerator, depend on FlashAttention and recomputation (chapters 10 and 12).
