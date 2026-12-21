# Chapter 07 · Transformer and Arithmetic

**Act II · A Model of Our Own** · 14 lessons, 1 build session, 14 exercises, 1 checkpoint · branch `stage/07-transformer-and-arithmetic`

## The customer's problem

Chapter 06 ended with a workflow no provider can serve: the installer partners' batches carry the names and addresses of end customers, and the customer's data protection agreement allows them to be processed only on systems it controls in the EU. The answer is a model the lab post-trains and the customer runs on its own hardware (chapter 10). Before anyone orders that hardware, the customer's IT department asks how much memory and compute a model needs, and its data protection officer asks what the model computes with the end customers' data. A provider's API never had to answer either question. The lab has to, with numbers it can defend.

## The problem

A model's memory and compute follow from its shapes, but only for someone who knows every tensor a forward and a backward pass create; a forgotten optimizer state doubles a budget, an attention matrix that grows with the square of the context breaks it. The lab earns the right to forecast on a model it built itself, where every forecast can be checked against a measurement, and then applies the same arithmetic to the open-weight candidates of chapter 10, where nothing can be measured yet. What a model computes is harder: for billions of parameters it can be answered only in parts. On a small model and a task with a known answer it can be answered completely, and doing it once shows what evidence about a model's inside looks like.

In the course's loop (eval, verifier, environment, training, eval again), Act I built the left half; this chapter starts the right half with the object that training changes, a model small enough to look inside.

## What the lab can do afterwards

Write a GPT from its parts and train it on a CPU; forecast its parameters, FLOPs and training memory from the config and confirm each with PyTorch's own counters; size serving and fine-tuning of an open-weight model for the customer's accelerators, as a calculation; choose a number format by measuring what it costs on held-out data; generate with a KV cache, sample, and check whether the model's probabilities are calibrated; and find the circuit of a small model with probes, activation patching and the restricted loss.

```mermaid
flowchart LR
    config["config<br/>d, layers, heads, vocabulary"] --> forecast["forecast<br/>parameters, FLOPs, bytes"]
    model["GPT from scratch<br/>RoPE, RMSNorm, SwiGLU"] --> measure["measurement<br/>FlopCounterMode, saved tensors"]
    forecast -- "equal?" --> measure
    forecast --> sizing["sizing of the candidates<br/>serving and fine-tuning (calculation)"]
    model --> docs["documents model<br/>held out: the customer's manuals"]
    docs --> formats["number formats<br/>paired loss"]
    docs --> generation["KV cache, sampling<br/>calibration"]
    model --> grok["modular addition<br/>grokking"]
    grok --> circuit["probes, patching<br/>restricted loss"]
```

## Prerequisites

Linear algebra (matrix products, a change of basis), the idea of backpropagation, and PyTorch at the level of a module with a forward pass and an optimizer step. The transformer itself is not assumed: lesson 07.1 writes it part by part in the notebook, and lesson 07.2 says why current models choose each part. Autograd by hand is in the [atlas](../../ATLAS.md) (micrograd).

## Lessons

### The model

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 07.1 | [A Decoder in Forty Lines](lessons/01-a-decoder-in-forty-lines.ipynb) | What does a GPT compute, written out in forty lines? | The same logits as `lab.model` to rounding; one head copies the byte that followed an error code's first mention |
| 07.2 | [RoPE and the Parts of a Current Model](lessons/02-rope-and-the-parts-of-a-current-model.ipynb) | What separates a current decoder from GPT-2? | RoPE, RMSNorm and SwiGLU; with RoPE a score depends only on the distance between query and key |
| 07.3 | [A Model of the Customer's Documents](lessons/03-a-model-of-the-customers-documents.ipynb) | How well does a small model predict manuals it never saw? | 0.10 bits per byte against 4.74 for byte frequencies: it learned the template, not the documents |
| 07.4 | [Parameters and Where the Loss Sits](lessons/04-parameters-and-where-the-loss-sits.ipynb) | How large is the model, and where does its remaining loss sit? | 869,504 parameters, exactly the forecast; the digits are 3.5 percent of the bytes and 53 percent of the loss |

### Compute, memory and formats

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 07.5 | [FLOPs, Forecast and Measured](lessons/05-flops-forecast-and-measured.ipynb) | Can the FLOPs of a step be known from the config alone? | To the FLOP: 6 per weight and token plus attention, equal to PyTorch's count |
| 07.6 | [Memory and the Customer's Hardware](lessons/06-memory-and-the-customers-hardware.ipynb) | How much memory do training and serving take, and which hardware does the customer need? | Forecast equals measurement to the byte; an L4 serves the candidates, LoRA fine-tunes the 4B model on it, a full fine-tune needs 80 GB (calculation) |
| 07.7 | [Formats for the Weights](lessons/07-formats-for-the-weights.ipynb) | What does each number format cost the model? | bf16 and fp16 nothing measurable; int8 per row and fp8 per tensor a few ten-thousandths of a bit per byte |
| 07.8 | [The Accumulator](lessons/08-the-accumulator.ipynb) | If weights survive two bytes, why not compute everything in two bytes? | A long sum stops growing in a narrow format (0.01 added 4,000 times gives 4 in bf16), so products accumulate in fp32 |
| 07.9 | [The KV Cache](lessons/09-the-kv-cache.ipynb) | What does a KV cache save, and does it change what the model writes? | The same tokens at 134 times fewer FLOPs |
| 07.10 | [Sampling and Log-Probabilities](lessons/10-sampling-and-log-probabilities.ipynb) | Is the model calibrated, and on which bytes? | Over all bytes almost perfectly; on the digits, where the facts sit, the calibration error is thirty times larger |

### What the model computes

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 07.11 | [Grokking](lessons/11-grokking.ipynb) | Does a model that memorized its training pairs ever generalize? | Thousands of steps later, driven by weight decay: all 8,939 test pairs right; without weight decay it stays a lookup table |
| 07.12 | [The Fourier Circuit](lessons/12-the-fourier-circuit.ipynb) | What algorithm did it find, and do the weights show it before the accuracy does? | A few frequencies that turn addition into rotation, visible in the embedding while the test accuracy is still below 8 percent |
| 07.13 | [Linear Probes](lessons/13-linear-probes.ipynb) | What can be read from the activations, and where? | The MLP turns the waves of the two numbers into the wave of their sum; two controls keep the probes honest |
| 07.14 | [Activation Patching](lessons/14-activation-patching.ipynb) | Is the Fourier circuit the computation or only a description of it? | The computation: keeping only its frequencies keeps the loss, removing them makes the model worse than guessing |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 07.15 | [Build: The Model and Its Arithmetic](lessons/15-build-the-model.py) | How is the model built? | `lab.model` in six commits, accepted against the recorded runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 07.1 | Without the causal mask, which positions' logits change? Predicted, then measured | [`ex01_attention_mask.py`](solutions/ex01_attention_mask.py) |
| 07.2 | The RoPE score of a vector with itself over the distance: constant, decaying, or neither? | [`ex02_rope_distance.py`](solutions/ex02_rope_distance.py) |
| 07.3 | Training loss and held-out loss of the recorded run side by side, in bits per byte and in equally likely bytes | [`ex03_held_out_gap.py`](solutions/ex03_held_out_gap.py) |
| 07.4 | The parameters of the documents model by hand, part by part, and the share of a large vocabulary | [`ex04_parameter_count.py`](solutions/ex04_parameter_count.py) |
| 07.5 | From FLOPs to H100-hours for a 400-million-weight model, and the share of attention (calculation) | [`ex05_training_time.py`](solutions/ex05_training_time.py) |
| 07.6 | The training memory at a longer context, forecast and measured, and why the activations grow faster than the context | [`ex06_training_memory.py`](solutions/ex06_training_memory.py) |
| 07.7 | Which formats keep the modular-addition model right, and which fit the larger candidate on an L4 | [`ex07_formats_on_addition.py`](solutions/ex07_formats_on_addition.py) |
| 07.8 | Where a bf16 sum of ones and of 0.01 stops, and a sum that does not stop | [`ex08_accumulator.py`](solutions/ex08_accumulator.py) |
| 07.9 | How many installer requests fit on each accelerator at once, with the candidates' layer mix, with a cache in every layer, and with the linear-attention state in fp32 | [`ex09_batches_per_accelerator.py`](solutions/ex09_batches_per_accelerator.py) |
| 07.10 | The temperature that calibrates the digits best, with intervals | [`ex10_temperature_for_digits.py`](solutions/ex10_temperature_for_digits.py) |
| 07.11 | How long each recorded run stays a lookup table, with and without weight decay | [`ex11_grokking_delay.py`](solutions/ex11_grokking_delay.py) |
| 07.12 | In which order weight norm, frequency share and test accuracy move, predicted, then read from the logs | [`ex12_progress_measures.py`](solutions/ex12_progress_measures.py) |
| 07.13 | The wave of a + b after the MLP, probed at every frequency | [`ex13_probe_every_frequency.py`](solutions/ex13_probe_every_frequency.py) |
| 07.14 | The same patching with a corrupted a instead of b | [`ex14_patch_the_other_operand.py`](solutions/ex14_patch_the_other_operand.py) |

```bash
make exercises CHAPTER=07
```

## Interview exercise (without AI)

A dense transformer with d_model 2,048, 24 layers, 16 query heads and 4 key/value heads of dimension 128, a SwiGLU MLP of 5,632, a vocabulary of 32,000, untied. How many parameters, and which part is largest? How many FLOPs and H100-hours to train it on 30 billion tokens at 40 percent of 989 TFLOP/s? How many bytes per parameter for a full fine-tune with AdamW in mixed precision, and does it fit on 80 GB? How many bytes of KV cache per token in bf16, and how many requests of 8,192 tokens fit on 80 GB next to the weights, with and without grouped-query attention? Which activations grow faster than the context, and what does FlashAttention change? Reference solution for comparing afterwards: [`interview_model_arithmetic.py`](solutions/interview_model_arithmetic.py).

## The next question

The documents model of this chapter read bytes and learned from the generator's manuals. A model of its own beyond that, which the lab trains in chapter 09, needs two things this chapter assumed: a tokenizer, which decides how many tokens a text costs (the candidates bring Qwen's fixed tokenizer, which counts an installer request differently from the providers' tokenizers of chapter 06, and every number of lessons 07.5 and 07.6 scales with that count), and data to learn from. Chapter 08 builds both: a BPE tokenizer and a data pipeline, cleaned, deduplicated and checked for contamination.

## Design doc

[design/07-transformer-and-arithmetic.md](../../design/07-transformer-and-arithmetic.md): the sizing of the customer's EU hardware for serving and fine-tuning an open-weight model, with the forecasts that the lab's own model confirmed.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): every memory and FLOP forecast equals its measurement, the KV cache changes only the cost, the documents model beats the model without context on the customer's documents, the model solves modular addition, and patching finds its circuit.

```bash
make checkpoint CHAPTER=07
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/model/gpt.py` | the GPT: RMSNorm, RoPE, attention with KV cache and grouped-query heads, SwiGLU or ReLU, hook points |
| `src/lab/model/data.py` | bytes of the documents, the customer's held out; modular addition and its split |
| `src/lab/model/count.py` | parameters, FLOPs, state and activation bytes, KV cache: the forecast and the measurement |
| `src/lab/model/sizing.py` | the open-weight candidates, serving and fine-tuning memory, requests per accelerator (calculation) |
| `src/lab/model/formats.py` | floating-point and integer formats, rounding, a quantized copy of a model |
| `src/lab/model/generate.py` | generation with and without a cache, temperature, top-k, top-p, log-probabilities, FLOPs |
| `src/lab/model/train.py` | the training loop of the documents model, the recorded runs |
| `src/lab/model/grokking.py` | the training loop of modular addition with its progress measures |
| `src/lab/model/interp.py` | Fourier basis, key frequencies, probes, activation patching, restricted loss |
| `src/lab/model/examples.py` | the measurements of the chapter |
| `scripts/train_chapter07.py` | trains the recorded runs again |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Vaswani et al.: Attention is all you need (2017)](https://arxiv.org/abs/1706.03762): the transformer
- [Su et al.: RoFormer, rotary position embedding (2021)](https://arxiv.org/abs/2104.09864): RoPE
- [Zhang and Sennrich: Root mean square layer normalization (2019)](https://arxiv.org/abs/1910.07467): RMSNorm
- [Shazeer: GLU variants improve transformer (2020)](https://arxiv.org/abs/2002.05202): SwiGLU
- [Olsson et al.: In-context learning and induction heads (2022)](https://arxiv.org/abs/2209.11895): the copying head of lesson 07.1
- [Kaplan et al.: Scaling laws for neural language models (2020)](https://arxiv.org/abs/2001.08361): the 6 N D rule
- [Korthikanti et al.: Reducing activation recomputation in large transformer models (2022)](https://arxiv.org/abs/2205.05198): activation memory per layer, counted the same way as lesson 07.6
- [Rajbhandari et al.: ZeRO (2019)](https://arxiv.org/abs/1910.02054): 16 bytes per parameter for mixed-precision AdamW
- [Ainslie et al.: GQA (2023)](https://arxiv.org/abs/2305.13245): grouped-query attention
- [Micikevicius et al.: FP8 formats for deep learning (2022)](https://arxiv.org/abs/2209.05433): e4m3 and e5m2
- [Dettmers et al.: LLM.int8() (2022)](https://arxiv.org/abs/2208.07339): outlier features and why int8 needs care in large models
- [Dao et al.: FlashAttention (2022)](https://arxiv.org/abs/2205.14135): exact attention without storing the pattern
- [Holtzman et al.: The curious case of neural text degeneration (2019)](https://arxiv.org/abs/1904.09751): top-p sampling
- [Guo et al.: On calibration of modern neural networks (2017)](https://arxiv.org/abs/1706.04599): ECE and temperature scaling
- [Power et al.: Grokking (2022)](https://arxiv.org/abs/2201.02177): generalization long after overfitting
- [Nanda et al.: Progress measures for grokking via mechanistic interpretability (2023)](https://arxiv.org/abs/2301.05217): the Fourier circuit and the restricted loss; lessons 07.11 to 07.14 follow the setup of their [reference implementation](https://github.com/mechanistic-interpretability-grokking/progress-measures-paper)
- [Belinkov: Probing classifiers (2021)](https://arxiv.org/abs/2102.12452): what probes can and cannot show
- [Heimersheim and Nanda: How to use and interpret activation patching (2024)](https://arxiv.org/abs/2404.15255): clean, corrupted, and the metric
- [Yang et al.: Gated Delta Networks (2024)](https://arxiv.org/abs/2412.06464): the linear attention of the candidates
- [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) and [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B): the published configurations of the sizing

## A note on the recorded runs

This chapter makes no API calls. Its recordings are two training runs on a CPU: the documents model (`data/fixtures/07/docs-gpt.*`) and the modular-addition model with three seeds, a control without weight decay and a first recording with the initialization of GPT-2 (`grokking*.json`, weights only for seed 0). Each `.json` holds the config, the log and the machine; each `.npz` the final weights. The data are synthetic (the documents come from the course's generator) and marked so. `tests/test_model.py` and the checkpoint check that the code still reproduces the first steps of the logs; `scripts/train_chapter07.py` trains them again.
