# Design Doc 10 · Post-Training the Customer's Model

**Chapter:** [10 Post-Training and RL](../act-2-a-model-of-our-own/10-post-training-and-rl/) · **As of:** 2026-12-12 · **Customer:** the installer batches must be handled by a model on systems the customer controls in the EU, at the reliability the handover of chapter 06 showed; how is that model trained, and how does the lab know each training choice is right?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The measurements on the lab's own model are CPU runs of chapter 09's base model (1.9 million parameters, context 256) on single-ticket cards of chapter 05's environment, each evaluated on the same 1,000 fresh tickets of the customer and compared paired over tickets; the open-weight model's runs are GPU runs of lesson 10.8.

## 1. Problem and requirements

- **Functional:** an open-weight model, licensed for commercial use and small enough to serve on one GPU, that takes the customer's tickets in chapter 05's environment (reads with tools, writes one action) at a success rate the customer can compare with the frontier models of chapter 05; trained from the frontier models' recorded episodes and from the verifier of chapter 05, without new labels.
- **Non-functional:** every training choice decided on the lab's own model first, against the spread of seeds, with paired intervals; no data of the customer leaves systems it controls (the frontier episodes are of synthetic tickets); every GPU run with a cost limit approved by the owner of the project; the reward checked for hacks before a model goes to the customer.
- **Out of scope:** refusals, preferences and the router that decides between the customer's model and the API (chapter 11), serving and its cost per token (chapters 13 and 14), pretraining (chapter 09 decided against it).

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Full fine-tuning of a 2-billion-parameter model | bf16 weights and gradients, fp32 master weights, two fp32 Adam moments | 2e9 x (2 + 2 + 4 + 8) bytes | 32 GB before activations: does not fit an L4's 24 GB (calculation) |
| LoRA on the same model | frozen bf16 weights, about 1 percent trained with the full optimizer state | 2e9 x 2 + 2e7 x 16 bytes | about 4.3 GB plus activations: fits one L4 (calculation) |
| LoRA rank 16 on one projection | width 2,048 to 6,144 | 16 x (2,048 + 6,144) | 131,072 parameters, 1.0 percent of the layer (calculation) |
| Worst case of the GPU plans | pt-smoke 1 h, pt-sft 3 h, pt-grpo 8 h on one L4 (g2-standard-8, Spot, europe-west4, 0.54 USD per hour) | hours x price | 0.54 + 1.62 + 4.32 = 6.48 USD (calculation, `lab.posttrain.gpu.PLANS`) |
| Decoding against updating, 2B policy on an H100 | 64 episodes of 1,500 generated and 12,000 context tokens per step | weights read once per token; 6 FLOPs per parameter and token at 40 percent of 989 TFLOP/s | decoding at least 1.8 s, update 23 s per step: sampling dominates only once the slowest episode takes ten times the decoding bound or more, through tool calls and long answers (calculation, lesson 10.6) |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| Prompting the open model | chapter 05's prompt, no training | none | a small model without training does not follow the workflow |
| SFT on frontier traces (distillation) | imitate the frontier models' actions | one short run | copies the teacher's errors; never better than the teacher |
| SFT on verified traces only | the verifier drops the teacher's wrong actions first | fewer examples | fewer examples of the hard cases |
| LoRA instead of full fine-tuning | a low-rank update on frozen weights | a fraction of the memory | less capacity; a learning rate to find |
| PPO | policy gradient with a critic as baseline | a second model as large as the policy | critic error, memory |
| GRPO | the group's mean reward as baseline, no critic | group sampling | needs a verifier; details matter (lesson 10.4) |
| Asynchronous rollouts | samplers run behind the learner | none extra | off-policy samples |
| Merging | weight arithmetic between trained models | none | leaves the basin |

## 4. Decision

Distill from the frontier models' verified actions with LoRA, then GRPO against chapter 05's verifier with the variants that the cards showed to matter, with asynchronous rollouts where sampling dominates; audit the reward with the verifier on the same samples throughout.

```mermaid
flowchart LR
    eps["frontier episodes<br/>of chapter 05"] --> filter["verifier<br/>keeps the right ones"]
    filter --> sft["LoRA SFT<br/>Qwen3.5-2B"]
    sft --> grpo["GRPO<br/>verifier as reward"]
    tasks["tasks of other<br/>synthetic customers"] --> grpo
    grpo --> eval["64 tasks of chapter 05<br/>against frontier models"]
    grpo --> audit["audit: reward<br/>against verifier"]
```

The verifier is the component everything hangs on: it filters the teacher's traces, it is the reward, and it is the audit. The training tasks come from other synthetic customers, so that the evaluation on the course's customer stays held out.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Frontier teachers on the cards | 592 cards from chapter 05's episodes per teacher | Haiku 99 percent (586, 98 to 100), GPT 99 percent (586, 98 to 100), Gemini Flash-Lite 83 percent (493, 80 to 86) | lesson 10.1 |
| Base model before fine-tuning | 1,000 tickets | 0 right: no valid action format | lesson 10.1 |
| SFT students, 600 steps | 1,000 tickets each | Haiku's 88 percent (881, 86 to 90), GPT's 89 percent (894, 87 to 91), Gemini's 81 percent (808, 78 to 83), Gemini's verified traces 88 percent (884, 86 to 90); verified minus all of Gemini's +7.6 points (+5.2 to +10.0, paired) | lesson 10.1 |
| Oracle labels instead of a teacher | 600 / 2,400 / 9,600 cards | 86 percent (865, 84 to 88) / 91 percent (908, 89 to 92) / 91 percent (910, 89 to 93); 2,400 oracle cards minus Haiku's 592 +2.7 points (+0.6 to +4.8) | lesson 10.1 |
| Forgetting | 32 rows of held-out FineWeb-Edu | base 6.69 bits per token, students 7.09 to 7.36 | lesson 10.1 |
| LoRA ranks 1 / 4 / 16 / 64 against full | 1,000 tickets each, learning rate 2e-3 | 80 (802) / 87 (867) / 86 (865) / 85 (854) percent against 88 (881); rank 4 minus full -1.4 points (-3.1 to +0.4); web text 7.41 / 7.54 / 8.23 / 13.16 bits per token against 7.15 | lesson 10.2 |
| Rank of the full update | 21 matrices | the top 16 of 128 singular directions hold 65 to 95 percent of the update's energy (mean 80), against about 33 for a random matrix | exercise 10.2 |
| GRPO, PPO, variants, hacks, asynchronous rollouts, merges | 1,000 tickets each | pending: the CPU runs are being recorded | lessons 10.3 to 10.7 |
| The open-weight model on the agent environment | 64 tasks of chapter 05 | pending: the GPU runs | lesson 10.8 |

What would have changed the decision: a verified student no better than an unfiltered one (then the verifier would not be worth its cost as a filter), LoRA far below full fine-tuning at its best rate (then full fine-tuning on a larger GPU).

## 6. Cost and operations

The CPU runs cost no money: each SFT run takes about 12 minutes and each GRPO run about an hour on one core, four at a time, with their logs and the action on every evaluation ticket recorded. The GPU runs go through the workflow *Train on GCP*, which the owner of the project starts for each run with a cost limit; the plans together cost at most 6.48 USD (§2). A model goes to the customer only with its success on the 64 tasks of chapter 05 and an audit of its reward.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Cards on the lab's own model | the full agent environment on the CPU | a 1.9-million-parameter model with 256 tokens of context cannot run multi-turn episodes; a card keeps the verifier and the customer, and makes every choice a measurement with 1,000 tickets |
| Paired comparisons over tickets | two separate intervals | the same tickets are hard for both runs; the paired interval is narrower and is the right test |
| Verified traces | all traces | the teacher's errors are copied case by case (exercise 10.1) |
| Training tasks of other customers | the customer's own tickets | keeps the evaluation held out |

Open: how much of what GRPO adds on the cards carries over to the agent environment; whether a 2-billion-parameter model reaches the frontier models' success on the 64 tasks.
