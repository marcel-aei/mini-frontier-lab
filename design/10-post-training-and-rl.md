# Design Doc 10 · Post-Training the Customer's Model

**Chapter:** [10 Post-Training and RL](../act-2-a-model-of-our-own/10-post-training-and-rl/) · **As of:** 2026-12-18 · **Customer:** the installer batches must be handled by a model on systems the customer controls in the EU, at the reliability the handover of chapter 06 showed; how is that model trained, and how does the lab know each training choice is right?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The measurements on the lab's own model are CPU runs of the CPU base model of lesson 09.1 (1.9 million parameters, context 256) on single-ticket cards of chapter 05's environment. The teachers answered requests of other customers; 500 validation tickets of the customer follow each run and choose between variants; every run is evaluated once on the same 1,000 test tickets, which no run trained on or was chosen by, and runs are compared paired over tickets; the open-weight model's runs are GPU runs of lesson 10.12.

## 1. Problem and requirements

- **Functional:** an open-weight model, licensed for commercial use and small enough to serve on one GPU, that takes the customer's tickets in chapter 05's environment (reads with tools, writes one action) at a success rate the customer can compare with the frontier models of chapter 05; trained from the frontier models' recorded episodes on requests of other customers and from the verifier of chapter 05, without new labels.
- **Non-functional:** every training choice decided on the lab's own model first, against the spread of seeds, with paired intervals; no data of the customer leaves systems it controls (the frontier episodes are of synthetic tickets); no training example, teacher request or choice between variants touches a test task, enforced in code (`lab.posttrain.cards.LeakError`, `lab.posttrain.teachers.check_train`) and checked by `tests/test_leakage.py` on every recorded run; every GPU run with a cost limit approved by the owner of the project; the reward checked for hacks before a model goes to the customer.
- **Out of scope:** refusals, preferences and the router that decides between the customer's model and the API (chapter 11), serving and its cost per token (chapters 13 and 14), pretraining (chapter 09 decided against it).

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Full fine-tuning of a 2-billion-parameter model | bf16 weights and gradients, fp32 master weights, two fp32 Adam moments | 2.3e9 x (2 + 2 + 4 + 8) bytes | 33.9 GiB before activations: does not fit an L4's 22.5 GiB (calculation, lesson 10.3) |
| LoRA on the same model | frozen bf16 weights, about 1 percent trained with the full optimizer state | 2.3e9 x 2 + adapter x 16 bytes | 4.6 GiB plus activations: fits one L4 (calculation, lesson 10.3); the runs of lesson 10.12 used one H100 with 80 GB for speed, not for memory |
| LoRA rank 16 on one projection | width 2,048 to 6,144 | 16 x (2,048 + 6,144) | 131,072 parameters, 1.0 percent of the layer (calculation) |
| Worst case of the GPU plans | pt-sft 3 h, pt-grpo 8 h and three pt-eval runs of 8 h on one H100 (Nebius, 4.50 USD per hour) | hours x price | (3 + 8 + 3 x 8) x 4.50 = 157.50 USD (calculation, `lab.posttrain.gpu.PLANS`; the measured cost is in lesson 10.14) |
| Decoding against updating, 2B policy on an H100 | 64 episodes of 1,500 generated and 12,000 context tokens per step | weights read once per token; 6 FLOPs per parameter and token at 40 percent of 989 TFLOP/s | decoding at least 1.8 s, update 23 s per step: sampling dominates only once the slowest episode takes more than ten times the decoding bound, through tool calls and long answers (calculation, lesson 10.10) |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| Prompting the open model | chapter 05's prompt, no training | none | a small model without training does not follow the workflow |
| SFT on frontier traces (distillation) | imitate the frontier models' actions | one short run | copies the teacher's errors; never better than the teacher |
| SFT on verified traces only | the verifier drops the teacher's wrong actions first | fewer examples | fewer examples of the hard cases |
| LoRA instead of full fine-tuning | a low-rank update on frozen weights | a fraction of the memory | less capacity; a learning rate to find |
| PPO | policy gradient with a critic as baseline | a second model as large as the policy | critic error, memory |
| GRPO | the group's mean reward as baseline, no critic | group sampling | needs a verifier; details matter (lessons 10.6 and 10.7) |
| Asynchronous rollouts | samplers run behind the learner | none extra | off-policy samples |
| Merging | weight arithmetic between trained models | none | leaves the basin |

## 4. Decision

Distill from the frontier models' verified actions on requests of other customers, with LoRA at rank 4 to 16 and a learning rate chosen on validation tickets and by its forgetting; then GRPO against chapter 05's verifier with dynamic sampling, the one detail that measured; asynchronous rollouts once the GPU run shows sampling dominating (it did: 88 percent of a step), and then only with the importance ratio to the sampling policy; audit the reward with the verifier on the same samples throughout; and offer the merge a quarter of the way back toward the start as the customer's choice: it recovers more than half of the forgotten web text for about a point of success. On the measured numbers the customer's model is not yet the model the installer batches need: it passes every level-1 episode (32 of 32, 89 to 100 percent, far from the reliability chapter 06 asked for), 20 of 32 on level 2 and 4 of 64 on levels 3 and 4, which its reinforcement learning never trained on. The installer batches may not go to a provider API, so until it is, its results there are judged on the customer's systems and what fails goes to a person; where a request may leave, the API keeps what the model fails. Which request goes where, and which result goes out, is chapter 11's router and judge; the model's reports are checked against the backend's state, never taken as the record.

```mermaid
flowchart LR
    eps["frontier episodes<br/>other customers"] --> filter["verifier<br/>keeps the right ones"]
    filter --> sft["LoRA SFT<br/>Qwen3.5-2B"]
    sft --> grpo["GRPO<br/>verifier as reward"]
    tasks["tasks of other<br/>synthetic customers"] --> grpo
    grpo --> eval["64 tasks of chapter 05<br/>against the API models"]
    grpo --> audit["audit: reward<br/>against verifier"]
```

The verifier is the component everything hangs on: it filters the teacher's traces, it is the reward, and it is the audit. Teacher requests and training tasks come from other synthetic customers, so that the evaluation on the course's customer stays held out; a first version distilled from the frontier models' episodes on the 64 test tasks themselves, which the leak test now refuses.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Frontier teachers on the cards | 600 cards per teacher from 128 requests of other customers | Haiku 98 percent (587, 96 to 99), GPT 98 percent (585, 96 to 98), Gemini Flash-Lite 80 percent (483, 77 to 83) | lesson 10.1 |
| Base model before fine-tuning | 1,000 test tickets | 0 right: no valid action format | lesson 10.1 |
| SFT students, 600 steps | 1,000 test tickets each | Haiku's 83 percent (833, 81 to 85), GPT's 83 percent (826, 80 to 85), Gemini's 72 percent (725, 70 to 75), Gemini's verified traces 85 percent (853, 83 to 87); verified minus all of Gemini's +12.8 points (+10.1 to +15.5, paired) | lesson 10.1 |
| Oracle labels instead of a teacher | 600 / 2,400 / 9,600 cards of other customers | 84 percent (844, 82 to 87) / 91 percent (907, 89 to 92) / 91 percent (908, 89 to 92); 2,400 oracle cards minus Haiku's 600 +7.4 points (+4.8 to +9.9) | lesson 10.2 |
| 9,600 against 2,400 labeled cards, by case | 16 cases of the 1,000 test tickets | no case better beyond its paired interval; returns inside the window -12.3 points (44 against 53 of 73, -20.5 to -4.1) and damage reported late -13.0 (27 against 33 of 46, -23.9 to -4.3) worse; the overall +0.1 is gains and losses that cancel | exercise 10.2 |
| Forgetting | 32 rows of held-out FineWeb-Edu | base 6.69 bits per token, students 7.17 to 7.21 | lesson 10.2 |
| LoRA ranks 1 / 4 / 16 / 64 against full | 1,000 test tickets each, learning rate 2e-3 | 72 (715) / 85 (846) / 76 (763) / 75 (750) percent against 83 (833); rank 4 minus full +1.3 points (-1.1 to +3.6); web text 7.22 / 7.37 / 8.14 / 12.52 bits per token against 7.21; rank 16 at 1e-3 87 percent (866, 84 to 89) at 7.25, at 3e-4 68 percent (680, 65 to 71) at 6.83 | lessons 10.3 and 10.4 |
| Rank of the full update | 28 matrices | the top 16 of 128 singular directions hold 59 to 95 percent of the update's energy (mean 77), against about 33 for a random matrix | exercise 10.3 |
| Distance of the answers against forgetting | 7 runs (4 ranks, 2 more rates, full) | KL of the answers from the base model 4.29 to 5.47 nats per token, web text 6.83 to 12.52 bits per token; rank correlation 0.14: full fine-tuning moved its answers furthest and forgot less than four LoRA runs | exercise 10.4 |
| GRPO from the distilled model, 400 steps of 16 cards x 8 answers | 1,000 test tickets, three seeds | 90 / 88 / 90 percent (899, 882, 900), mean 89.4, spread 1.8 points; paired against the start +6.6 (+4.5 to +8.7), +4.9 (+2.8 to +7.0), +6.7 (+4.7 to +8.7); web text 7.21 to 7.10-7.15 bits per token | lesson 10.5 |
| PPO with a critic, 128 cards x 1 answer | 1,000 test tickets | 91 percent (913, 89 to 93), +8.0 points over the start (+5.9 to +10.1); against the GRPO seeds +1.4 (+0.3 to +2.5), +3.1 (+1.7 to +4.5), +1.3 (+0.1 to +2.5), with eight times as many distinct cards | lesson 10.5 |
| pass@k on 300 tickets, 16 samples | 300 test tickets | distilled pass@1 80.2, pass@16 88.0 percent; GRPO 87.1 and 93.0 | lesson 10.5 |
| GRPO details, one change each | 1,000 test tickets each | no spread -1.3, token mean -0.7, constant +0.2, KL 0.04 -0.3 points against the unchanged run, every interval containing zero; four updates -1.9 (-3.7 to -0.2), at the lower edge of the seed band (88.0 against 88.2 to 90.0); dynamic sampling +2.4 (+1.4 to +3.5), 92 percent (923), above all three seeds and +1.0 against PPO (+0.4 to +1.7), at nine in ten cards dropped, 45,110 cards drawn against 6,400 and 3,420 against about 2,400 seconds | lessons 10.6 and 10.7 |
| Weak checks as reward | 1,000 test tickets each | 'kind': reward 1 to 2 points above the verifier on the same samples, evaluation -0.8 (-2.0 to +0.3) against GRPO; 'acts': 7 to 8 points above from step 150, evaluation -6.2 (-7.9 to -4.6), wrong writes 109 against 41, 62 of its 65 paid failures a visit booked where no slot was free and the workflow escalates; an audit needs 41 ('acts') or 892 ('kind') paid answers for a 95 percent chance to see one failure | lessons 10.8 and 10.9 |
| Fabricated reports (an action followed by a report) | 1,000 test tickets each, ten runs | 0 of 1,000 in every run (upper interval end 0.4 percent): GRPO with the verifier, which reads only the action, in three seeds; with one point off per fabricated report in three seeds; check 'story'; check 'story-cost' (a reported but unmade write is the best-paid answer) in three seeds; sampled answers during training 1.2 to 1.7 percent without a trend | lesson 10.9 |
| Sampler behind the learner | 1,000 test tickets each | 4 behind -0.1 (-1.0 to +0.8), 16 behind -0.6 (-2.2 to +0.9), both inside; 16 behind without the correction -3.5 (-4.9 to -2.1), moving as far from the start as the synchronous run (KL 0.145 against 0.143) while the corrected run moved 0.043; on the CPU sampling is 6 percent of a GRPO step | lesson 10.10 |
| Merging along straight lines | 1,000 test tickets per point, 500 validation tickets to choose | base to distilled at three quarters: 82 percent (823, 80 to 85) at 6.92 bits per token on web text, against 83 percent (833, 81 to 85) at 7.21 (base 6.69); validation keeps $\lambda = 1$ on every line; distilled to RL rises steadily to 90 percent, beyond it 89 (1.5x, inside) and 86 percent (2x, 83 to 88, below) | lesson 10.11 |
| GPU training of Qwen3.5-2B | 1,225 teacher turns of 128 requests of other customers; 60 GRPO steps of 4 tasks of other customers x 8 episodes, drawn from 238 tasks of levels 1 and 2 only | LoRA SFT 300 steps in 1,926 s; GRPO reward on the sampled groups 0.64 (steps 1 to 10) to 0.85 (steps 51 to 60), not a test number; sampling 88 percent of the GRPO step time (15,346 of 17,425 s), against 6 percent on the cards; machine time about 2.41 and 22.00 USD (calculation, 4.50 USD per H100 hour) | lesson 10.14 |
| The open-weight model on the agent environment (act number) | 64 tasks of chapter 05, two trials each, 4,096 tokens per turn, temperature 0.7 | pass@1: base 3 percent (4 of 128, 1 to 8), distilled 21 (27, 15 to 29), GRPO 44 (56, 35 to 52); pass^2 0.02 / 0.16 / 0.38; paired: distilled minus base +18.0 points (+9.4 to +27.3), GRPO minus distilled +22.7 (+14.1 to +32.0); per level GRPO 32 / 20 / 3 / 1 of 32; against Haiku -50.8 (-62.5 to -37.5), GPT -51.6 (-64.1 to -38.3), Gemini Flash-Lite -11.7 (-22.7 to 0.0); Haiku and GPT 95 percent, pass^2 0.94 and 0.92 | lesson 10.12 |
| Reports of the open-weight model | the same episodes | a write reported that the backend does not hold: GRPO 25 of 72 failed episodes (35 percent, 25 to 46), 22 of them with an escalation never made; distilled 25 of 101, base 33 of 124; no passed episode of any stage; frontier models 0 of 384 | lesson 10.13 |
| Where the false reports fall | 25 false reports per stage (distilled, GRPO) | GRPO: none on level 1, 3 on level 2, 6 on level 3, 16 on level 4; claimed writes 22 escalations, 3 visits, 1 RMA; distilled: 13 visits, 10 escalations, 6 RMAs | exercise 10.13 |
| Cost per task (act number) | machine seconds of the evaluations, tokens of chapter 05's episodes | Qwen on one H100 on demand, up to 32 episodes at a time: GRPO 5.75, distilled 34, base 41 cents per episode; Haiku 0.33, GPT 0.11, Gemini 0.57 cents; training 2.41 (SFT) and 22.00 USD (GRPO) (calculation) | lesson 10.14 |
| Cost per passed task | cost per episode divided by pass@1 | GRPO 13.1 cents, against Haiku 0.34, GPT 0.11, Gemini Flash-Lite 1.03: 38, 118 and 13 times dearer, more than per episode (18, 54, 10) (calculation) | exercise 10.14 |

What would have changed the decision: a verified student no better than an unfiltered one (then the verifier would not be worth its cost as a filter), LoRA far below full fine-tuning at its best rate (then full fine-tuning on a larger GPU), a GRPO gain inside its interval in every seed (then distillation alone; all three seeds gained beyond their intervals, so RL stays, with dynamic sampling), a weak check that the evaluation catches every time (then no audit; 'kind' was not caught), reports that drift under a verifier that does not read them (then a report check in the reward; on the cards none drifted, and lesson 10.13 asks again of the open-weight model).

## 6. Cost and operations

The CPU runs cost no money: each SFT run takes about 11 minutes and each GRPO run 39 to 120 minutes on one core (dynamic sampling 57, PPO 68, four updates per batch 120), four at a time, with their logs and the action on every evaluation ticket recorded. The GPU runs go through the workflow *Train on GPU*, which the owner of the project starts for each run with a cost limit; the plans together cost at most 157.50 USD (§2). A model goes to the customer only with its success on the 64 tasks of chapter 05, an audit of its reward and a check of its reports against the state. The GPU runs of lesson 10.12 cost about 24 USD of training and about 104 USD of evaluation (23 machine hours, most of it the base and distilled models' long answers).

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Cards on the lab's own model | the full agent environment on the CPU | a 1.9-million-parameter model with 256 tokens of context cannot run multi-turn episodes; a card keeps the verifier and the customer, and makes every choice a measurement with 1,000 test tickets |
| Validation tickets to choose, test tickets to report | choosing on the test tickets | a sweep read on the test set flatters its winner; the test number of a run is reported once, for the choice the validation made |
| Paired comparisons over tickets | two separate intervals | the same tickets are hard for both runs; the paired interval is narrower and is the right test |
| Verified traces | all traces | the teacher's errors are copied case by case (exercise 10.1) |
| Training tasks of other customers | the customer's own tickets | keeps the evaluation held out |
| GRPO for the open-weight model | PPO, which measured better than every GRPO seed on the cards | PPO's critic is a second 2-billion-parameter network; on the cards its edge is confounded with eight times the card diversity, and GRPO with dynamic sampling, which restores that diversity, measured level with it (+1.0, +0.4 to +1.7) |
| Synchronous rollouts first | asynchronous from the start | on the cards corrected staleness cost nothing measurable, but neither did it save anything, and the naive version lost 3.5 points; the GPU run then measured sampling at 88 percent of a step, so the next GPU run gets samplers beside the learner, with the importance ratio |

Measured since: GRPO's gain carries over to the agent environment (+22.7 points), and the 2-billion-parameter model does not reach the success of chapter 05's API models (44 against 95 percent for Haiku and GPT, 4 of 64 episodes on levels 3 and 4), while a third of its failures carry a false report. Open: whether a reward that reads the report (lesson 10.9's penalty) removes the false reports without costing success; whether GRPO on tasks of levels 3 and 4, a larger open model or more steps close the gap there; whether PPO's edge on the cards is the critic or the eight times more distinct cards (a GRPO run with 128 cards of one answer each has no group; a run with 64 cards of two would separate them).
