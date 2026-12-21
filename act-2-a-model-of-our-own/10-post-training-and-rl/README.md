# Chapter 10 · Post-Training and RL

**Act II · A Model of Our Own** · 14 lessons, 1 build session, 14 exercises, 1 checkpoint · branch `stage/10-post-training-and-rl`

## The customer's problem

The installer batches of chapter 06 must stay on systems the customer controls in the EU, which no provider API meets, and the handover showed what reliability the workflow needs. Chapter 09 answered the first half of the customer's decision with a calculation: pretraining a model of useful size costs millions, so the lab post-trains an open-weight model, and keeps its own small model as the test bench on which every training choice is first measured. This chapter delivers the second half. It turns a base model into one that takes the customer's tickets, on the environment and with the verifier that chapter 05 built from the customer's workflows.

## The problem

A base model continues text; it does not answer a ticket with an action. Two signals can teach it to. A *label* says what the right answer is, and supervised fine-tuning imitates it: here the labels are the actions of frontier models on requests of other customers in chapter 05's environment, so fine-tuning is distillation, and the student copies whatever the teacher does, its errors included. A *verdict* says only whether an answer was right, and reinforcement learning raises the probability of what was judged right: here the verdict is chapter 05's verifier, so the lab can train on tickets nobody labeled, as long as the verifier is right. Each signal has its failure: a student is never better than what it copies, and a policy optimizes the check, not the intention behind it.

In the course's loop (eval, verifier, environment, training, eval again), this chapter is where the loop closes: the environment from Act I becomes the training signal, and the eval of chapter 05 measures the result.

## What the lab can do afterwards

Distill a frontier model into a small one with a loss on the answer only, filter the teacher's traces through a verifier, and measure what the fine-tuning costs the model's pretraining; train a low-rank update instead of the full weights and say what rank and learning rate cost; run PPO and GRPO on the same samples and say what the critic buys; measure each published detail of GRPO against the spread of three seeds; find a reward hack by an audit before the customer does; run sampling and learning at the same time with an importance ratio; and mix trained models by their weights. The same pipeline then post-trains an open-weight model on the full agent environment of chapter 05.

```mermaid
flowchart LR
    traces["frontier traces<br/>other customers"] --> sft["SFT<br/>distillation"]
    verifier["verifier<br/>of chapter 05"] --> sft
    base["CPU base model<br/>of lesson 09.1"] --> sft
    sft --> lora["LoRA<br/>rank, learning rate"]
    sft --> rl["PPO and GRPO<br/>verifier as reward"]
    verifier --> rl
    rl --> details["GRPO details<br/>hacking, async"]
    rl --> merge["merging"]
    sft --> qwen["open-weight model<br/>on the agent env"]
    rl --> qwen
```

## Prerequisites

Chapter 05 (tasks, verifier and environment), chapter 07 (the GPT, log-probabilities and the cache), chapter 09 (the CPU base model of lesson 09.1) and the statistics of chapters 05 and 06. No API key. Every lesson runs on a CPU from the recordings; the training runs on the lab's own model are CPU runs that `scripts/train_chapter10.py` repeats, and the open-weight runs of lessons 10.12 to 10.14 were trained on a GPU with the workflow *Train on GPU*.

## Two tracks

The lab's own model has 1.9 million parameters and a context of 256 tokens; it cannot run chapter 05's multi-turn agent episodes. It gets a *card*: one ticket of chapter 05's environment as text, with what the tools would have returned already filled in, and answers with one action that the same verifier checks (`lab.posttrain.cards`). On cards, every training choice is a CPU run. Its teachers answered requests of other customers; 500 validation tickets of the customer follow the run and choose between its variants, and 1,000 test tickets, never trained on and never used to choose, give the final number. Two runs compare paired on the same test tickets. The open-weight model (Qwen3.5, Apache 2.0) runs the full environment of chapter 05 through the same `LLMClient` interface as the frontier models; lesson 10.12 trains it with the choices the cards selected. A word on names: the teachers and the models the customer's model is compared with are the three API models that chapter 05 recorded, Haiku, GPT Luna and Gemini Flash-Lite. Chapter 06.3 calls them the providers' small models, against their large frontier models; this chapter calls their recordings frontier traces because they come from rented frontier providers, and measures against them because they are what the customer runs today.

## Lessons

### Supervised fine-tuning on the cards

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 10.1 | [Distillation from Three Teachers](lessons/01-distillation-from-three-teachers.ipynb) | What does a small model copy from a teacher's actions? | 83 percent from Haiku or GPT; a weak teacher filtered by the verifier does as well |
| 10.2 | [Labels without a Teacher](lessons/02-labels-without-a-teacher.ipynb) | Are the verifier's labels worth as much as a teacher's, and what does fine-tuning cost? | More: 91 percent from 2,400 cards; every student forgets half a bit per token of web text |
| 10.3 | [LoRA: Rank against Full Fine-Tuning](lessons/03-lora-rank-against-full-fine-tuning.ipynb) | How small can a low-rank update be, and why does the customer's model need one? | Rank 4 matches full fine-tuning; only LoRA fits Qwen3.5-2B's training on an L4 (calculation) |
| 10.4 | [What LoRA Forgets](lessons/04-what-lora-forgets.ipynb) | Does LoRA forget less than full fine-tuning? | Not by itself: the learning rate sets the size of the update as much as the rank |

### Reinforcement learning on the cards

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 10.5 | [From PPO to GRPO](lessons/05-from-ppo-to-grpo.ipynb) | What does learning from the verifier's verdict add to distillation? | From 83 to 88-90 percent in every GRPO seed, mostly by sharpening; PPO with a critic 91 percent at a second network's cost |
| 10.6 | [The Group's Spread and the Token Average](lessons/06-the-groups-spread-and-the-token-average.ipynb) | Do the published variants of GRPO's weighting help? | None is a measured improvement: all three end inside the band of three seeds |
| 10.7 | [Groups without Signal](lessons/07-groups-without-signal.ipynb) | Which change to what the update gets makes a difference? | Dynamic sampling: 92 percent, above every seed and level with PPO, without a critic |
| 10.8 | [Reward Hacking](lessons/08-reward-hacking.ipynb) | What happens when GRPO trains against a check weaker than the verifier? | The reward rises while the verdict does not: 6.2 points below the honest run, with 109 wrong writes against 41 |
| 10.9 | [Audits and Invented Reports](lessons/09-audits-and-invented-reports.ipynb) | How many paid answers must an audit read, and does an unread report drift? | 41 to find the wide hack, 892 for the narrow one; on the cards, no report drifted |
| 10.10 | [Asynchronous Rollouts](lessons/10-asynchronous-rollouts.ipynb) | Can the sampler run behind the learner? | Sixteen updates behind with the importance ratio, at no measurable cost; without it, 3.5 points lost |
| 10.11 | [Merging Models](lessons/11-merging-models.ipynb) | What does mixing the weights of two models keep? | Every point is a working model; the merge buys back web text, not tickets |

### The customer's model

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 10.12 | [The Customer's Model on the Suite](lessons/12-the-customers-model-on-the-suite.ipynb) | How reliable is Qwen3.5-2B after distillation and GRPO on the customer's suite? | 3, then 21, then 44 percent pass@1; every level-1 task, 51 points below Haiku and GPT |
| 10.13 | [What the Model Reports](lessons/13-what-the-model-reports.ipynb) | Does the model's final message match what it did? | Not in a third of its failures: it reports writes the backend does not hold; no API model does |
| 10.14 | [What a Task Costs](lessons/14-what-a-task-costs.ipynb) | Is the customer's model cheaper per task than the API models? | No: 5.75 cents per episode against 0.11 to 0.57 cents, at this load (calculation) |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 10.15 | [Build: The Post-Training Stack](lessons/15-build-the-post-training-stack.py) | How is the post-training stack built? | `lab.posttrain` in six commits, accepted against the recorded runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 10.1 | Whether a student copies its teacher's errors or only its error rate, predicted, then measured case by case | [`ex01_copied_errors.py`](solutions/ex01_copied_errors.py) |
| 10.2 | Whether four times as many labeled cards win or lose any case, paired case by case | [`ex02_more_labels.py`](solutions/ex02_more_labels.py) |
| 10.3 | How much of a full fine-tune's update lies in its top 16 singular directions, predicted, then measured | [`ex03_update_rank.py`](solutions/ex03_update_rank.py) |
| 10.4 | Whether the KL of the answers from the base model orders the runs as their forgetting does | [`ex04_kl_and_forgetting.py`](solutions/ex04_kl_and_forgetting.py) |
| 10.5 | How many tickets the distilled model never gets right in 16 samples, and whether GRPO solves any of them | [`ex05_unreachable.py`](solutions/ex05_unreachable.py) |
| 10.6 | Which kind of request GRPO improves, and whether the token average changes it | [`ex06_length_and_kind.py`](solutions/ex06_length_and_kind.py) |
| 10.7 | How many cards dynamic sampling drew per step, and how much of the extra time it explains | [`ex07_cards_per_step.py`](solutions/ex07_cards_per_step.py) |
| 10.8 | When the evaluation catches each hack, and how much of the hole a slot check closes | [`ex08_audit.py`](solutions/ex08_audit.py) |
| 10.9 | Whether the sampled reports drift in any run, and how many answers an audit of them needs | [`ex09_report_audit.py`](solutions/ex09_report_audit.py) |
| 10.10 | How far the policy moves in 16 updates, from the recorded KL | [`ex10_lag.py`](solutions/ex10_lag.py) |
| 10.11 | Which failures the half-way merge of base and distilled model makes | [`ex11_half_merge.py`](solutions/ex11_half_merge.py) |
| 10.12 | Where the trained model's gap to the best API model is largest, in pass@1 and in pass^2, and how many tasks it always or never passes | [`ex12_customer_model.py`](solutions/ex12_customer_model.py) |
| 10.13 | On which levels the trained model's false reports fall and what they claim, against the distilled model | [`ex13_false_reports.py`](solutions/ex13_false_reports.py) |
| 10.14 | What a passed task costs each model, and the trained model's factor against each API model | [`ex14_cost_per_passed_task.py`](solutions/ex14_cost_per_passed_task.py) |

```bash
make exercises CHAPTER=10
```

## Interview exercise (without AI)

A linear layer maps width 2,048 to 6,144: how many parameters does a LoRA update of rank 16 train, and what share of the layer is that? Full fine-tuning of a 2-billion-parameter model with AdamW in mixed precision keeps bf16 weights and gradients, fp32 master weights and two fp32 moments: how many GB before activations, does it fit on a 24 GB L4, and what does LoRA need instead with 1 percent of the parameters trained? A group of eight answers gets the rewards 1, 1, 1, 0, 0, 0, 0, 0: what are GRPO's advantages of a right and a wrong answer, with and without the division by the sample standard deviation? On one card 2 of 16 samples are right: what are pass@1 and pass@4 by the unbiased estimator? With PPO's clip of 0.2, what do an answer with advantage +1 at ratio 1.5 and one with advantage -1 at ratio 0.5 contribute to the objective and to its gradient? Reference solution: [`solutions/interview_post_training.py`](solutions/interview_post_training.py).

## The next question

The customer's model now takes tickets, and the chapter measured how well: it passes every single-ticket task and few of the batches, 44 percent of the suite against 95 for Haiku and GPT, and a third of its failed episodes end with a report of a write it never made. It is not yet the model the installer batches need, and those may not go to an API: until it is, whatever it gets wrong there has to be caught and handed to a person. Where the API may be used, it can take part of the traffic, if something decides which part. Either way its results have to be judged before they go out, and its reports checked against the state. Nor has it been asked what it must refuse. A model trained to act on every ticket will also act on a request it should decline, and a model trained to decline will decline what it should do. The chat app does not yet know which requests to send to the customer's model and which to the API, nor which results may go out. Chapter 11 trains the model on preferences instead of verdicts, measures refusal and over-refusal, looks inside it for the direction that decides a refusal, and builds the router and the judge as calibrated decision models.

## Design doc

[design/10-post-training-and-rl.md](../../design/10-post-training-and-rl.md): how the customer's model is post-trained, which choices the measurements on the lab's model selected, and the evidence for each.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the loss is on the answer only, the cached sampler equals recomputation, LoRA starts at the base model and merges exactly, the clipped loss has no gradient beyond the clip, distillation beats the base model and RL holds the distilled model's success with paired intervals, a weak check's hack is visible to the verifier, the verifier does not read the report while no run's reports drift from the action on the cards, and the customer's model gains at every stage on chapter 05's suite.

```bash
make checkpoint CHAPTER=10
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/posttrain/cards.py` | the single-ticket cards of chapter 05's environment, their verifier, the frontier teachers' actions |
| `src/lab/posttrain/policy.py` | batches with a loss mask, log-probabilities, sampling with the cache and shared prompts |
| `src/lab/posttrain/lora.py` | the low-rank update, its merge and its count |
| `src/lab/posttrain/train.py` | SFT, GRPO and PPO with their variants, the evaluation, the recorded runs |
| `src/lab/posttrain/runs.py` | the plan of every recorded CPU run |
| `src/lab/posttrain/merge.py` | merging by weight arithmetic |
| `src/lab/posttrain/examples.py` | the measurements of the chapter, paired over tickets |
| `src/lab/posttrain/hf.py` | an open-weight model as an `LLMClient` for chapter 05's environment |
| `src/lab/posttrain/agent.py` | SFT examples from the frontier episodes, training tasks of other customers |
| `src/lab/posttrain/gpu.py` | the GPU plans and batched rollouts in the environment |
| `scripts/train_chapter10.py` | trains the recorded CPU runs again |
| `scripts/merge_chapter10.py` | records the merges of lesson 10.11 |
| `scripts/posttrain_gpu.py` | the GPU runs, started by the workflow *Train on GPU* (`docs/gpu-providers.md`) |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Hinton et al.: Distilling the knowledge in a neural network](https://arxiv.org/abs/1503.02531) and [Ouyang et al.: Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155): distillation, and SFT plus PPO as classical RLHF
- [Hu et al.: LoRA](https://arxiv.org/abs/2106.09685) and [Biderman et al.: LoRA learns less and forgets less](https://arxiv.org/abs/2405.09673): the low-rank update and its trade
- [Schulman et al.: Proximal policy optimization](https://arxiv.org/abs/1707.06347) and [Schulman et al.: Generalized advantage estimation](https://arxiv.org/abs/1506.02438): the clipped objective and the critic
- [Shao et al.: DeepSeekMath](https://arxiv.org/abs/2402.03300) and [DeepSeek-R1](https://arxiv.org/abs/2501.12948): GRPO and RL from verifiable rewards
- [Liu et al.: Understanding R1-Zero-like training (Dr. GRPO)](https://arxiv.org/abs/2503.20783) and [Yu et al.: DAPO](https://arxiv.org/abs/2503.14476): the details of lessons 10.6 and 10.7
- [Yue et al.: Does reinforcement learning really incentivize reasoning capacity beyond the base model?](https://arxiv.org/abs/2504.13837) and [Chen et al.: Evaluating large language models trained on code](https://arxiv.org/abs/2107.03374): pass@k and its estimator
- [Gao et al.: Scaling laws for reward model overoptimization](https://arxiv.org/abs/2210.10760) and [Skalse et al.: Defining and characterizing reward hacking](https://arxiv.org/abs/2209.13085): reward hacking
- [Noukhovitch et al.: Asynchronous RLHF](https://arxiv.org/abs/2410.18252): off-policy samples and their correction
- [Wortsman et al.: Model soups](https://arxiv.org/abs/2203.05482), [Ilharco et al.: Editing models with task arithmetic](https://arxiv.org/abs/2212.04089) and [Yadav et al.: TIES-merging](https://arxiv.org/abs/2306.01708): merging by weights
- [RLHF Book](https://rlhfbook.com/): derivations that do not fit into a lesson
