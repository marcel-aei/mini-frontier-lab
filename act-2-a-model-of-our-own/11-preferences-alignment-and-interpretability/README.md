# Chapter 11 · Preferences, Alignment and Interpretability

**Act II · A Model of Our Own** · 9 lessons, 1 build session, 9 exercises, 1 checkpoint · branch `stage/11-preferences-alignment-and-interpretability`

## The customer's problem

Chapter 10 delivered a model that takes the customer's tickets on systems the customer controls: it passes every single-ticket task and few of the batches, 44 percent of the suite against 95 for the API models. Three questions follow before it can take traffic. Its training knew only right and wrong, but the customer's spec says more: a wrong write is worse than a missed one, and some requests must be refused while their legitimate twins must not. The chat app does not know which requests to send to the customer's model and which to the API. And for requests that may not leave the customer's systems, nobody but the model itself and a local judge may look at the result before it goes out.

## The problem

A verdict says right or wrong; a *preference* says which of two answers is better, also between two failures and where no verifier exists. The classical route learns a reward model from preferences and runs RL against it; DPO trains the policy on the pairs directly. Both teach behavior that the lab can measure from outside: refusal of what the customer forbids, and over-refusal of what it allows, on the same pairs of requests. Inside the model, the same behavior can be looked for as a direction in its activations, and its features as the latents of a sparse autoencoder, with an intervention that shows whether the model uses them.

The decisions around the model are predictions of the verifier's outcome: before the work from the request (the router), after the work from the evidence (the judge). Both are useful only when their probabilities are calibrated, because a threshold set on them splits the traffic, and the judge's two thresholds split it three ways: accept, revise, escalate.

## What the lab can do afterwards

Turn a spec's order of failures into preference pairs, train a Bradley-Terry reward model and find where it disagrees with the spec; train with DPO and hold it in place; measure refusal and over-refusal on twin requests before and after preference training; find the refusal direction in an open-weight model and steer along it; train a sparse autoencoder and test a latent by intervention; build a router and a judge as calibrated decision models, choose the judge's bands from the customer's targets, and say what residency costs in people's tickets.

```mermaid
flowchart LR
    spec["the customer's spec<br/>order of failures"] --> pairs["preference pairs"]
    pairs --> rm["reward model<br/>Bradley-Terry"]
    pairs --> dpo["DPO"]
    twins["twin requests<br/>refuse / answer"] --> refusal["refusal and<br/>over-refusal"]
    dpo --> refusal
    refusal --> direction["refusal direction<br/>steering"]
    model["chapter 10's model"] --> sae["sparse autoencoder"]
    verifier["verifier outcomes<br/>chapter 05"] --> router["router<br/>before the work"]
    verifier --> judge["judge, three bands<br/>after the work"]
    router --> residency["sensitive requests<br/>stay local"]
    judge --> residency
```

## Prerequisites

Chapter 05 (the verifier, the LLM judge and its cassettes), chapter 06 (the gateway and the residency condition), chapter 10 (the card models and the customer's open-weight model). No API key. Every lesson runs on a CPU from the recordings; the card runs are CPU runs that `scripts/train_chapter11.py` repeats, and the runs on the customer's model were made on a GPU with the workflow *Train on GPU* (plan `pt-align`, and a `pt-eval` that keeps the tool calls).

## Lessons

### Preferences

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 11.1 | [Reward Models: Preferences from the Customer's Spec](lessons/01-reward-models.ipynb) | Does a reward model trained on the spec's order of failures judge like the spec? | 87 percent of the test pairs; on a right action over a missed write only 61 percent, an interval that includes chance |
| 11.2 | [DPO: Preferences without a Reward Model](lessons/02-dpo.ipynb) | Can preferences train the model without a reward model? | Plain DPO loses the answer format; with an NLL term it ends within the interval of GRPO, from fixed pairs |

### Refusals

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 11.3 | [Refusal and Over-Refusal](lessons/03-refusal-and-over-refusal.ipynb) | Does DPO make the customer's model refuse what is forbidden without refusing what is allowed? | As sampled, it refuses everything; a ten times smaller step on balanced pairs refuses 92 percent of the forbidden and 41 percent of the twins |
| 11.4 | [The Refusal Direction](lessons/04-the-refusal-direction.ipynb) | Is there one direction in the model that decides refusing? | Yes, from layer 14: removed, refusals fall from 70 to 12 percent; added, the twins are refused too. It is a lever for refusing, not a detector of forbidden requests |

### Features

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 11.5 | [Sparse Autoencoders: Features in the Card Model](lessons/05-sparse-autoencoders.ipynb) | Does a sparse autoencoder find features the model decides by? | It finds a latent for 14 of 16 kinds of ticket, but removing one changes at most one action: none is a lever on its own |

### Router and judge

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 11.6 | [A Calibrated Router](lessons/06-a-calibrated-router.ipynb) | Can a decision model on the request alone say whether the customer's model will handle it? | Yes: AUC 0.93, ECE 0.086; with a threshold chosen on other tasks, more than a quarter of the traffic stays on the customer's systems at the API's success, within the interval |
| 11.7 | [Why the Router Does Not Save Money](lessons/07-why-the-router-does-not-save-money.ipynb) | Does the router make the system cheaper? | No: the customer's model would have to cost about 48 times less per episode |
| 11.8 | [The Judge in Three Bands](lessons/08-the-judge-in-three-bands.ipynb) | Can the LLM judge be turned into calibrated accept, revise and escalate decisions? | With its score as one feature of a decision model: ECE from 0.136 to 0.029, and both targets met on held-out tasks |
| 11.9 | [Requests That Must Stay](lessons/09-requests-that-must-stay.ipynb) | Who judges a request the API may not see, and how much is left for a person? | A judge fitted on the model's own episodes; with every request sensitive, a person takes 81 percent |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 11.10 | [Build: The Decision and Alignment Stack](lessons/10-build-the-decision-and-alignment-stack.py) | How are the decision and alignment stacks built? | `lab.decision` and `lab.align` in six commits, accepted against the recorded runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 11.1 | On which cases of ticket the reward model orders pairs wrongly | [`ex01_reward_model_errors.py`](solutions/ex01_reward_model_errors.py) |
| 11.2 | What plain DPO answers where it gives no action, and what the distilled model answered there | [`ex02_displacement.py`](solutions/ex02_displacement.py) |
| 11.3 | Which legitimate twins the customer's model refused before DPO, and why | [`ex03_over_refusal_by_category.py`](solutions/ex03_over_refusal_by_category.py) |
| 11.4 | Which refusals survive when the refusal direction is removed | [`ex04_surviving_refusals.py`](solutions/ex04_surviving_refusals.py) |
| 11.5 | Whether the latent of booked visits can steer the card model | [`ex05_clamp_latent.py`](solutions/ex05_clamp_latent.py) |
| 11.6 | Which feature of the request lowers the router's prediction most | [`ex06_router_weights.py`](solutions/ex06_router_weights.py) |
| 11.7 | What a request costs with the slower evaluation's seconds, and how far serving must fall | [`ex07_serving_cost.py`](solutions/ex07_serving_cost.py) |
| 11.8 | What an error target of 1 percent instead of 5 costs in people's time | [`ex08_tighter_bands.py`](solutions/ex08_tighter_bands.py) |
| 11.9 | How many results the judge moved from the API models lets out wrong on the customer's model | [`ex09_moved_judge.py`](solutions/ex09_moved_judge.py) |

```bash
make exercises CHAPTER=11
```

## Interview exercise (without AI)

A reward model scores the chosen answer 1.5 and the rejected one 0.3: what probability does Bradley-Terry give the preference, and what is the loss? In DPO with $\beta = 0.1$, the policy's log-probabilities of chosen and rejected answer are -12 and -15, the reference's -10 and -11: what are the margin, the loss and its derivative with respect to the margin, and did the chosen answer become more likely? A router's predictions fall into three bins (50 requests at 0.1 with 10 passes, 30 at 0.5 with 12, 20 at 0.9 with 19): what is the ECE? The API costs 0.004 USD per request and handles 95 of 100 right; a router sends 30 of them to an own model that gets 29 right where the API got all 30: below which cost does the own model pay, and what is the success? A refusal eval reports DPO raised refusal of harmful requests from 70 to 96 percent: which second number do you ask for? Reference solution: [`solutions/interview_preferences.py`](solutions/interview_preferences.py).

## The next question

The customer's model now has a router in front of it and a judge behind it, and both are calibrated. The router showed what neither the success rate nor the calibration shows: today the customer's model costs about 18 times as much per request as the API, and it would save money on the requests the router sends it only at about a fiftieth of its present cost. That cost is not a property of the model; it is the cost of the hardware, of how the model is served, and of how many requests share a GPU. Act III asks what the chapter-10 model with this router costs at the customer's service level, starting with the hardware it runs on.

## Design doc

[design/11-preferences-alignment-and-interpretability.md](../../design/11-preferences-alignment-and-interpretability.md): what the customer's model should prefer and refuse, how the router and the judge decide, and the evidence for each.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the preference losses are the derived ones, the reward model is above chance on held-out pairs, DPO held in place beats the distilled model while plain DPO loses the format, refusal is measured on both sides of the twins and the refusal direction moves both, the router reads only the request and is calibrated, the decision model calibrates the LLM judge, a judge is calibrated for the model it learned from, the SAE reconstructs and reads, and the records are the planned runs.

```bash
make checkpoint CHAPTER=11
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/align/preference.py` | the spec's order, preference pairs, the Bradley-Terry reward model, DPO with its NLL term |
| `src/lab/align/refusal.py` | the twin requests, split into a finding and a measuring half, and the refusal check |
| `src/lab/align/steering.py` | hooks on an open-weight model: the difference-in-means direction, ablation and addition |
| `src/lab/align/sae.py` | the TopK sparse autoencoder, selective latents, removing and setting one |
| `src/lab/align/runs.py`, `examples.py` | the plan of the recorded card runs, and the measurements of the lessons |
| `src/lab/decision/calibration.py` | ECE with an interval over tasks, log loss, Brier, AUC |
| `src/lab/decision/model.py` | the logistic decision model, cross-fitted by task |
| `src/lab/decision/features.py` | what is known before the work (the request) and after it (the trace, never the reply) |
| `src/lab/decision/bands.py`, `router.py` | three bands chosen from the customer's targets, the routing curve and its oracle |
| `src/lab/decision/residency.py`, `examples.py` | the sensitive share, the break-even, and the measurements on chapters 05 and 10 |
| `scripts/train_chapter11.py` | trains the recorded card runs again |
| `scripts/measure_chapter11.py` | prints the decision model's measurements |
| `scripts/posttrain_gpu.py` | the plan `pt-align`, started by the workflow *Train on GPU* (`docs/gpu-providers.md`) |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Christiano et al.: Deep reinforcement learning from human preferences](https://arxiv.org/abs/1706.03741), [Ouyang et al.: Training language models to follow instructions with human feedback](https://arxiv.org/abs/2203.02155) and [Gao et al.: Scaling laws for reward model overoptimization](https://arxiv.org/abs/2210.10760): reward models and their limits
- [Rafailov et al.: Direct preference optimization](https://arxiv.org/abs/2305.18290), [Pang et al.: Iterative reasoning preference optimization](https://arxiv.org/abs/2404.19733) and [Razin et al.: Unintentional unalignment: likelihood displacement in DPO](https://arxiv.org/abs/2410.08847): DPO, its NLL term and its displacement
- [Bai et al.: Constitutional AI](https://arxiv.org/abs/2212.08073) and [Guan et al.: Deliberative alignment](https://arxiv.org/abs/2412.16339): preferences from a written spec
- [Röttger et al.: XSTest](https://arxiv.org/abs/2308.01263) and [Cui et al.: OR-Bench](https://arxiv.org/abs/2405.20947): over-refusal measured with safe twins
- [Arditi et al.: Refusal in language models is mediated by a single direction](https://arxiv.org/abs/2406.11717) and [Turner et al.: Steering language models with activation engineering](https://arxiv.org/abs/2308.10248): directions and steering
- [Bricken et al.: Towards monosemanticity](https://transformer-circuits.pub/2023/monosemantic-features), [Gao et al.: Scaling and evaluating sparse autoencoders](https://arxiv.org/abs/2406.04093) and [Kantamneni et al.: Are sparse autoencoders useful?](https://arxiv.org/abs/2502.16681): SAEs and the question whether their features are levers
- [Guo et al.: On calibration of modern neural networks](https://arxiv.org/abs/1706.04599) and [Gneiting and Raftery: Strictly proper scoring rules](https://www.tandfonline.com/doi/abs/10.1198/016214506000001437): calibration and proper scores
- [Ong et al.: RouteLLM](https://arxiv.org/abs/2406.18665) and [Zheng et al.: Judging LLM-as-a-judge](https://arxiv.org/abs/2306.05685): routers and LLM judges
