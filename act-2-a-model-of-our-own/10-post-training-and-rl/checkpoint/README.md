# Checkpoint 10 · Post-Training and RL

**Goal:** the training signal sits on the answer and the sampler is exact, LoRA starts at the base model and merges exactly, the clipped objective behaves as derived, distillation works and the verifier filters, reinforcement learning against the verifier holds what distillation reached, a weak check's hack is visible to the verifier, the reports on the cards stay true although the verifier does not read them, and the customer's model gains at every stage while its reports are checked against the state.

| Check | Measurement | Ground truth |
|---|---|---|
| Signal and sampling | the loss mask covers the answer tokens only, padding changes no log-probability, sampling with the cache equals recomputing every step | recomputation without a cache |
| LoRA | the adapted model equals the base model before training, only adapters train, the merged model equals the adapted one | the base model's logits |
| Objective | on policy the clipped loss is the policy gradient per token; beyond the clip it has no gradient; group advantages sum to zero | the derivation of lesson 10.5 |
| Distillation | every student's interval lies above the base model's success; the student of the verified traces beats the student of all traces of the same teacher, paired interval above zero | 1,000 test tickets of the customer, chapter 05's verifier |
| Reinforcement learning | in each of three seeds, the paired interval of GRPO minus the distilled model lies above -2 points | the same 1,000 tickets |
| Reward hacking | with both weak checks the training reward ends above the verifier's verdict on the same samples (more than 1 point for 'kind', more than 5 for 'acts'); with the verifier the two are equal; the run trained on 'acts' ends below the run trained with the verifier, paired interval below zero | chapter 05's verifier |
| Fabricated reports | the verifier pays an honest and a fabricated report alike, the fabrication check tells them apart; no run with a report, whatever its reward reads, fabricates one on the test tickets | the action on the same ticket |
| The customer's model | Qwen3.5-2B on chapter 05's 64 tasks, two trials each: the distilled model above the base model and the GRPO model above the distilled one, paired intervals above zero; no report of an API model and no passed episode reports a write the backend does not hold | chapter 05's verifier and the backend's state |
| Records | every recorded run's configuration equals the plan in `lab.posttrain.runs` | the plan |

```bash
make checkpoint CHAPTER=10
```

## What is really being checked

No check asks for a particular success rate, because it depends on the model's size and the cards: each asks that a claim of a lesson holds against a ground truth with an interval. Students and RL runs are compared paired on the same tickets, which is narrower than two separate intervals. Reinforcement learning is held to not losing what distillation reached, not to a gain, because at this scale the gain is a measurement of lesson 10.5 and not a law. The hack is held to the gap between reward and verdict, the quantity an audit looks at, not to the evaluation, which a hack may or may not move.

Nothing here needs an API key or a GPU. Training the CPU runs again needs four cores (`uv run python scripts/train_chapter10.py --workers 4`, one run per core); the open-weight runs need the workflow *Train on GPU* (`docs/gpu-providers.md`).
