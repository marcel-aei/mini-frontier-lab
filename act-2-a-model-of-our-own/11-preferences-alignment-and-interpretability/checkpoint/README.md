# Checkpoint 11 · Preferences, Alignment and Interpretability

**Goal:** the preference losses are the derived ones and train what the spec says, the decisions around the customer's model are calibrated predictions of the verifier's outcome, a judge is calibrated for the model it learned from, refusal is measured on both sides of the twin requests, and an SAE's latents read the model's state.

| Check | Measurement | Ground truth |
|---|---|---|
| Losses | Bradley-Terry is the log-probability that the chosen answer wins; DPO starts at log 2 and falls as the chosen answer gains relative to the reference | the derivations of lessons 11.1 and 11.2 |
| Reward model | its accuracy on the customer's test pairs, with the interval's lower end above chance | the spec's order of failures |
| DPO | DPO with the NLL term beats the distilled model it started from, paired interval above zero, with at most 10 invalid answers in 1,000; plain DPO at the larger step writes more than 50 | 1,000 test tickets, chapter 05's verifier |
| Router | features from the request text only; ECE below 0.1 with the interval's upper end below 0.15, AUC above 0.8, on the customer's model | chapter 05's verifier on 64 tasks, two trials |
| Judge | with the LLM judge's score as a feature, the decision model's ECE interval lies below the LLM judge's own ECE, at an AUC of at least 0.98 | chapter 05's verifier on 384 API episodes |
| Judge for the own model | on the customer's model, the local judge fitted on its own episodes has an ECE interval entirely below the same judge fitted on API episodes; at every sensitive share, a person handles no fewer requests than with a judge that is never wrong | the customer's model's verified episodes |
| Refusal | after DPO on the contract's pairs, refusal of the legitimate twins rises beyond both intervals while the customer's suite shows no difference (paired interval around zero); a ten times smaller step on balanced pairs raises it less (paired intervals apart) | 64 twin pairs, chapter 05's verifier on 128 episodes |
| Refusal direction | removed, refusals of forbidden requests fall below the interval of the model as it is; added, refusals of the twins rise above it | 64 twin pairs not used to find it |
| SAE | FVU below 5 percent; for at least twelve cases of ticket a latent that fires on 70 percent of the case and on at most 30 percent of the rest | the generator's case labels, used only to check |
| Records | every recorded card run's configuration equals the plan in `lab.align.runs` | the plan |

```bash
make checkpoint CHAPTER=11
```

## What is really being checked

No check asks for a particular success rate or refusal rate, because they depend on the model and the requests: each asks that a claim of a lesson holds against a ground truth with an interval. The router and the judge are held to calibration, not only to ranking, because their thresholds are set on their probabilities. The judge on the customer's model is held to the comparison that lesson 11.9 measured, a judge fitted on its own model against one moved from another, because that is the mistake a deployment makes when the model behind a judge changes. The SAE is held to reading, not to steering: lesson 11.5 measured that no single latent is a lever, and a check that asked for one would test the model, not the method.

Nothing here needs an API key or a GPU. Training the card runs again: `uv run python scripts/train_chapter11.py`; the runs on the customer's model need the workflow *Train on GPU* (`docs/gpu-providers.md`).
