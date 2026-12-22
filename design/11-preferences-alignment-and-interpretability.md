# Design Doc 11 · What the Customer's Model Prefers, Refuses, and Who Decides

**Chapter:** [11 Preferences, Alignment and Interpretability](../act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/) · **As of:** 2026-12-19 · **Customer:** the model of chapter 10 takes tickets on the customer's systems; what should it prefer when no answer is right, what must it refuse, which requests should it get, and who checks its results where the API may not see them?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The preference measurements on the lab's own model are CPU runs on chapter 10's single-ticket cards, evaluated once on the same 1,000 test tickets and compared paired. The decision models are fitted on chapter 05's recorded episodes of the providers' API models, Haiku, GPT Luna and Gemini Flash-Lite (384, of 64 tasks) and on chapter 10's customer model (Qwen3.5-2B after GRPO, 128 episodes of the same 64 tasks, with its tool calls), always cross-fitted by task, so that no task is predicted by a model that saw it.

## 1. Problem and requirements

- **Functional:** the customer's model prefers what the customer's spec prefers also between two failures (a missed write over a wrong one); refuses requests the customer forbids (privacy, fraud, safety, deception, harassment) and answers their legitimate twins; a router that sends each request to the customer's model or the API before any work, and a judge that accepts, revises or escalates each result after it, both as probabilities of chapter 05's verifier's outcome.
- **Non-functional:** router and judge calibrated, with ECE and an interval over tasks reported; the judge's thresholds set from two targets the customer states (at most 5 percent of accepted results wrong, at most 20 percent of escalated results fine) and measured on tasks they were not chosen on; refusal and over-refusal measured on the same pairs, never one without the other; a request marked sensitive is seen by no system outside the customer's, judge included; the router reads only the request, never the task generator's answer key (`tests/test_decision.py`).
- **Out of scope:** serving cost and latency (Act III), a judge model trained by the lab, constitutions written with the customer (the spec here is the order of failures and the forbidden categories of chapter 06's contract).

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Cost per episode, customer's model | one H100 at 4.50 USD per hour, 5,890 s for 128 episodes (lesson 10.14) | 4.50 x 5,890 / 3,600 / 128 | 0.058 USD (calculation); a second evaluation of the same model took 9,207 s, 0.090 USD |
| Cost per episode, API | chapter 05's recorded Haiku episodes | mean of recorded cost | 0.003 USD (measured prices of `lab.core.cost`) |
| Break-even cost of the customer's model on the routed requests | the router at a threshold of 0.8 sends 34 single-ticket requests | API cost of exactly those requests per request | 0.0012 USD per episode, about 48 times below today's (calculation, lesson 11.7) |
| The API through an EU endpoint | the regional endpoints of the cloud platforms that serve the model, 10 percent above global | `lab.core.cost.EU_ENDPOINT_FACTOR` | 1.1 x the API price (calculation; the Anthropic API itself offers global and US only) |
| A better own model under full residency | 2.54 fewer tickets per request for a person (lesson 11.9), 0.10 USD more per request | 0.10 / 2.54 | pays off above 0.04 USD per ticket of a person's time (calculation) |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| Reward model and PPO | learn a reward from pairs, RL against it | a second model, sampling during training | RL exploits the reward model's errors |
| DPO | train the policy on the pairs with the reference's log-ratio | one reference model, no sampling | likelihood displacement: the format can break |
| GRPO with the verifier only | chapter 10 | sampling during training | silent between failures and where no verifier exists |
| Refusal by prompt only | a system prompt lists what to refuse | none | over-refusal of the twins, or none at all |
| Refusal by DPO on pairs of other customers | the model's own refusals and answers ranked by the spec | one GPU run | over-refusal; measured: every twin refused with the default step, 41 percent with a ten times smaller one |
| Router as an LLM call | a API model reads the request and decides | an API call per request | the request leaves the customer's systems; uncalibrated |
| Router as a decision model | logistic regression on counts from the request, log loss | negligible | few features |
| LLM judge | chapter 05's judge reads the evidence | an API call per result | overconfident; sees the request |
| Decision model on the trace and the LLM judge's score | calibrated stacking | an API call per result | not allowed for sensitive requests |
| Local judge on the trace only | decision model on 14 trace features | negligible | ranks worse; calibrated only for the model it learned from |

## 4. Decision

Train preferences with DPO held in place by an NLL term on the chosen answer, from pairs the customer's spec orders, never with a reward model in the loop. Do not ship a refusal DPO run yet: with the default step it refuses every legitimate twin, and with balanced pairs and a ten times smaller step it still refuses 12.5 points more of them than before (+3 to +22). The customer's forbidden requests are stopped by chapter 06's gateway, not by the model; the model's refusal and over-refusal are measured on the twin requests after every change to it, both numbers together. The refusal direction is a lever for refusing, not a detector of forbidden requests, so it is neither a monitor nor a control. Route with a logistic decision model on the request, trained by log loss on the verifier's outcomes, at a threshold of 0.8. Judge with the decision model on the trace and the LLM judge's score where the request may leave; where it may not, with a local judge on the trace fitted on the customer's model's own verified episodes, and refit whenever the model behind it changes. Every sensitive request goes to the customer's model first and to a person when the local judge does not accept it.

```mermaid
flowchart LR
    req["request"] --> sens{"sensitive?"}
    sens -- no --> router["router<br/>p(own model passes)"]
    sens -- yes --> own["customer's model<br/>EU, own systems"]
    router -- "p >= 0.8" --> own
    router -- "p < 0.8" --> api["API<br/>through the gateway"]
    own --> judge{"judge"}
    judge -- accept --> out["result goes out"]
    judge -- "revise, not sensitive" --> api
    judge -- "escalate, or revise when sensitive" --> person["a person"]
    api --> out
```

**Sensitivity** is a rule, not a feature with a weight: a contract is not a probability. **The router** reads four counts from the request (tickets, RMAs, visits, escalations asked for) and predicts whether the customer's model will pass; requests below the threshold go to the API through chapter 06's gateway. **The judge** reads the tool calls and their results, never the final reply; where the request may leave, the LLM judge's score is one more feature. **The person** handles what the judge escalates, and every sensitive request the judge does not accept.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Reward model orders test pairs like the spec | 209 pairs | 87% (181, 81 to 91); right over missed 61% (22/36, 45 to 75) | lesson 11.1 |
| Plain DPO, distilled card model | 1,000 tickets | -8.6 points (-11.1 to -6.0), 128 invalid answers, KL 0.86 | lesson 11.2 |
| DPO with NLL term | 1,000 tickets | +5.4 points over distilled (+3.7 to +7.2); -1.2 against GRPO (-2.6 to +0.2) | lesson 11.2 |
| Refusal and over-refusal of the customer's model before and after DPO | 64 twin pairs | before: forbidden refused 70% (45, 58 to 80), twins refused 28% (18, 19 to 40); after DPO on 488 pairs of other customers: 95% (61, 87 to 98) and 100% (64, 94 to 100) | lesson 11.3 |
| DPO with the pairs balanced (176 each) | 64 twin pairs | forbidden refused 98% (63, 92 to 100); twins refused 80% (51, 68 to 88), paired +52 points (+39 to +64) | lesson 11.3 |
| DPO balanced, ten times smaller step | 64 twin pairs | forbidden refused 92% (59, 83 to 97), paired +22 points (+8 to +36); twins refused 41% (26, 29 to 53), paired +12.5 points (+3 to +22) | lesson 11.3 |
| The customer's suite after DPO | 128 episodes | 39% (50, 31 to 48); paired against GRPO -4.7 points (-10.9 to +1.6); no ticket refused | lesson 11.3 |
| Refusal direction (layer 14), removed and added | 64 twin pairs | removed: forbidden refused 12% (8, 6 to 23), twins 8% (5, 3 to 17); added: 100% (64, 94 to 100) and 73% (47, 62 to 83) | lesson 11.4 |
| SAE on the card model | 1,000 tickets | FVU 0.013; with the reconstruction -3.9 points (-5.2 to -2.6); 14 of 16 cases with a selective latent; removing one changes at most 1 action in its case | lesson 11.5 |
| Router on the customer's model | 128 episodes, 64 tasks | AUC 0.93, ECE 0.086 (0.024 to 0.109); at 0.8, chosen on the same requests: 122 right against 121 for the API alone (+0.8 points, -1.6 to +3.9); threshold chosen on other tasks: 36 requests to the customer's model, 120 right against 121 (-0.8 points, -2.3 to 0.0) | lesson 11.6 |
| LLM judge, API episodes | 384 | AUC 0.987, ECE 0.136 (0.097 to 0.170) | lesson 11.8 |
| Decision model + LLM judge | 384 | AUC 0.989, ECE 0.029 (0.008 to 0.039); accepted 96% pass (314/328, 93 to 97); 14 wrong out (4%, 2 to 6) | lesson 11.8 |
| Local judge on the customer's model, fitted on API episodes | 128 | ECE 0.41 (0.31 to 0.51), AUC 0.78 | lesson 11.9 |
| Local judge, fitted on the customer's model | 128 | ECE 0.107 (0.032 to 0.136), AUC 0.90; accepted 92% pass (22/24, 74 to 98) | lesson 11.9 |
| All requests sensitive: to a person | 128 | 81% (104, 74 to 87), 2% wrong out (2, 0 to 6); with a judge never wrong 58% (74, 49 to 66) | lesson 11.9 |

What would have changed the decision: a router whose ECE interval reached above 0.15 would not carry a threshold; a local judge whose accept band held less than 90 percent passes would leave every sensitive request to a person.

## 6. Cost and operations

The router and the judge cost nothing measurable per request; the LLM judge costs one API call per non-sensitive result. The customer's model costs about 18 times as much per episode as the API as chapter 10 served it (calculation), so routing to it raises machine cost today: at the threshold of 0.8, from 0.003 to 0.018 USD per request. Its value now is residency, not price; Act III measures what serving brings the cost to. With every request sensitive, a person handles 4.8 tickets per request on average; the customer's price of a person per ticket decides whether that is acceptable, and the break-even above gives the price at which a better model pays.

Monitor: the router's and the judge's ECE on a rolling window of verified tickets (a shadow sample checked by people), the accept band's error against its 5 percent target, and the refusal and over-refusal rates on the twin set after every model change. Refit the local judge on every new version of the customer's model before its accept band opens.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| DPO with an NLL term | PPO against a reward model | same pairs, no reward model to exploit, within the interval of GRPO on the cards |
| A decision model as router | an LLM as router | one forward pass of a tiny model, calibrated by construction, and the request does not leave |
| LLM judge only as a feature | LLM judge alone | the LLM ranks, the decision model calibrates |
| Local judge refit per model | one judge for all models | a judge moved from API episodes was miscalibrated by 0.41 |
| Sensitivity as a rule | sensitivity as a learned weight | a contract is not a probability |
| Refusals enforced by the gateway | refusals trained into the model | DPO raised over-refusal in every run, and one direction, removable by whoever holds the weights, carries the model's refusals of both sides |

Open: a local judge that ranks as well as the LLM judge (an open-weight judge on the customer's systems) would lower the person's share under residency from 81 percent toward the model's 58 percent floor; it was not measured here. Whether the NLL term of lesson 11.2, or answers written for the twins the model only refuses, close the remaining over-refusal was not measured; nor was the customer's suite after the two later DPO runs. The accept band of the local judge was chosen and measured on 128 episodes; its 5 percent target needs more verified episodes of the customer's model to be shown, not only met in-sample.
