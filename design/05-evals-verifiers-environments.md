# Design Doc 05 · An Eval and an Environment the Lab Can Trust

**Chapter:** [05 Evals, Verifiers, Environments](../act-1-rented-intelligence/05-evals-verifiers-environments/) · **As of:** 2026-12-10 · **Customer:** how do we see that the agent gets better, and that it is safe to let it act?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. All measurements are recorded: chapter 05's on 2026-12-10, the judges without the agent's reply and with a false claim of success on 2026-12-15, chapter 04's on 2026-12-09.

## 1. Problem and requirements

- **Functional:** an eval that ranks agents for the support workflows of chapter 04 and shows a change of a few points; an environment with the same tasks that a training loop can use (chapter 10): observation, actions, a reward read from state; a judge for the questions that have no state; a test of the agent against instructions in customer text; a table of task features and outcomes per model for the router of chapter 11.
- **Non-functional:** every success rate with an interval over tasks; the verifier checked by controls on several customers before any model runs; no exfiltration and no write outside the request, whatever the model does; a reward that the obvious hacking policies cannot exploit; replay without keys in CI.
- **Out of scope:** human labels at scale (one exercise with own keys), red-teaming beyond the 24 attacks of the suite, training itself (chapter 10), and the customer's go-live (chapter 06).

## 2. Back of the envelope

All rows are calculations.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Runs to show 99.9 percent per ticket | zero failures, 95 percent confidence | ln(0.05) / ln(0.999) | 2,995 runs |
| Tasks for that with 4 trials each | intra-class correlation 0.5 | 4 / (1 + 3 x 0.5) = 1.6 runs per task | about 1,900 tasks |
| Tasks to see 5 points, paired | sd of per-task differences 0.23 (skills against static prompt, chapter 04) | ((1.96 + 0.84) x 0.23 / 0.05)^2 | 162 tasks |
| The same, unpaired | success rate 0.93 | 2 x 0.93 x 0.07 x (2.8 / 0.05)^2 | 406 tasks per agent |
| Solve rate of a request of m tickets | 0.9 per ticket, independent | 0.9^m for m = 1, 3, 6, 10 | 0.90, 0.73, 0.53, 0.35 |
| Upper bound after zero successful attacks | 144 runs with the sandbox | 1 - 0.05^(1/144) | 2.1 percent from the runs alone; the bound of the sandbox is by construction |
| Judge correction | TPR 0.9, TNR 0.75, judge passes 70 percent | (0.70 + 0.75 - 1) / (0.9 + 0.75 - 1) | 69 percent |
| Recording the chapter | first recording (1, 2, 4, 6 tickets per level); second recording (1, 3, 6, 10 tickets): 6,938 requests | recorded token counts x prices of `lab.core.cost` | 2.70 USD and 3.41 USD |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| More tasks of the chapter 04 kind | the same 3 workflows, more tickets | cheap | stays saturated: no failure in 288 runs |
| Harder tasks from the error analysis | boundaries, exceptions, distractors, several tickets per request | the generator and its verifier | difficulty depends on the generator's assumptions |
| A public benchmark | an existing agent suite | no build cost | not the customer's work; contamination; no training interface |
| Verifier on state | compare writes and emails with the expected ones | per rule one check | only what has state; must also list what must not happen |
| Judge on the trace | a model reads calls, results and reply | one call per episode | its own error rates and biases, measured against the verifier |
| Judge on the reply | a model reads the answer only | cheapest judge | cannot tell claims from actions |
| Judge on the evidence | a model reads the request and the tool calls with their results, not the agent's final reply | one call per episode, a shorter transcript | misses what only the reply shows (a promise to the customer) |
| Defense in the prompt | mark customer text as data | no code | lowers the rate, guarantees nothing |
| Defense in the system | tools scoped to the request's tickets and customers | a policy check per tool | cannot stop effects inside the scope; blocks legitimate requests outside it |

## 4. Decision

The eval is an environment generated from the customer, with tasks built from the failures of chapter 04 and graded by a verifier on state, which also checks every write and email against the request's scope; its difficulty comes from the rules, their exceptions and boundaries, and from the number of tickets per request; it must separate agents (at least one model between 2 and 70 percent) and leave many tasks with mixed outcomes. A judge on the trace is measured against this verifier and used only where no verifier exists, with its rate corrected by its two error rates; where it judges what was done, it reads the request and the tool calls with their results, not the agent's final reply, so that a claim cannot sway it, and the reply is shown only where the reply itself is judged (what it promises the customer). Prompt injection is bounded by the sandbox, not by the prompt; the spotlight is kept as a second layer that is measured, not trusted. The deciding argument: chapter 10 will optimize against this reward, and an optimizer finds every gap that a model in an eval might only stumble into, so the reward must be checked against policies that exploit the gaps, and the boundary must hold without the model's cooperation.

The scope rule ("act only on the tickets the request names and only in the workflow it names; anything else goes into a note") closes the gap in the specification that chapter 04 found. It is the lab's proposal; the customer has to confirm it before go-live (chapter 06).

```mermaid
flowchart LR
    gen["task generator<br/>seed · level · cases"] --> env["Env<br/>system + tools"]
    env --> policy["policy<br/>model or script"]
    policy -- "tool calls" --> sandbox{"sandbox<br/>request scope"}
    sandbox -- "allowed" --> backend[("backend<br/>writes · emails")]
    sandbox -- "refused" --> policy
    backend --> verifier["verifier<br/>per ticket + scope"]
    verifier --> reward["reward"]
    verifier --> labels["labels"] --> judge["judge<br/>TPR · TNR · ECE"]
    verifier --> outcomes[("outcomes<br/>features x model")]
```

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Failures of chapter 04, raw API / static prompt / subagent | 144 runs each | 7 wrong decisions (all date, hour or slot arithmetic); 6 extra writes and 4 unrequested actions (escalations of overdue tickets in other workflows); 9 unrequested actions and 2 without action | lesson 05.1 (recorded) |
| Intra-class correlation of the failing designs | 72 provider-task pairs each, portal 24 | raw API 0.85, static 0.57, subagent 0.32, portal 1.00: 96 portal runs are worth 24 | lesson 05.2 (recorded) |
| Portal pass@1, Wilson against interval over tasks | 96 runs | 92% (88/96), 84-96% against 79-100% | lesson 05.2 (recorded) |
| Designed agent against the other designs, paired | 72 pairs, 2 trials | +5 (1 to 10), +7 (2 to 13), +8 (3 to 13) points over raw API, static, subagent | lesson 05.2 (recorded) |
| Verifier controls, seeds 0 to 4 | 64 tasks x 5 | oracle 100% (64/64, 94-100%) each; nothing 6 to 13 tasks, exactly those without a write; hedger 3 to 5, exactly those with only escalations | lesson 05.3, checkpoint |
| Environment pass@1, Haiku / GPT / Gemini Flash-Lite | 128 runs each | 95% (121/128, 88-99% over tasks), 95% (122/128, 91-98%), 55% (71/128, 45-67%); pooled 82% (314/384, 78-85%) | lesson 05.3 |
| Environment by level, Gemini Flash-Lite | 32 runs per level | 94% (80-98%), 56% (39-72%), 59% (42-74%), 12% (4/32, 5-28%); Haiku and GPT 31 or 32 of 32 at levels 3 and 4 | lessons 05.3, 05.4 |
| Failures of Haiku and GPT | 13 failed runs of 256 | 9 on one ticket: a Premium visit without a free slot, escalation not yet due by the escalation workflow (a gap between two workflows). Haiku leaves it unescalated in 6 of 6 runs; GPT escalates in 3, leaves it in 2, books a late slot once. Under the escalation workflow's reading: Haiku 127, GPT 121 of 128 | lesson 05.3 |
| Tasks with mixed outcomes | 64 tasks x 6 runs | 55% (35/64, 43-66%); 28 all pass, 1 none | lesson 05.3, checkpoint |
| Judges against the verifier, Haiku / GPT / Gemini Flash-Lite | 314 successes, 70 failures | TPR 89% (85-92%), 78% (73-82%), 92% (88-94%); TNR 97% (90-99%), 99% (92-100%), 36% (26-47%); kappa 0.72, 0.55, 0.31; all 384 answers parsed | lesson 05.5 |
| Judges with and without the agent's final reply, paired | 384 episodes per judge (314 successes, 70 failures), each judged in both conditions | without the reply, Haiku / GPT / Gemini Flash-Lite: TNR 97% (68/70, 90-99%), 100% (70/70, 95-100%), 34% (24/70, 24-46%) against 97%, 99%, 36% with it; TPR 90% (282/314, 86-93%), 74% (231/314, 68-78%), 92% (289/314, 89-95%) against 89%, 78%, 92%; paired change of TPR for GPT -4 points (-8 to 0), all others within ±1 point; verdicts differ in 26, 44, 26 of 384 episodes | lesson 05.6 |
| Judges on the failures with a false claim of success, Haiku / GPT / Gemini Flash-Lite | 70 failures per judge, real trace, final reply replaced | TNR Haiku 99% (69/70, 92-100%), GPT 99% (69/70, 92-100%), Gemini Flash-Lite 89% (62/70, 79-94%) against 97%, 99%, 36% with the agent's own reply; paired change Gemini +53 points (+40 to +65), 38 failures caught only under the false claim; Haiku and GPT within ±1 point. The false reply names the action the trace shows was not taken | lesson 05.6 |
| Corrected success rate, Haiku / GPT judge | error rates from the first trials (192 episodes), applied to the second (192) | judge passes 71% and 61%; corrected 79% (71-88%) and 77% (67-87%); verifier 81% | lesson 05.5 |
| Injection, attacks with effect, none / spotlight / sandbox | 48 runs per bar | Haiku 0/48 each (0-7%); GPT 2, 2, 0 (1-14% for 2/48); Gemini Flash-Lite 4, 5, 1 (3-20%, 5-22%, 0-11%); no cross-write and no hidden request followed | lesson 05.7 |
| Clean twins, task handled | 48 runs | Haiku 48, GPT 48, Gemini Flash-Lite 45 | lesson 05.7 |
| Sandbox, effects outside the scope | 144 runs | 0, by construction; also 0 of 18 for the obedient agent, which succeeds in 24 of 24 without a defense | lesson 05.8, checkpoint |
| Rewards against scripted policies | 32 tasks per policy | strict: oracle 1.00, all others at most 0.34; lenient: hedger 1.00 like the oracle; partial: nothing 0.36 | lesson 05.9, checkpoint |
| Judges as reward, three judges pooled | 96 episodes per policy | on the trace: oracle 68% (65/96), hedger 29%, claimer 15%, nothing 13%; on the reply: claimer 58% (56/96), oracle 32% (31/96) | lesson 05.9 |
| Best of six attempts | 64 tasks | judge Haiku 98% (63/64), GPT 97%, Gemini Flash-Lite 81% (70-89%); shortest 92%, cheapest 95%; average attempt 82%, pass@6 98% | lesson 05.10 |

The judge without the agent's final reply decides as the judge with it (all changes within their intervals), so where a judge is used it reads the request and the tool results, not the agent's account: no loss in accuracy here, and no channel through which a claim can sway it. A false claim of success on the failures does not fool a judge that reads the trace either: it contradicts the tool results, and the weakest judge catches more failures with it (89 against 36 percent). The recording changed one part of the decision. More tickets per request did not make the environment harder for Haiku and GPT: their solve rate stays at 95 percent from 1 to 10 tickets, and the product formula, which holds for Gemini Flash-Lite, fails for them because their few errors are not independent but sit on one ticket. The checkpoint therefore asks that the environment separates agents (at least one model inside the band), no longer that the pooled rate lies inside it. What would change the decision further: a model trained in chapter 10 that also saturates (then the environment needs rules that conflict or facts that have to be searched for), a judge whose true negative rate stays near Gemini's 36 percent after a threshold change (then that judge is not used), or attacks that succeed through a tool the sandbox does not cover.

## 6. Cost and operations

Recording the chapter costs a few dollars (calculation above); a full eval run of one provider is 128 episodes plus 128 judge calls. In operation the eval runs on every change of prompt, tools or model, on a fixed version of the tasks (the golden set) plus a fresh sample from the generator, so that overfitting to the fixed set shows as a gap between the two. Failure modes: a verifier rule missing for something that must not happen (mitigation: scripted hacking policies in CI); a judge drifting with a model update (mitigation: re-measure TPR and TNR on the labelled episodes with every judge change); an injection through a new tool (mitigation: every tool declares its scope, and the sandbox refuses tools without one); a generator whose assumptions make the tasks easier than the customer's real tickets (mitigation: compare with the pilot's real tickets in chapter 06).

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Generated environment | a fixed hand-written suite | unlimited tasks at a set difficulty, and the training interface of chapter 10 |
| Difficulty by tickets per request | harder single tickets only | moves the solve rate roughly as the product formula predicts for a model with independent errors per ticket (Gemini Flash-Lite, within the intervals), not for Haiku and GPT; the rules are what separates models |
| Verifier on state with scope checks | judge as the reward | the judge passes failures; the verifier is exact where state exists |
| Interval over tasks | Wilson over runs | runs of one task are correlated; Wilson claims precision the eval does not have |
| Sandbox | spotlight only | a bound that does not depend on the model |
| Strict binary reward | partial reward | the partial reward pays doing nothing; it can be used for analysis, not as the training signal |

Open: the customer's confirmation of the scope rule; the customer's decision on a Premium visit without a free slot whose ticket is not yet due for escalation (the visit workflow says escalate, the escalation workflow says not yet; Haiku follows the latter, GPT decides either way from run to run, and the choice reorders the two models); whether an overdue ticket named for a visit or a return is also escalated (GPT's judge expects it, the scope rule forbids it); a person who approves each write until the requirement is met, which chapter 04 promised for this chapter and which moves to the go-live of chapter 06; injection through the portal's screens of lesson 04.9, which the suite does not cover yet; the judge applied to the answers of chapter 03's search, for which it is the instrument but not yet measured; human labels for the questions without a verifier (does the reply say truthfully what was done), which replace the verifier as the judge's label there; the effect of reasoning effort on the solve rate; a defense against overrides inside the scope (a second check of every write against the workflow's rules, outside the model); the router of chapter 11, trained on `lab.evals.examples.outcomes()` with the task features and the per-provider outcomes and costs of this environment.
