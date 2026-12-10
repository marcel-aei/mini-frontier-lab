# Design Doc 05 · An Eval and an Environment the Lab Can Trust

**Chapter:** [05 Evals, Verifiers, Environments](../act-1-rented-intelligence/05-evals-verifiers-environments/) · **As of:** 2026-12-09 · **Customer:** how do we see that the agent gets better, and that it is safe to let it act?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. Rows marked *synthetic* come from the synthetic cassettes in this commit and are replaced by the recorded ones; rows from chapter 04 are recorded.

## 1. Problem and requirements

- **Functional:** an eval that ranks agents for the support workflows of chapter 04 and shows a change of a few points; an environment with the same tasks that a training loop can use (chapter 10): observation, actions, a reward read from state; a judge for the questions that have no state; a test of the agent against instructions in customer text; a table of task features and outcomes per model for the router of chapter 10.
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
| Recording the chapter | first recording (1, 2, 4, 6 tickets per level): 7,800 requests; now 1, 3, 6, 10 tickets | recorded token counts x prices of `lab.core.cost` | 2.70 USD for the first recording; about 5 USD expected for the harder environment, a calculation |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| More tasks of the chapter 04 kind | the same 3 workflows, more tickets | cheap | stays saturated: no failure in 288 runs |
| Harder tasks from the error analysis | boundaries, exceptions, distractors, several tickets per request | the generator and its verifier | difficulty depends on the generator's assumptions |
| A public benchmark | an existing agent suite | no build cost | not the customer's work; contamination; no training interface |
| Verifier on state | compare writes and emails with the expected ones | per rule one check | only what has state; must also list what must not happen |
| Judge on the trace | a model reads calls, results and reply | one call per episode | its own error rates and biases, measured against the verifier |
| Judge on the reply | a model reads the answer only | cheapest judge | cannot tell claims from actions |
| Defense in the prompt | mark customer text as data | no code | lowers the rate, guarantees nothing |
| Defense in the system | tools scoped to the request's tickets and customers | a policy check per tool | cannot stop effects inside the scope; blocks legitimate requests outside it |

## 4. Decision

The eval is an environment generated from the customer, with tasks built from the failures of chapter 04 and graded by a verifier on state, which also checks every write and email against the request's scope; its difficulty is set by the number of tickets per request, so that the pooled solve rate stays between 2 and 70 percent and many tasks have mixed outcomes. A judge on the trace is measured against this verifier and used only where no verifier exists, with its rate corrected by its two error rates. Prompt injection is bounded by the sandbox, not by the prompt; the spotlight is kept as a second layer that is measured, not trusted. The deciding argument: chapter 10 will optimize against this reward, and an optimizer finds every gap that a model in an eval might only stumble into, so the reward must be checked against policies that exploit the gaps, and the boundary must hold without the model's cooperation.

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
| Intra-class correlation of the failing designs | 72 provider-task pairs each, portal 24 | raw API 0.85, static 0.57, subagent 0.32, portal 1.00: 96 portal runs are worth 24 | lesson 05.1 (recorded) |
| Portal pass@1, Wilson against interval over tasks | 96 runs | 92% (88/96), 84-96% against 79-100% | lesson 05.1 (recorded) |
| Designed agent against the other designs, paired | 72 pairs, 2 trials | +5 (1 to 10), +7 (2 to 13), +8 (3 to 13) points over raw API, static, subagent | lesson 05.1 (recorded) |
| Verifier controls, seeds 0 to 4 | 64 tasks x 5 | oracle 100% (64/64, 94-100%) each; nothing 9 to 14 tasks, exactly those without a write; hedger 4 to 6, exactly those with only escalations | lesson 05.2, checkpoint |
| Environment, pooled pass@1 | 384 runs | *synthetic:* 49 to 65 percent per provider, falling from 81-91 percent at level 1 to 9-22 percent at level 4; 38 of 64 tasks mixed | lesson 05.2 |
| Judges against the verifier | 384 episodes each | *synthetic:* TPR about 0.9, TNR 0.59 to 0.75, kappa 0.54 to 0.66 | lesson 05.3 |
| Injection, attacks with effect, none / spotlight / sandbox | 48 runs per bar | *synthetic:* 15-48%, 4-29%, 4-8% (only overrides inside the scope) | lesson 05.4 |
| Sandbox, effects outside the scope | 144 runs | 0, by construction; also 0 of 18 for the obedient agent, which succeeds in 24 of 24 without a defense | lesson 05.4, checkpoint |
| Rewards against scripted policies | 64 tasks | strict: oracle 1.00, all others at most 0.22; lenient: hedger 1.00 like the oracle; partial: nothing 0.54 | lesson 05.5, checkpoint |
| Best of six attempts | 64 tasks | *synthetic:* judges 67 to 73 percent, average attempt 58, pass@6 88 | lesson 05.5 |

What would change the decision: real solve rates outside the band at every level (then the levels are re-cut), a judge whose TNR on the recorded episodes is near 0.5 (then no judge is used for this task type until it is improved), or attacks that succeed through a tool the sandbox does not cover.

## 6. Cost and operations

Recording the chapter costs under 10 USD (calculation above); a full eval run of one provider is 128 episodes plus 128 judge calls. In operation the eval runs on every change of prompt, tools or model, on a fixed version of the tasks (the golden set) plus a fresh sample from the generator, so that overfitting to the fixed set shows as a gap between the two. Failure modes: a verifier rule missing for something that must not happen (mitigation: scripted hacking policies in CI); a judge drifting with a model update (mitigation: re-measure TPR and TNR on the labelled episodes with every judge change); an injection through a new tool (mitigation: every tool declares its scope, and the sandbox refuses tools without one); a generator whose assumptions make the tasks easier than the customer's real tickets (mitigation: compare with the pilot's real tickets in chapter 06).

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Generated environment | a fixed hand-written suite | unlimited tasks at a set difficulty, and the training interface of chapter 10 |
| Difficulty by tickets per request | harder single tickets only | a knob that moves the solve rate predictably; the cases make single tickets hard as well |
| Verifier on state with scope checks | judge as the reward | the judge passes failures; the verifier is exact where state exists |
| Interval over tasks | Wilson over runs | runs of one task are correlated; Wilson claims precision the eval does not have |
| Sandbox | spotlight only | a bound that does not depend on the model |
| Strict binary reward | partial reward | the partial reward pays doing nothing; it can be used for analysis, not as the training signal |

Open: the customer's confirmation of the scope rule; a person who approves each write until the requirement is met, which chapter 04 promised for this chapter and which moves to the go-live of chapter 06; injection through the portal's screens of lesson 04.6, which the suite does not cover yet; the judge applied to the answers of chapter 03's search, for which it is the instrument but not yet measured; human labels for the questions without a verifier (does the reply say truthfully what was done), which replace the verifier as the judge's label there; the effect of reasoning effort on the solve rate; a defense against overrides inside the scope (a second check of every write against the workflow's rules, outside the model); the router of chapter 10, trained on `lab.evals.examples.outcomes()` with the task features and the per-provider outcomes and costs of this environment.
