# Design Doc 06 · Handing the Support Workflows to the Agent

**Chapter:** [06 The First Customer](../act-1-rented-intelligence/06-the-first-customer/) · **As of:** 2026-12-12 · **Customer:** the agent takes over a support workflow only if it handles at least 99.9 percent of its tickets right: go or no-go, per workflow?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. All measurements are recorded API responses (chapters 05 and 06, 2026-12-10), except the suite behind the gateway, whose cassettes are synthetic until recorded, and the installer batches, which are generated with their ground truth.

## 1. Problem and requirements

- **Functional:** a decision per workflow (returns, technician visits, escalations): the agent writes alone, a person approves its proposals, or a person handles the ticket; the customer's answers to the questions chapters 04 and 05 left open, written into the workflows the test runs on; a choice of model, small or frontier, with its cost; a pilot on the customer's tickets before anything goes live (simulated in this chapter); a path for every failure back into the suite; a deployment that enforces the decision; a gateway between the customer's applications and the providers that keeps personal data in the customer's systems where it can, checks every write before it happens, gives each application its quota and bill, and keeps an audit log.
- **Non-functional:** at least 99.9 percent of a live workflow's tickets handled as the signed workflows demand, shown with 95 percent confidence on tickets drawn in the customer's mix as the lab assumes it, which the pilot checks; nothing written by the agent before the report is signed; every live write traceable to an episode with its trace; the agent's service, its queue and its traces in an EU region (the ticket text itself goes to the model provider's API, which states no region the customer could check: Anthropic's responses report `inference_geo: global`, the other providers none; the support tickets of this chapter allow that, the next workflow does not, see below); a workflow returns to assist mode on the first wrong write found in production; no name, email address or serial number of a ticket in any request that leaves for a provider; no correct write refused by a guard; one application's burst or bug does not take another's capacity; an audit log the customer can check for changes, without personal data in it.
- **Out of scope:** a model of the lab's own (chapters 07 to 11), the customer's ticket system and its integration beyond a queue, a fourth workflow, and human labels beyond the pilot's review.

## 2. Back of the envelope

All rows are calculations.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Runs for a Go | zero failures, 95 percent confidence, target 0.001 | ln(0.05) / ln(0.999) | 2,995 runs; with one failure allowed 4,742, with two 6,294 |
| What a Go demands of the agent | 80 percent chance to pass the zero-failure plan | solve (1 - q)^2995 = 0.8 | true failure rate near 0.0075 percent, thirteen times below the target |
| A suite of 1,900 tasks x 4 trials | intra-class correlation 0.85 (Haiku, chapter 05) | 7,600 / (1 + 3 x 0.85) = 2,141 effective runs | bound 0.14 percent: not enough, in 2.5 times the runs of 2,995 fresh tasks |
| Cost of a No-Go | failure rate 1 percent, test stops at the first failure | (1 - 0.99^3000) / 0.01 | about 100 runs |
| Cost of a full test, three workflows | cost per single-ticket run from chapter 05: Haiku 0.00116, GPT 0.00045, Gemini Flash-Lite 0.00218 USD | 9,000 x cost per run | 10.4, 4.1 and 19.6 USD |
| The same with the frontier models | the same token counts at the prices of Opus, Astra, Carbon | 9,000 x 0.046, 0.036, 0.027 USD | about 420, 320 and 240 USD |
| The suite on six models | 128 episodes per small model (two trials), 64 per frontier model (one trial), chapter 05's token counts | prices of `lab.core.cost` | about 1.3 USD for the small models, 18 USD for the frontier models |
| Tickets per month | 100 per working day in the three workflows | 100 x 22 | 2,200 |
| Cost of the support team | 6 minutes per ticket, 45 USD per hour | 2,200 x 0.1 h x 45 | 9,900 USD per month |
| Model cost in operation | 2,200 tickets at the small model's cost per run | 2,200 x 0.001 | about 2 USD per month; a frontier model about 100 USD |
| Pilot size for a case of 2 percent | at least 5 occurrences with 95 percent | smallest n with P(X >= 5) >= 0.95 | 456 tickets of its workflow; 1,829 for a case of 0.5 percent |
| Detection in production | 50 re-checks per workflow and week, failure rate risen to 0.5 percent | 1 - 0.995^(50 w) >= 0.95 | 12 weeks; 299 re-checks per week for two weeks |
| Clean free-text batches | about 37 pieces of personal data per batch of six requests, recall r per piece, misses independent | r^37 | 69 percent at r = 0.99; 99.9 percent needs r >= 0.99997 |
| A clean free-text channel shown | 99.9 percent of batches without a leak, 95 percent confidence | as for the gate | 2,995 clean batches in a row |
| The account's limit on a busy day | chat app 900, search 600, support agent 120 requests per working hour; two installer imports of 1,500 requests of 9,000 tokens in ten minutes; limit 400,000 tokens per minute (all assumed) | per minute | the imports alone ask for 1.35 million tokens per minute, three times the limit |

The money is not where the model choice is decided: in operation every model costs a rounding error against the support team. It is decided by the test, whose price is the price per run times thousands, and by the reliability, which decides how much of the team's work goes away.

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| Hand over all workflows on the suite's result | 64 tasks x 2 trials on the small model as the evidence | the suite only | a clean suite shows at most about 95 percent; the requirement is not shown |
| A fixed suite with many trials | 1,900 tasks x 4 trials | 7,600 runs per workflow | correlated trials: the bound depends on an assumption and misses the target at the measured correlation |
| Fresh tasks, one run each, full plan | 3,000 tickets per workflow | 9,000 runs per model | pays the full price for an agent that fails early |
| Fresh tasks, sequential, per workflow | batches of 250, stop at the first batch with a failure, Go after 3,000 clean runs | a No-Go costs one batch, a Go the plan | a Go only for this configuration; any change needs a new test |
| A frontier model for the test | the same gate on Opus, Astra or Carbon | 240 to 420 USD for a full test | ten to forty times the test cost for a gain the suite has to show first |
| No handover, assist mode everywhere | the agent proposes, a person approves every write | 1.5 minutes per ticket instead of 6 | no autonomous workflow, but no risk from the agent's writes |
| Pilot by sampling, not shadow | the agent writes on a small share of live tickets | cheaper than a full shadow | real writes before the requirement is shown |

## 4. Decision

The customer's open questions are decided before any test runs (D1 to D4 in the report), and the workflows carry the decisions. The model is chosen on the suite: the small model of a provider, unless its provider's frontier model is better beyond the paired interval on the kind of request the deployment hands over. The deployment splits a request into single tickets, and on single tickets (level 1) the small models of Anthropic and OpenAI solve every task, as their frontier models do; the points the frontier models gain on the whole suite come from requests with several tickets. That is the argument, not the cost per solved task alone: with the people's time per ticket counted (exercise 06.3), Astra costs less per task than GPT Luna. A level of 16 or 32 clean tasks bounds a failure rate only near 10 to 19 percent, so the gate decides the rest. Measured: Haiku and GPT Luna for the test, Gemini Flash-Lite not handed over. Each workflow gets its own sequential test: fresh single tickets drawn in the customer's mix, one run each, batches of 250, Go after 3,000 clean runs, No-Go at the first batch with a failure. A workflow with a Go goes live; every other workflow runs in assist mode, where a person approves each proposal. Before anything is live, a shadow pilot runs the agent beside the team for a week, and every case it finds that the rules do not cover goes to the customer and into the suite. The deciding argument: the requirement can only be shown on fresh tickets in the customer's mix, a sequential test makes the expensive part of the test happen only when the agent is good enough to deserve it, and a No-Go per workflow still leaves the agent doing most of the work as proposals.

```mermaid
flowchart LR
    ticket["ticket system"] --> queue[("RabbitMQ<br/>support-tickets")]
    queue -- "one at a time" --> agent["agent<br/>Kubernetes, nodes in the EU"]
    agent --> gateway["gateway<br/>pseudonyms · write guard<br/>quotas · audit log"]
    gateway <--> provider[("model provider API")]
    agent --> mode{"mode of the workflow<br/>shadow · assist · live"}
    mode -- "live" --> systems[("customer systems")]
    mode -- "assist" --> person["person approves"] --> systems
    mode -- "shadow" --> nothing["proposal only"]
    agent --> traces[("traces bucket")]
    traces --> flywheel["pilot review<br/>flywheel · audits"]
    queue -- "5 failures" --> people[("support-tickets-for-people<br/>read by the team")]
    secret[("Secret<br/>model API key")] --> agent
```

**Queue.** The ticket system publishes each ticket to a durable queue; the agent takes one at a time and acknowledges it only after its trace is stored. A ticket the agent rejects, or was working on when it stopped, returns to the queue; after the fifth failure it moves to a second queue that the team reads. A ticket is not lost when the agent stops, and while the provider is down the agent waits instead of rejecting, so that an outage does not send the whole queue to the team.

**Agent.** A Kubernetes deployment of two replicas that may run only on nodes in an EU region; nobody opens a connection to it, and it opens none but to the queue and to HTTPS endpoints. It reads the mode of the ticket's workflow from its environment (`WORKFLOW_MODES`): in shadow it writes nothing, in assist it sends its proposal to a person, in live it writes. Every workflow starts in shadow; live is a reviewed change of one line, generated from the signed report (`deploy/handover/agent.env`), and applying it restarts the agent with the new modes. The manifests use nothing of one provider, so they run on the customer's own cluster as on a managed one; that decided against a provider's serverless service, which would have been less to operate.

**Identity and secrets.** The agent has no rights in the cluster and carries no token for it. It receives three secrets, created outside the manifests: the model provider's key, the queue's account, and a key that may add objects to the trace bucket and nothing else. Its container runs without root, without capabilities and on a read-only file system.

**Traces.** Every episode's trace goes to a bucket in the same region, to be set up with a retention of 180 days: the material of the pilot review, the weekly re-checks and the flywheel.

**Gateway.** Every call to a model goes through one gateway in the same region, the agent's and those of the chat app and the search. Before a request leaves, it replaces personal data by tokens derived with HMAC-SHA-256 under the tenant's key: by field where the data map names the field (`customer`, `customer_email`, `serial`), by rules and a named-entity model on the gateway's CPU in free text (the model's serial numbers ignored, threshold 0.3), and wherever a value it already holds appears. It adds one sentence on placeholders to the system prompt, refuses a request that is too long, holds a credential or still holds a value of the vault, and restores the tokens in the answer's text and tool arguments before a tool runs. Each tool call that writes is checked against the signed invariants (scope D1, one RMA per serial, window or damage exception, a free slot in time, due escalations and D2, no second visit or escalation, email only to addresses from the ticket system); a refused write sends the ticket to a person. Each tenant has a token bucket and a monthly budget. Each request leaves one entry in an audit log chained by hashes: tenant, model, tokens, cost, the count of replaced values, the findings; no value, no token. The vault and its key stay with the customer; deleting a tenant's key makes its tokens meaningless. For the installer batches the gateway is no answer (section 5), and they stay out of scope until Act II.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Tickets right in chapter 05's environment, Haiku / GPT / Gemini Flash-Lite | 640 tickets each (128 runs) | 99% (634/640, 98-100%), 99% (634/640, 98-100%), 81% (517/640, 78-84%) | lesson 06.1 (recorded in chapter 05) |
| Intra-class correlation of chapter 05's runs | 64 tasks x 2 trials each | Haiku 0.85, GPT 0.31, Gemini Flash-Lite 0.59 | lesson 06.2 (recorded in chapter 05) |
| Suite, small models, signed workflows | 128 runs each | Haiku 98% (126/128, 94-100%), GPT 97% (124/128, 92-99%), Gemini Flash-Lite 43% (55/128, 35-52%); pass^2 97% (62/64), 94% (60/64), 33% (21/64) | lesson 06.3 |
| Suite, frontier models | 64 runs each (one trial) | Opus, Astra and Carbon 100% each (64/64, 94-100%) | lesson 06.3 |
| Suite, single tickets (level 1) | 32 runs per small model, 16 per frontier model | Haiku 32/32, GPT 32/32, Flash-Lite 27/32; Opus, Astra, Carbon 16/16 each | lesson 06.4 |
| Frontier minus small, paired over tasks | 64 tasks | Anthropic +1.6 (0.0 to +3.9), OpenAI +3.1 (+0.8 to +6.2), Gemini +57.0 (+46.1 to +68.0) points | lesson 06.3 |
| Signed minus chapter 05's rules, small models, paired | 64 tasks | Haiku +3.9 (-1.6 to +10.2), GPT +1.6 (-3.1 to +7.0), Flash-Lite -12.5 (-21.9 to -3.1) points; Flash-Lite's wrong tickets nearly unchanged (131 vs 123 of 640), more omissions (68 vs 54), spread over more runs (73 vs 57 failed) | lesson 06.3 |
| Cost per solved suite task | 128 or 64 runs | Haiku 0.0034, GPT 0.0013, Flash-Lite 0.0136; Opus 0.125, Astra 0.080, Carbon 0.139 USD | lesson 06.4 |
| Gate, decisions | 9 workflows x model | Haiku and GPT: returns and escalations Go after 3,000 clean runs each (failure rate below 0.1%), visits No-Go after 250 (2 and 1 failures); all 12 visit failures of the three models are tickets without a slot in time that are also overdue, where D2 and the wording of D3 in the escalation workflow contradict each other; the same case not yet due 9 of 9 right for each model; Flash-Lite No-Go everywhere (3, 9, 13 failures in 250) | lessons 06.5, 06.6 |
| Visit proposals right in assist mode | 250 runs each | Haiku 99% (248/250, 97-100%), GPT 100% (249/250, 98-100%) | lesson 06.5 |
| Gate, cost of all nine tests | 13,250 runs | 12.0 USD; per run Haiku 0.0012, GPT 0.0005, Flash-Lite 0.0022 USD, as calculated in section 2 | lesson 06.5 |
| Pilot, agent wrong on the suite's cases | 477 tickets per model | Haiku 0.4% (2/477, 0-2%), GPT 0.2% (1/477, 0-1%), Flash-Lite 6% (27/477, 4-8%); simulated team wrong 6; reopened tickets not covered 9; the pilot is simulated from the generator, and Flash-Lite's rate is of the same order as its gate (25 failures in 750 runs) | lesson 06.7 |
| Flywheel, new cases before and after D5 and D6 | 24 tasks per case and model | reopened 0/24 to 24/24 for every model; Premium boundary and both history cases 24/24 on both versions | lesson 06.8 |
| Suite behind the gateway, personal values in the requests | 2,146 requests (three small models, 128 runs each) | 0 names, email addresses or serial numbers; 0 placeholders the vault did not issue; the same check finds them in requests sent without the gateway | lesson 06.11 |
| Suite behind the gateway, paired against the plain suite | 64 tasks x 2 trials per small model | pass@1 with gateway: Haiku 97% (124/128, 92-99%), GPT 98% (125/128, 93-99%), Flash-Lite 47% (60/128, 38-55%); differences to the plain suite -1.6 (-5.5 to +1.6), +0.8 (-3.1 to +4.7), +3.9 (-6.2 to +14.1) points, all inside the intervals; cost per suite task +2%, -2%, +4% (calculation from the recorded runs) | lesson 06.11 |
| Installer batches without a leak, by rule set | 3,000 generated batches | patterns only 0% (0/3000, 0.0-0.1%); with names (title and list) 11% (316/3000, 9-12%); with repeated names 20% (592/3000, 18-21%); 0 of 117,844 replaced spans outside personal data | lesson 06.12 |
| Pieces of personal data caught in the batches, all rules | 112,411 pieces | 95.3% per piece (107,115/112,411); email, phone, street, postcode, serial 100% each (18,000 each); names 76% (17,115/22,411, 76-77%): after Mr or Ms 100% (4,583/4,583), table form 51% (2,294/4,469, 50-53%), field and sentence forms 77% (6,868/8,948, 76-78%), first name alone 76% (3,370/4,411, 75-78%) | lesson 06.12 |
| Formats the generator does not write | 12 sentences (phone, email, postcode, street, serial) | 1 of 12 caught by the patterns, the email address in capitals | lesson 06.12 |
| Two rules for the places of names (exercise) | the same 3,000 batches | 98% clean (2,947/3000, 98-99%), 99.95% per piece; still below the 2,995 clean batches of 99.9 percent, and fitted to today's four styles | exercise 06.12 |
| Named-entity model (GLiNER PII, CPU) beside the rules, threshold 0.5 | the same 3,000 batches, model spans recorded | names 94% (21,044/22,411) with rules + model against 76% with rules; clean batches 63% (1,886/3000, 61-65%), the model with `repeat` alone 33% (989/3000, 31-35%); every remaining miss is a name in the table form, 69% caught there (3,102/4,469, 68-71%); error codes lost 23% (4,193/18,000), the rules lose none | lesson 06.13 |
| The model's threshold (exercise) | the same 3,000 batches, thresholds 0.3 to 0.9 | rules + model 87% clean at 0.3 (2,613/3000, 86-88%) to 49% at 0.9; error codes lost 53% to 1 of 18,000; with the model's serial numbers ignored, 0 codes lost at every threshold and 87% clean at 0.3, still below 2,995 | exercise 06.14 |
| Write guard, false refusals | 14,970 recorded episodes that passed (gate, pilot, suite) | 0; bound 0.020% | lesson 06.9 |
| Write guard, failed episodes with a refused write | 15, 15 and 134 failed episodes | Haiku 0% (0/15, 0-20%), GPT 27% (4/15, 11-52%), Flash-Lite 51% (69/134, 43-60%); let through: 85 steps left out, 21 missing emails, 2 later slots | lesson 06.9 |
| Tokens served on the assumed day, without and with quotas | one day, four tenants, a runaway hour of the chat app | search and support agent 92% without, 100% with quotas; the chat app 66% and 53%; the imports 27% and 9%, queued instead: done 46 and 47 minutes after arrival | lesson 06.10 and exercise 06.10 (calculation) |
| Audit chains | 2,146 entries | intact; a changed cost found at its entry; no personal value in any entry; cost per 1,000 requests GPT 0.20, Haiku 0.72, Flash-Lite 1.02 USD | lesson 06.10 |

What would change the decision: a frontier model better than its small model by more than the paired interval on the suite (then the test runs on it, at its price, or chapter 10 closes the gap with a trained model); a gate whose failures fall on a case the rules do not cover (then the customer decides first and the test starts again on fresh tasks); a pilot whose agent error rate on the suite's cases is clearly above the gate's (then the generator's mix does not match the customer's tickets, and the mix is re-estimated from the pilot before the next test).

## 6. Cost and operations

The test of a workflow costs one batch for a No-Go and 3,000 runs for a Go: 0.11 to 4.21 USD on the small models, measured. In operation the model costs about 1 USD per month with GPT Luna (report); the work that remains with people is 1.5 minutes per ticket in assist workflows and the weekly re-check of 50 live tickets per workflow. Rollout: shadow for the pilot week; then, with the signed report, live for the workflows with a Go and assist for the rest. Failure modes: the provider changes the model behind the name (mitigation: the model version is pinned in the configuration, and a change needs a new test); a case appears that the rules do not cover (mitigation: the assist queue and the dead letters show it, and the flywheel turns it into a decision and tasks); the failure rate of a live workflow rises (mitigation: the weekly re-check, which finds a rise to 0.5 percent within 12 weeks at 50 checks, or within two at 299); an outage of the provider (mitigation: retries, then the dead-letter topic to the team).

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Fresh tasks, one run each | a fixed suite with repeated trials | a bound without an assumption about correlation, in fewer runs |
| Sequential with stop at the first failure | the full plan always | a No-Go costs one batch; a Go costs the same |
| Zero failures allowed | one or two allowed | the cheapest Go; a plan with two allowed passes a good agent more often (lesson 06.1, exercise) at twice the runs |
| Decision per workflow | one decision for all | what is ready goes live, the rest stays in assist |
| Small models in the gate | frontier models in the gate | a full test costs 240 to 420 USD per frontier model, and on single tickets the suite shows no gap to close; one frontier batch of 250 (7 to 12 USD) would show whether the gap on visits is the model or the rules |
| Shadow pilot | live sampling | nothing is written before the report is signed |
| Report generated from the data | report written by hand | the report changes with the data, and CI checks that it is current |
| Keyed tokens with a vault at the customer | format-preserving fake values; redaction without restoration | the agent can still act on a value (send the email), the same value keeps its token across turns and the prompt cache, and deleting a key forgets a tenant |
| Fields by data map, rules and a local named-entity model in free text | rules alone; a recognizer hosted by a provider | complete where a map exists; the model raises clean batches from 20 to 87 percent and runs where the vault runs, so no text leaves to find the names; still far from 0.99997 per piece |
| A guard on signed invariants | a second model that reviews each write | deterministic, no false refusal in 14,970 episodes, and free; it cannot catch omissions, which stay with the gate and the re-checks |
| Quotas per tenant, batch work queued | one shared limit | one application's burst or bug stays its own problem; a queue serves the imports within the hour instead of refusing them |

Open: the visit workflow, whose gate failures are all one case: a ticket without a slot in time that is also overdue, where the signed D3 excepts visit tickets under D2 but its wording in the escalation workflow does not; the lab corrects the wording, the customer confirms it, and a new test runs on fresh tickets; that test also measures D2 alone, on which Haiku slipped once in the pilot (a visit without a slot that was not yet overdue); multiplicity: nine gates each at 5 percent, so the chance that at least one of the two live workflows of the chosen model is a false Go can reach about 10 percent, which the weekly re-check covers; the gate of a frontier model in a workflow where the small models fail, capped at one batch to learn its failure rate at a known price; a tool that computes the boundaries the failures fall on (dates, hours, slots), which chapter 04's error analysis already named, and a new test after it; the customer's mix estimated from the pilot instead of assumed; whether a person's approval in assist mode is as reliable as the review assumes, which the weekly re-check can measure; the manifests on a cluster: they are checked against the Kubernetes schemas and the queue was run on its own, but no agent image exists yet, nothing was applied, and neither the gateway nor the bucket's 180-day rule is in them; the router of chapter 11, which decides per ticket, from the request alone and before any run, which model handles it, trained on the rows of this chapter's stores; it refines the decision per workflow and does not replace the gate.

Next: the customer wants the agent on the batches of service requests from its installer partners, long requests with several tickets each, at an assumed 30,000 a month. They carry end customers' names and addresses, which the customer's data protection agreement allows to be processed only on systems it controls in the EU. That condition decides, and no model behind a provider API meets it. The price does not decide it: at the measured cost per suite task the small models handed over would cost 37 to 100 USD a month, since the deployment splits every batch into tickets, and the frontier models, ahead only on the long requests, bound it at 2,400 to 4,200 USD if the batches needed one (calculations, in the report). The gateway of lessons 06.11 to 06.14 is not an answer for them: in the installers' free text 87 percent of the batches come through without a leak with rules and a local named-entity model, far from 2,995 in a row, and pseudonymized data stay personal data for the customer that holds the key. That is the question of Act II: a model of a few billion parameters, post-trained on this environment (chapter 10) and served on hardware in the EU, at the reliability shown here, with that range as the API cost it replaces.
