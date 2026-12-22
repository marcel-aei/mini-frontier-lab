# Chapter 06 · The First Customer

**Act I · Rented Intelligence** · 14 lessons, 1 program, 1 build session, 15 exercises, 1 checkpoint · branch `stage/06-the-first-customer`

## The customer's problem

The customer will hand its support workflows to the agent only if the agent handles at least 99.9 percent of the tickets right, and wants a yes or no per workflow. Chapter 05 built the instrument for the answer and left the questions that only the customer can decide: whether the agent may act beyond what a request names, what happens to a visit without a slot in time when the ticket is not yet due for escalation, and who approves the agent's writes until the requirement is shown. Chapter 01 left one more: whether a small model is good enough, or whether the work needs the largest models of each provider. And once the agent runs in production, every request carries the names and addresses of the customer's customers to a model provider, and every application that calls a model shares one account: the customer wants to know what leaves its systems, what stops a wrong write, and who pays for what. The handover has to answer all of them with numbers the customer can sign.

## The problem

A requirement of 99.9 percent is a statement about a failure rate that a test can only bound from above, and the bound needs about 3,000 runs without a single failure. A suite of 64 tasks repeated cannot show it, because repeated runs of one task are correlated; fresh tasks can, drawn in the mix in which the customer's tickets arrive. The test costs its runs times the price of a run, which decides which model can be tested at all; it stops at the first failure, so a No-Go is cheap and only a Go costs the full plan. And a test drawn from the lab's generator knows only the cases the lab thought of: before a workflow goes live, the agent has to see the customer's real traffic without being able to change anything, and whatever that traffic shows has to flow back into the suite. In production, finally, the agent sits behind a gateway: the place where personal data are replaced before a request leaves, where a write is checked before it happens, and where each application gets its quota and its bill. The write guard sits in front of the systems, not in front of an agent, so it holds between agents as well: in a pipeline of roles (lesson 04.14) it checks the executor's writes against the signed invariants whatever the handoff said, which is the check a trusting executor does not make.

## What the lab can do afterwards

Write a reliability requirement as a test plan and read its operating characteristic; compare a small model with a frontier model on the same tasks, paired, with pass^k and the cost per solved task; run a sequential handover test per workflow and cut the scope to what passed, with a person approving the agent's proposals in the rest; run a shadow pilot, settle every disagreement against the signed rules and send what they do not cover to the customer; turn the pilot's failures into new tasks and measure them before and after the rules change; put a gateway in front of the providers that replaces personal data by tokens and restores them, and measure what gets through, in structured fields and in free text, with rules and with a named-entity model that runs on the customer's CPU; check every write against the signed invariants before it happens, give every tenant a quota, and keep an audit log that shows a change; and generate the go/no-go report and the deployment settings from the measurements.

```mermaid
flowchart LR
    open["open questions<br/>of chapters 04 and 05"] --> rules["signed workflows<br/>decisions D1 to D4"]
    rules --> suite["suite<br/>6 models · 64 tasks x 2"]
    suite -- "model and cost per run" --> gate{"gate per workflow<br/>fresh tickets · stop at first failure"}
    gate -- "Go" --> live["live<br/>agent writes alone"]
    gate -- "No-Go" --> assist["assist<br/>a person approves"]
    live --> gateway["gateway<br/>pseudonyms · write guard<br/>quotas · audit log"]
    assist --> gateway
    rules --> pilot["shadow pilot<br/>500 simulated tickets"]
    pilot -- "disagreements" --> review{"reviewer<br/>signed rules"}
    review -- "not covered" --> customer["customer decides<br/>D5, D6"]
    review -- "agent wrong" --> flywheel[("flywheel<br/>new cases in the suite")]
    customer --> flywheel
    gate --> report["go/no-go report<br/>+ agent settings"]
    flywheel --> suite
```

## Lessons

### The requirement and the model

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 06.1 | [The Requirement as a Number](lessons/01-the-requirement-as-a-number.ipynb) | What does "99.9 percent reliable" demand as a test? | A plan, not a rate: 2,995 runs without a failure, which an agent at exactly 0.1 percent passes only 5 times in 100 |
| 06.2 | [Fresh Tasks or Repeated Trials](lessons/02-fresh-tasks-or-repeated-trials.ipynb) | Is a second run of a task worth as much as a new task? | No: at a correlation of 0.85 it is worth little, so the handover runs 2,995 fresh tasks once each |
| 06.3 | [Small Model or Frontier Model](lessons/03-small-model-or-frontier-model.ipynb) | Is a small model good enough, and how much better are the frontier models? | With the signed workflows Haiku and GPT Luna solve 98 and 97 percent; the frontier models solve every task, 1.6 and 3.1 points better, almost all on long requests |
| 06.4 | [The Cost per Solved Task](lessons/04-the-cost-per-solved-task.ipynb) | Which model is cheaper once the failures are counted? | The small ones, on the single tickets the deployment hands over: there both solve every run, at 37 to 62 times less per solved task |

### The handover test

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 06.5 | [Go or No-Go per Workflow](lessons/05-go-or-no-go-per-workflow.ipynb) | Which workflows pass the test? | Returns and escalations: 3,000 tickets each without a failure. Visits stop after the first batch |
| 06.6 | [The Failure That Stopped the Gate](lessons/06-the-failure-that-stopped-the-gate.ipynb) | What stopped the visit gate? | One kind of ticket, where two signed rules contradict each other: 12 of 69 overdue tickets without a slot failed, none of 27 others |
| 06.7 | [A Shadow Pilot](lessons/07-a-shadow-pilot.ipynb) | Does the agent hold up beside the team on a real week of tickets? | Wrong on 2 and 1 of 500 tickets, all in cases the suite has, consistent with the gate |
| 06.8 | [The Data Flywheel](lessons/08-the-data-flywheel.ipynb) | How do the pilot's findings become tasks, and what did the new rules change? | The reopened ticket: 0 of 24 on the signed rules, 24 of 24 after the new rule; the other new cases were already handled |

### The gateway

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 06.9 | [A Guard Before Every Write](lessons/09-a-guard-before-every-write.ipynb) | What does a guard on the signed invariants refuse, and what can it not see? | No passing write in 14,970 episodes; 69 forbidden writes of Flash-Lite; none of the steps an agent leaves out |
| 06.10 | [Quotas and the Audit Log](lessons/10-quotas-and-the-audit-log.ipynb) | How does the gateway keep one tenant from starving the others, and keep a record of every request? | A quota per tenant puts the runaway's cost on the runaway; a hash chain breaks at the first changed entry |
| 06.11 | [Pseudonyms Before the Model](lessons/11-pseudonyms-before-the-model.ipynb) | Can personal data in fields stay in the customer's systems without costing the agent? | Yes: nothing personal in 2,146 requests, every difference in success inside its interval |
| 06.12 | [Names in Free Text](lessons/12-names-in-free-text.ipynb) | Can rules find every piece of personal data in free text? | 95 percent of the pieces, but only 20 percent clean batches, and every miss is a name |
| 06.13 | [A Local Model for Names](lessons/13-a-local-model-for-names.ipynb) | What does a named-entity model on the customer's CPU add? | Names caught from 76 to 94 percent, clean batches from 20 to 63 percent |
| 06.14 | [Where Batches Still Leak](lessons/14-where-batches-still-leak.ipynb) | Can any setting of the detector reach 2,995 clean batches? | No: the table form still leaks, and the model replaces error codes it should leave alone |

### Report and build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 06.15 | [The Report and the Deployment](lessons/15-report-and-deployment.py) (program) | What does the customer sign, and what gets deployed? | The go/no-go report and the agent's settings, generated from the measurements; the Kubernetes manifests in [`deploy/`](deploy/) |
| 06.16 | [Build: The Handover](lessons/16-build-the-handover.py) | How are the handover and the gateway built? | `lab.handover` and `lab.gateway` in six commits, accepted against the recorded scenarios |

The generated report for the customer: [go-no-go-report.md](go-no-go-report.md).

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 06.1 | A plan that passes an agent at 0.02 percent with 80 percent and one at 0.1 percent with at most 5 percent, and its cost | [`ex01_test_plan.py`](solutions/ex01_test_plan.py) |
| 06.2 | 3,000 runs as fresh tasks or as repeated trials, and what a second trial is worth per provider | [`ex02_fresh_or_repeated.py`](solutions/ex02_fresh_or_repeated.py) |
| 06.3 | pass@1 and pass^2 of the small models per level | [`ex03_pass_hat_two_by_level.py`](solutions/ex03_pass_hat_two_by_level.py) |
| 06.4 | The cost per task with a person for the failures, and the break-even price of each frontier model | [`ex04_cost_with_people.py`](solutions/ex04_cost_with_people.py) |
| 06.5 | The expected cost of the next attempt after a fix, and the tickets the agent would then handle alone | [`ex05_next_attempt.py`](solutions/ex05_next_attempt.py) |
| 06.6 | Overdue against not yet due: how unlikely the clean record is by chance, and the test D2 alone needs | [`ex06_overdue_or_not.py`](solutions/ex06_overdue_or_not.py) |
| 06.7 | How many pilot tickets show a rare case five times, and which of the team's errors the agent would catch | [`ex07_pilot_size.py`](solutions/ex07_pilot_size.py) |
| 06.8 | The new cases per model before and after the rules, and the tasks a bound of 1 percent needs | [`ex08_new_cases.py`](solutions/ex08_new_cases.py) |
| 06.9 | The writes the guard refuses per model, by invariant, and the failures it lets through | [`ex09_refusals_by_invariant.py`](solutions/ex09_refusals_by_invariant.py) |
| 06.10 | A queue for the installer imports that drains with the capacity the other tenants leave, instead of refusals | [`ex10_batch_lane.py`](solutions/ex10_batch_lane.py) |
| 06.11 | The gateway's cost per run and its paired effect per level | [`ex11_gateway_cost.py`](solutions/ex11_gateway_cost.py) |
| 06.12 | Two rules for the places where the partners write names, measured on the same batches, and how many pieces a batch may carry for 99.9 percent clean batches | [`ex12_detector_rule.py`](solutions/ex12_detector_rule.py) |
| 06.13 | Names caught by form for rules, model and both | [`ex13_names_by_detector.py`](solutions/ex13_names_by_detector.py) |
| 06.14 | The model's threshold between leaked names and lost error codes, and the model used only for what the rules cannot see | [`ex14_threshold.py`](solutions/ex14_threshold.py) |
| 06.15 | How fast the weekly re-check finds a live workflow that got worse | [`ex15_monitoring.py`](solutions/ex15_monitoring.py) |

```bash
make exercises CHAPTER=06
```

## Interview exercise (without AI)

How many runs without a failure show 99.9 percent with 95 percent confidence, and what is the rule of thumb? What is the chance that an agent with a true failure rate of 0.05 percent passes that plan? A suite of 500 tasks with 6 trials each and an intra-class correlation of 0.3 passes cleanly: how many independent runs is that worth, and what does it bound? A test stops at its first failure; an agent fails 1 percent of tickets and a run costs 0.2 cents: what do a No-Go and a Go cost? In a pilot of 500 tickets the team errs on 1 percent and the agent on 2 percent: how many disagreements do you expect? What does a Go in a workflow with a quarter of 2,200 monthly tickets save at a tenth of an hour per ticket and 45 USD per hour? Reference solution for comparing afterwards: [`interview_handover_sizing.py`](solutions/interview_handover_sizing.py).

## The next question

With returns and escalations live, the customer wants the agent on a second channel: the batches of service requests from its installer partners, long requests with several tickets each, at an assumed 30,000 a month. They carry the names and addresses of end customers, which the customer's data protection agreement allows to be processed only on systems it controls in the EU. That condition decides, and no model meets it through a provider's API: the agent runs in an EU region, but every request goes to the provider, and Anthropic's responses report `inference_geo: global` while the other providers report no region at all. The price does not decide it. Split into tickets as in this chapter, the batches would cost 37 to 100 USD a month on the small models handed over; the frontier models, ahead only on the long requests (lesson 06.3), bound it at 2,400 to 4,200 USD if the batches needed one (calculations, in the report). The obvious engineering answer, a gateway that keeps the personal data from leaving, does not reach the bar: in the installers' free text 20 percent of the batches come through without a leak with rules, 87 percent with a local named-entity model beside them, far from 2,995 clean batches in a row, and pseudonymized data stay personal data for the customer who holds the key (lessons 06.11 and 06.13). Lessons 06.11 and 06.13 measure the gateway against it; Act II answers it with a model the lab post-trains on this environment and serves on hardware in the EU, starting in chapter 07 with how a model is made.

## Design doc

[design/06-the-first-customer.md](../../design/06-the-first-customer.md): the handover of the support workflows, the choice between a small and a frontier model, the test plan and its cost, the scope cut, the pilot, the gateway in front of the providers, and the deployment.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the requirement as a plan, the verifier sound on the signed workflows, the act number measured for six models, a decision per workflow that follows the plan, outcome tables that replay from their recordings, a complete pilot and flywheel, and a report and deployment that follow from the measurements.

```bash
make checkpoint CHAPTER=06
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/handover/requirement.py` | the exact bound, the runs a plan needs, its operating characteristic, the bounds of a suite, the cost of a demonstration |
| `src/lab/handover/rules.py` | the customer's decisions and the three versions of the workflows |
| `src/lab/handover/traffic.py` | the customer's mix, the handover tasks, the new cases and the pilot week |
| `src/lab/handover/store.py` | one row per episode, the kept recordings and the audit that replays them |
| `src/lab/handover/gate.py` | the sequential plan, the decision per workflow, the modes and the routing |
| `src/lab/handover/pilot.py` | the simulated team, the comparison and its verdicts |
| `src/lab/handover/flywheel.py` | the work list from the pilot's failures |
| `src/lab/handover/report.py` | the go/no-go report and the agent's settings |
| `src/lab/handover/examples.py` | the recorded scenarios of the chapter |
| `src/lab/gateway/pii.py` | the vault of keyed tokens, the detector for free text, replacement by field and by text, restoration |
| `src/lab/gateway/batches.py` | the installer partners' batches with the ground truth of every piece of personal data, and the rule-based detector they are measured with (`lab.data.pii` re-exports both for chapter 08) |
| `src/lab/gateway/ner.py` | the recorded spans of a local named-entity model (GLiNER) on the installer batches, read back above a threshold |
| `src/lab/gateway/gateway.py` | the gateway client: quota, pseudonyms out, request checks, restoration in, audit |
| `src/lab/gateway/guard.py` | the request checks and the write guard on the signed invariants |
| `src/lab/gateway/quota.py` | the token bucket per tenant and the share of a day's demand the provider serves |
| `src/lab/gateway/audit.py` | the audit log chained by hashes, and the chargeback |
| `src/lab/gateway/examples.py` | the scenarios of lessons 06.9 to 06.14 |
| `deploy/base/` | the deployment on Kubernetes, every workflow in shadow: ticket queue, agent, network rules, tickets for people |
| `deploy/handover/` | the same deployment with the modes of the signed report |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Hanley and Lippman-Hand: If nothing goes wrong, is everything all right? (1983)](https://doi.org/10.1001/jama.1983.03330370053031): the rule of three for zero events
- [Clopper and Pearson: The use of confidence or fiducial limits illustrated in the case of the binomial (1934)](https://doi.org/10.1093/biomet/26.4.404): the exact bound of `upper_bound`
- [Wald: Sequential tests of statistical hypotheses (1945)](https://doi.org/10.1214/aoms/1177731118): tests that decide as soon as the data allow, the idea behind the gate
- [Yao et al.: τ-bench (2024)](https://arxiv.org/abs/2406.12045): pass^k for tool-using agents in customer service
- [Google SRE book: Service level objectives](https://sre.google/sre-book/service-level-objectives/) and [Canarying releases](https://sre.google/workbook/canarying-releases/): error budgets, and releasing to a small share of traffic first
- [Sculley et al.: Hidden technical debt in machine learning systems (2015)](https://papers.nips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems): feedback loops and the cost of keeping a model in production
- [EDPB: Guidelines 01/2025 on pseudonymisation](https://www.edpb.europa.eu/our-work-tools/documents/public-consultations/2025/guidelines-012025-pseudonymisation_en): what pseudonymization achieves under the GDPR and what it does not, the background of lesson 06.11
- [Microsoft Presidio](https://github.com/microsoft/presidio): an open detector and anonymizer for personal data, with pattern rules and trained recognizers, measured the same way as the detectors of lessons 06.12 and 06.13
- [Inan et al.: Llama Guard (2023)](https://arxiv.org/abs/2312.06674): a model that labels requests and answers against a policy, the moderation classifier that lesson 06.9 leaves to the judges' method of lesson 05.5
- [OWASP Top 10 for LLM applications](https://genai.owasp.org/llm-top-10/): sensitive information disclosure, excessive agency and unbounded consumption, the risks the gateway answers
- [Crosby and Wallach: Efficient data structures for tamper-evident logging (2009)](https://www.usenix.org/legacy/event/sec09/tech/full_papers/crosby.pdf): from the hash chain of lesson 06.10 to logs whose entries can be proved one by one
- [Kubernetes: Declarative Management with Kustomize](https://kubernetes.io/docs/tasks/manage-kubernetes-objects/kustomization/): the base and overlay of `deploy/`
- [RabbitMQ: Quorum Queues](https://www.rabbitmq.com/docs/quorum-queues): the delivery limit that sends a failing ticket to a person

## A note on the cassettes and stores

The suite's cassettes in `data/fixtures/06` store a SHA-256 digest of each request body, as in chapter 05. The gate, the pilot and the flywheel run thousands of episodes; their cassettes would weigh hundreds of megabytes, so they are kept as stores (`lab.handover.store`): one row per episode with the verifier's decision, the writes, the tokens and the cost, and the full recording of every failed episode, every disagreement of the pilot and a fixed sample of the rest. The checkpoint replays every kept recording and checks that it gives its row again.

The files in this commit are recorded API responses: the suite on three small and three frontier models, the gate, the pilot and the flywheel on the small models, 42.70 USD in all, of which about 27 USD were the frontier models on the suite (a first, discarded Carbon attempt included). The recording guards itself (`lab.clients.guard`): a smoke run first, a budget, and a stop on answers cut off at `max_tokens`, which caught Gemini Carbon spending its whole output limit on thinking; it now gets 16,384 tokens. See [docs/api-keys.md](../../docs/api-keys.md). The suite behind the gateway (`gateway-suite-<model>.json`, lesson 06.11) was recorded on its own with the workflow's input `only: gateway`, for 1.37 USD. The named-entity model of lesson 06.13 makes no API call: `scripts/record_chapter06_ner.py` runs it on a CPU and stores its spans in `ner-gliner-pii.json`. The synthetic generator (`scripts/synthetic_chapter06.py`, `make fixtures`) refuses to overwrite recorded files and adds only the gateway's when the rest is recorded.
