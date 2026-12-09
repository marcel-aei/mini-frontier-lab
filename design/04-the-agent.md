# Design Doc 04 · An Agent That Handles the Customer's Tickets

**Chapter:** [04 The Agent](../act-1-rented-intelligence/04-the-agent/) · **As of:** 2026-12-09 · **Customer:** the support team wants returns, technician visits and escalations done, not only explained; can an agent do them in the company's systems, and how do we know it does the right thing on every ticket?

Written in the format of a system design round: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. Prices are those of `lab.core.cost` (`AS_OF` 2026-12-09).

**State of the numbers.** The model measurements of this chapter (sections 5 and 6, marked *synthetic*) come from synthetic cassettes: a scripted agent with assumed error rates. They show the method and are replaced when the chapter is recorded with the workflow *Record fixtures*. The crash simulation and the sandbox checks do not depend on a model and are final.

## 1. Problem and requirements

- **Functional:** handle a ticket of three workflows end to end: issue an RMA or refuse it (return window, installed units), book the earliest technician slot within the plan's response time or escalate, escalate a ticket that has been open too long or leave it. Act only as the workflow allows, never twice. Work in the systems that have an API and in the returns portal, which has none.
- **Non-functional:** at most one wrong write per 1,000 tickets before the agent may act alone; no repeated write after a crash; cost per ticket known in advance; every write traceable to a step of a run.
- **Out of scope:** the customer talking to the agent directly (the agent works for the support team), approvals and permissions per action (chapter 05 adds a human in the loop and prompt-injection tests), and running the agent at scale (chapter 13).

## 2. Back of the envelope

All rows are calculations.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Required success per ticket | 1,000 tickets a day, at most one wrong write | 1 - 1/1,000 | 99.9 percent per ticket, so pass^k matters, not pass@1 |
| Runs to show it | zero failures, 95 percent confidence | rule of three: 3 / 0.001 | 3,000 runs without a failure |
| pass^8 at 90 percent per trial | independent trials | 0.9^8 | 0.43; with failures on half of the tasks 0.58 |
| Tokens per ticket, skills | 5 requests, the prompt grows from about 800 to 1,250 tokens | measured mean (*synthetic*) | about 5,000 tokens, 0.05 ct with claude-haiku-5-5 |
| Tokens per ticket, everything in the prompt | 4 requests of about 19,000 tokens | 4 x 19,000 | 76,000 tokens, about 15 times as many |
| Portal task of m screens | prompt a + b j per request, fitted a about 400, b about 110 | m a + b m (m + 1) / 2 | 10 screens about 10,000 tokens, 30 screens about 63,000 (exercise 04.6) |
| Repeated writes without keys | crash 1 in 2,000 steps, 4 writes per task, 30 percent of a step between write and journal | 1,000 x 4 x 0.3 / 2,000 | 0.6 per day at 1,000 tickets |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| A fixed workflow per ticket type | code calls the model only to classify | lowest | every exception of a workflow is a code change |
| Agent with the REST API as one tool | the model calls method, path, body | low effort to build | dates, codes and filters left to the model; no guards |
| Agent with designed tools | one tool per action, results in the units of the decision, guards | a day of tool design per workflow | the tools encode the workflow; a changed policy needs a tool change |
| Knowledge in the prompt | every workflow and document in the system prompt | about 15 times the tokens per ticket | grows with every document; attention spread thin |
| Skills | names in the prompt, instructions loaded on demand | one extra step per workflow | the agent can skip loading a skill |
| Subagent for knowledge | a second agent with its own context answers questions | about 10 percent more tokens than skills | a second loop to debug; answers can drop details |
| Restart after a crash | run the task again | every model call and write again | repeated writes |
| Journal and resume, with idempotency keys | log each step, replay, key every write | one write to a log per step | keys must reach every system that writes |
| Computer use for the portal | screens and input actions | about twice the steps, growing context | slower, less reliable, injection through the screen |

## 4. Decision

An agent with designed tools, the workflows as skills, a journal with resume, and an idempotency key on every write; the portal through computer use until it gets an API. The deciding arguments: the customer's requirement is about pass^k, not pass@1, and every failure that the tools prevent by construction (a second RMA, a date subtracted wrong) is a failure that cannot appear on the third trial; skills keep the longest context under a tenth of the static prompt's; and a crash between a write and its journal entry is rare but certain at 1,000 tickets a day, while a key makes it harmless.

The agent does not act alone yet. Its pass^4 on 24 tasks has an interval of about 30 points (*synthetic*), far from the 99.9 percent the customer needs. Until chapter 05 has an eval of several hundred tasks and a human approves each write, the agent proposes and a person confirms.

```mermaid
flowchart LR
    ticket["ticket from the team"] --> agent["agent loop"]
    agent -- "load_skill" --> skills[("skills")]
    agent -- "get_ticket · get_product · list_free_slots" --> api["support API"]
    agent -- "create_rma · book_visit · escalate_ticket<br/>+ idempotency key" --> api
    agent -- "click · type_text" --> portal["returns portal<br/>(no API)"]
    agent --> journal[("journal<br/>one line per step")]
    journal -- "resume after a crash" --> agent
    api --> verifier["verifier<br/>expected writes"]
    portal --> verifier
```

## 5. Measurement

Designed agent: 24 tasks of the customer with seed 0, four trials each, the default model of each provider (lesson 04.1). Other designs: two trials each, compared with the first two trials of the designed agent.

| Measurement | n | Result | Source |
|---|---|---|---|
| Verifier controls, seeds 0 to 4 | 24 tasks x 5 | oracle 100% (24/24, 86-100%) each; null agent 33% (8/24, 18-53%) each, the tasks without a write | lesson 04.1, checkpoint |
| Designed agent, pass@1 (*synthetic*) | 96 runs per provider | 88 to 95% (84 to 91 of 96) | lesson 04.1 |
| Designed agent, pass^4 (*synthetic*) | 24 tasks per provider | 58% (14/24, 39-76%) to 79% (19/24, 60-91%) | lesson 04.1 |
| REST API against designed tools (*synthetic*) | 144 runs, three providers | 77% (111/144, 70-83%) against 89% (128/144, 83-93%) | lesson 04.2 |
| Everything in the prompt, skills, subagent (*synthetic*) | 48 runs per bar | success within each other's intervals (81 to 96%); 75,000 against 4,600 to 5,500 prompt tokens per task | lesson 04.3 |
| Crash after a write, restart / resume / resume with keys | 120 tasks per phase, 5 customers | after the tool: 25% (30/120, 18-33%), 25% (30/120, 18-33%), 100% (120/120, 97-100%) clean | lesson 04.4 (simulation) |
| Crash in the model call, resume | 240 crash points | 100% (240/240, 98-100%) clean, one extra model call | exercise 04.4 (simulation) |
| Mutants of the lab's code caught by its tests | 7 mutants | 6 caught, 1 survives (the idf of BM25) | lesson 04.5, exercise 04.5 |
| Coding agent, accepted by the tests (*synthetic*) | 18 runs per provider | 100% (18/18, 82-100%) each, original line restored in all | lesson 04.5 |
| Portal against designed tools, return tasks (*synthetic*) | 32 runs per bar | 56 to 81% against 72 to 100%; 9 against 5 steps per task | lesson 04.6 |

What would change the decision: real models whose pass^4 with skills falls clearly below the static prompt (the agent fails to load what it needs), or failures that the designed tools do not reduce.

## 6. Cost and operations

Per ticket with the designed agent and skills, about 5 requests and 5,000 prompt tokens: 0.05 ct with claude-haiku-5-5 or gpt-6-luna, 0.15 ct with gemini-3.5-flash-lite (*synthetic* token counts). At 1,000 tickets a day that is 0.5 to 1.5 USD a day; the static prompt would cost 15 times as much, about 6 times with prompt caching (exercise 04.3). A portal task costs 55 to 66 percent more than the same task with tools.

Failure modes: the agent acts where the workflow forbids it (the most frequent failure in the synthetic data; mitigation: tools that state the deciding numbers, refusal tasks in the eval); a crash between a write and its journal entry (keys); a skill that is not loaded (the eval checks the trace, chapter 05); a screen that contains instructions (chapter 05 tests prompt injection); a step limit reached without an answer (the run is marked failed, never retried blindly). Rollout: the agent proposes, a person confirms, until pass^k on a larger eval meets the requirement.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Designed tools | the REST API as one tool | failures prevented by construction do not depend on the trial |
| Skills | everything in the prompt | a fifteenth of the tokens, no measurable loss on these tasks (*synthetic*) |
| Skills in the main agent | a subagent | the subagent only pays off when its research would flood the main context |
| Idempotency keys | exactly-once delivery | keys are simple, testable and survive any crash point |
| Accessibility tree | screenshots | fewer tokens and exact element numbers; screenshots where no tree exists |
| Pooled thresholds in the checkpoint | one threshold per provider | the check is about the agent and the eval, not about one model |

Open: an eval large enough for the customer's requirement, a calibrated judge for the agent's replies, and prompt injection through tool results and screens (chapter 05); training a model on this environment (chapter 10).
