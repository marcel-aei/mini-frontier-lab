# Design Doc 04 · An Agent That Handles the Customer's Tickets

**Chapter:** [04 The Agent](../act-1-rented-intelligence/04-the-agent/) · **As of:** 2026-12-09 · **Customer:** the support team wants returns, technician visits and escalations done, not only explained; can an agent do them in the company's systems, and how do we know it does the right thing on every ticket?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. Prices are those of `lab.core.cost` (`AS_OF` 2026-12-09).

## 1. Problem and requirements

- **Functional:** handle a ticket of three workflows end to end: issue an RMA or refuse it (return window, installed units), book the earliest technician slot within the plan's response time or escalate, escalate a ticket that has been open too long or leave it. Act only as the workflow allows, never twice. Work in the systems that have an API and in the returns portal, which has none.
- **Non-functional:** at most one wrong write per 1,000 tickets before the agent may act alone; no repeated write after a crash; cost per ticket known in advance; every write traceable to a step of a run.
- **Out of scope:** the customer talking to the agent directly (the agent works for the support team), approvals and permissions per action (chapter 05 tests prompt injection and bounds the tools by the request, chapter 06 puts a person in front of each write until the requirement is met), and running the agent at scale (chapter 13).

## 2. Back of the envelope

All rows are calculations.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Required success per ticket | 1,000 tickets a day, at most one wrong write | 1 - 1/1,000 | 99.9 percent per ticket, so pass^k matters, not pass@1 |
| Runs to show it | zero failures, 95 percent confidence | rule of three: 3 / 0.001 | 3,000 runs without a failure |
| pass^8 at 90 percent per trial | independent trials | 0.9^8 | 0.43; with failures on half of the tasks 0.58 |
| Tokens per ticket, skills | 4 to 5 requests, measured (lesson 04.1) | mean over 96 runs per provider | 3,400 to 7,000 prompt tokens, 0.04 to 0.18 ct |
| Tokens per ticket, everything in the prompt | 4 requests of about 19,000 tokens | 4 x 19,000 | 76,000 tokens, about 15 times as many (measured: 68,000 to 108,000) |
| Portal task of m requests | prompt a + b j per request, fitted on the recorded runs: a 224 to 806, b 94 to 244 tokens | m a + b m (m + 1) / 2 | 10 requests 7,400 to 21,500 tokens, 30 requests 50,000 to 138,000, about 6.5 times as many (exercise 04.6) |
| Prompt tokens of a queue of L tickets, one loop | a L + b L^2, fitted on the queues of lesson 04.7 (synthetic until recorded): a 3,000 to 3,700, b 340 to 390 tokens | per ticket a + b L | 32 tickets: about 15,000 tokens per ticket, three times a single ticket (exercise 04.7) |
| Same queue, deep agent | a 5,900 to 6,400, b 180 to 200 tokens (synthetic) | (a_deep - a_loop) / (b_loop - b_deep) | the deep agent reads fewer tokens per ticket from about 14 to 17 tickets on |
| Error of a pipeline of two agents | triage wrong at rate eps_t, a wrong handoff carried out at rate rho, executor errs alone at eps_e | eps_t rho + eps_e | with eps_t 0.1: an executor that trusts (rho near 0.8) passes on 8 errors per 100 tickets, one that checks (rho 0.2) 2 |
| Repeated writes without keys | crash 1 in 2,000 steps, 4 writes per task, 30 percent of a step between write and journal | 1,000 x 4 x 0.3 / 2,000 | 0.6 per day at 1,000 tickets |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| A fixed workflow per ticket type | code calls the model only to classify | lowest | every exception of a workflow is a code change |
| Agent with the REST API as one tool | the model calls method, path, body | low effort to build | dates, codes and filters left to the model; no guards |
| Agent with designed tools | one tool per action, results in the units of the decision, guards | a day of tool design per workflow | the tools encode the workflow; a changed policy needs a tool change |
| Knowledge in the prompt | every workflow and document in the system prompt | about 15 times the tokens per ticket | grows with every document; attention spread thin |
| Skills | names in the prompt, instructions loaded on demand | one extra step per workflow | the agent can skip loading a skill |
| Subagent for knowledge | a second agent with its own context answers questions | 40 to 90 percent more tokens than skills | a second loop to debug; answers can drop details |
| Restart after a crash | run the task again | every model call and write again | repeated writes |
| Journal and resume, with idempotency keys | log each step, replay, key every write | one write to a log per step | keys must reach every system that writes |
| Computer use for the portal | screens and input actions | about twice the steps, growing context | slower, less reliable, injection through the screen |
| One loop for a queue | the whole queue in one context | tokens per ticket grow with the queue | the history of earlier tickets crowds the current one |
| Deep agent for a queue | a lead with plan file, workspace and compaction hands each ticket to a worker | about half again as many tokens per ticket on short queues, fewer from about 16 tickets on | a lead that loses its plan; workers that repeat the system prompt |
| Fan-out of independent tickets | one worker per ticket, side by side | tokens of the tickets one at a time; wall clock of the slowest | breaks on shared state such as the calendar |
| Pipeline of roles | triage decides with read tools, an executor writes | more tokens than one agent, no time saved | errors travel at the handoff unless the executor checks |

## 4. Decision

An agent with designed tools, the workflows as skills, a journal with resume, and an idempotency key on every write; the portal through computer use until it gets an API. The deciding arguments: the customer's requirement is about pass^k, not pass@1, and every failure that the tools prevent by construction (a second RMA, a date subtracted wrong) is a failure that cannot appear on the third trial; skills keep the longest context under a tenth of the static prompt's; and a crash between a write and its journal entry is rare but certain at 1,000 tickets a day, while a key makes it harmless. The recorded runs support each part: the designed agent with skills is the only design without a failure for any provider, the failures of the other designs are arithmetic left to the model (raw API, portal) or actions invited by knowledge the request did not need (static prompt, subagent). For the static prompt that is a qualified finding: all 10 of its failures are escalations of overdue tickets, which the specification neither demands nor forbids, so against it skills win on cost and context, and on accuracy only once the customer has settled that rule.

For long queues the lab runs the deep agent only above the crossover length that lesson 04.7 fits (about 16 tickets on the synthetic runs, to be confirmed by the recording) and the designed loop below it. Independent tickets may fan out to workers when the wall clock matters; visits stay with one agent, because they share the calendar. The lab does not split one ticket across roles: on the synthetic runs a pipeline is no more accurate than one agent with all the tools and costs more, and if the customer's permission model ever requires an agent without write access, the executor checks every handoff against the workflow, since an executor that trusts passes on most wrong ones.

The agent does not act alone yet. It solved all 24 tasks in all four trials for every provider, but that means the eval is saturated, not that the requirement is met: 288 runs without a failure, all providers pooled, only bound the failure rate per run below about 1 percent (rule of three), ten times the one in 1,000 the customer accepts, which takes about 3,000 runs without a failure. Until an eval of that size exists (chapters 05 and 06) and the customer has signed the go-live, the agent proposes and a person confirms each write.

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
| Designed agent, pass@1 | 96 runs per provider | 100% (96/96, 96-100%) for each provider | lesson 04.1 |
| Designed agent, pass^4 | 24 tasks per provider | 100% (24/24, 86-100%) for each provider: the eval is saturated | lesson 04.1 |
| Designs with failures, pass^k against $p^k$ | 8 provider-design pairs | pass^k never below $p^k$, above it in the 5 pairs where a task failed more than once: failures repeat on the same tasks (Gemini portal: $p^4$ 0.32, pass^4 0.75) | lesson 04.1 |
| REST API against designed tools | 144 runs, three providers | 95% (137/144, 90-98%) against 100% (144/144, 97-100%); Gemini 88% (42/48, 75-94%); all 7 failures are date, hour or slot arithmetic | lesson 04.2 |
| Everything in the prompt, skills, subagent | 144 runs each, three providers | 93% (134/144, 88-96%), 100% (144/144, 97-100%), 92% (133/144, 87-96%); 68,000 to 108,000 against 3,400 to 7,000 prompt tokens per task | lesson 04.3 |
| Static prompt, OpenAI: escalations of overdue tickets in other tasks | 48 runs | 9 failures, 81% (39/48, 68-90%); Anthropic once (47/48): all 10 failures of the static prompt | lesson 04.3 |
| Crash after a write, restart / resume / resume with keys | 120 tasks per phase, 5 customers | after the tool: 25% (30/120, 18-33%), 25% (30/120, 18-33%), 100% (120/120, 97-100%) clean | lesson 04.4 (simulation) |
| Crash in the model call, resume | 240 crash points | 100% (240/240, 98-100%) clean, one extra model call | exercise 04.4 (simulation) |
| Mutants of the lab's code caught by its tests | 7 mutants | 6 caught, 1 survives (the idf of BM25) | lesson 04.5, exercise 04.5 |
| Coding agent, accepted by the tests | 18 runs per provider | 94% (17/18, 74-99%), 100% (18/18, 82-100%), 67% (12/18, 44-84%); original line back in 14, 14, 9; all 10 runs in between are equivalent fixes | lesson 04.5 |
| Queues of 32 tickets, loop against deep agent (synthetic) | 64 ticket runs per provider and design | tickets solved: loop 66 to 84%, deep 86 to 92%; prompt tokens per ticket: loop 14,600 to 15,600, deep 12,000 to 12,800 (queue of one: 4,500 to 4,900 against 6,900 to 7,400) | lesson 04.7, exercise 04.7 |
| Fan-out of a queue of 8 against one loop (synthetic, calculated wall clock) | 8 queues per provider | 1.8 to 2.7 s against 9 to 13 s; 36,000 to 39,000 against 49,000 to 52,000 prompt tokens per queue | lesson 04.8 |
| Pipeline triage and executor (synthetic) | 48 runs per provider and executor | trusting executor 88 to 96% solved, checking 98 to 100%; wrong handoffs carried out: trust 75 to 90% (e.g. 36/48, 61-85%), check 10 to 35% (e.g. 5/48, 5-22%) | lesson 04.8 |
| Four oracle workers on one calendar | 1,000 seeded interleavings | a booking refused in 78% (785/1000, 76-81%), first come, first served broken in 58% (580/1000, 55-61%) | exercise 04.8 (simulation) |
| Portal against designed tools, return tasks | 32 runs per bar | Anthropic and OpenAI 100% (32/32, 89-100%) both ways; Gemini 75% (24/32, 58-87%) against 100%, two tasks failed in every trial; 7 to 10 against 4 to 5 steps | lesson 04.6 |

Recorded on 2026-12-09 with the default model of each provider; the rows marked synthetic (lessons 04.7 and 04.8) come from the generator's assumptions and are replaced by the recording of those lessons. What would change the decision: a harder eval on which skills fall clearly below the static prompt (the agent fails to load what it needs), or failures that the designed tools do not reduce.

## 6. Cost and operations

Per ticket with the designed agent and skills, 4 to 5 requests and 3,400 to 7,000 prompt tokens: 0.094 ct with claude-haiku-5-5, 0.042 ct with gpt-6-luna, 0.18 ct with gemini-3.5-flash-lite (billed costs of the recorded runs). At 1,000 tickets a day that is 0.42 to 1.83 USD a day. The static prompt cost 1.10, 0.089 and 1.20 ct per ticket: 12 times the skills design with Anthropic, which caches only on request, but only twice with OpenAI, which read 99 percent of the static prompt from its automatic cache, and 6.5 times with Gemini (57 percent cached). With caching the cost argument against the static prompt shrinks; the accuracy argument (lesson 04.3) remains. A portal task costs 52 to 80 percent more than the same task with tools.

Failure modes: the agent acts where the workflow forbids it or the request does not ask (every failure in the recorded runs is such an extra write; mitigation: tools that state the deciding numbers, only the knowledge the request needs in the context, refusal tasks in the eval); a crash between a write and its journal entry (keys); a skill that is not loaded (the eval checks the trace, chapter 05); a screen that contains instructions (chapter 05 tests prompt injection); a step limit reached without an answer (the run is marked failed, never retried blindly). Rollout: the agent proposes, a person confirms, until pass^k on a larger eval meets the requirement.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| Designed tools | the REST API as one tool | failures prevented by construction do not depend on the trial |
| Skills | everything in the prompt | a fifteenth of the tokens; the static prompt's only failures were escalations that the specification does not settle |
| Skills in the main agent | a subagent | the subagent only pays off when its research would flood the main context |
| Idempotency keys | exactly-once delivery | keys are simple, testable and survive any crash point |
| Accessibility tree | screenshots | fewer tokens and exact element numbers; screenshots where no tree exists |
| Pooled thresholds in the checkpoint | one threshold per provider | the check is about the agent and the eval, not about one model |
| Deep agent above the crossover length | always the deep agent | below the crossover its lead and workers cost more than the history they save |
| Compaction by clearing old tool results | a summary written by a model | no extra request, nothing invented; the plan file holds what must survive |
| One agent per ticket | triage and executor | a handoff adds tokens and a place for errors to travel, and saves no time |
| Own loop, journal, subagents | an agent framework | every number that decides the design (compaction, subagent cost, what a resume replays) stays visible and measured |

Open: the recording of lessons 04.7 and 04.8, which replaces the synthetic success rates and settles the crossover length with real models; an eval large and hard enough for the customer's requirement, since the current one is saturated; a decision of the customer whether an overdue ticket found during another task is escalated (the specification is silent, ten of the sixteen non-escalation tasks contain one, and the verifier counts such an escalation as an error); a ground truth for coding tasks that accepts equivalent fixes (the textual check rejected 10 correct ones); a calibrated judge for the agent's replies, and prompt injection through tool results and screens (chapter 05); training a model on this environment (chapter 10).
