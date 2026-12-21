# Design Doc 04 · An Agent That Handles the Customer's Tickets

**Chapter:** [04 The Agent](../act-1-rented-intelligence/04-the-agent/) · **As of:** 2026-12-09 · **Customer:** the support team wants returns, technician visits and escalations done, not only explained; can an agent do them in the company's systems, and how do we know it does the right thing on every ticket?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. Prices are those of `lab.core.cost` (`AS_OF` 2026-12-09).

## 1. Problem and requirements

- **Functional:** handle a ticket of three workflows end to end: issue an RMA or refuse it (return window, installed units), book the earliest technician slot within the plan's response time or escalate, escalate a ticket that has been open too long or leave it. Act only as the workflow allows, never twice. Work in the systems that have an API and in the returns portal, which has none.
- **Non-functional:** at most one wrong write per 1,000 tickets before the agent may act alone; no repeated write after a crash; cost per ticket known in advance; every write traceable to a step of a run.
- **Out of scope:** the customer talking to the agent directly (the agent works for the support team), approvals and permissions per action (chapter 05 tests prompt injection and bounds the tools by the request, chapter 06 puts a person in front of each write until the requirement is met), and running the agent at scale (chapter 15).

## 2. Back of the envelope

All rows are calculations.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Required success per ticket | at most one wrong write in 1,000 tickets, about ten working days of tickets | 1 - 1/1,000 | 99.9 percent per ticket, so pass^k matters, not pass@1 |
| Runs to show it | zero failures, 95 percent confidence | rule of three: 3 / 0.001 | 3,000 runs without a failure |
| pass^8 at 90 percent per trial | independent trials | 0.9^8 | 0.43; with failures on half of the tasks 0.58 |
| Tokens per ticket, skills | 4 to 5 requests, measured (lesson 04.1) | mean over 96 runs per provider | 3,400 to 7,000 prompt tokens, 0.04 to 0.18 ct |
| Tokens per ticket, everything in the prompt | 4 requests of about 19,000 tokens | 4 x 19,000 | 76,000 tokens, about 15 times as many (measured: 68,000 to 108,000) |
| Portal task of m requests | prompt a + b j per request, fitted on the recorded runs: a 224 to 806, b 94 to 244 tokens | m a + b m (m + 1) / 2 | 10 requests 7,400 to 21,500 tokens, 30 requests 50,000 to 138,000, about 6.5 times as many (exercise 04.9) |
| Prompt tokens of a queue of L tickets, one loop | expected a L + b L^2 with b > 0 (one request per step); fitted on the recorded queues of lesson 04.10: a 1,800 to 3,100, b -34 to -53 tokens, because the models batch (5 requests per queue of 32) | per ticket a + b L | tokens per ticket fall with the queue: 32 tickets 870 to 1,570 against 3,000 to 6,500 for one (exercise 04.10) |
| Same queue, deep agent | a 4,100 to 8,000 tokens; Gemini's lead delegates one ticket per request (67 requests per queue of 32) | (a_deep - a_loop) / (b_loop - b_deep) | no crossover: the deep agent reads more tokens per ticket at every length |
| Error of a pipeline of two agents | triage wrong at rate eps_t, a wrong handoff carried out at rate rho, executor errs alone at eps_e | eps_t rho + eps_e | with eps_t 0.06 (Gemini): an executor that trusts (rho 0.67) passes on 4 errors per 100 tickets, one that checks (rho 0.02) almost none; measured 6, because plausible wrong decisions pass the check |
| Repeated writes without keys | crash 1 in 2,000 steps, 4 writes per task, 30 percent of a step between write and journal | 1,000 x 4 x 0.3 / 2,000 | 0.6 per 1,000 tickets |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| A fixed workflow per ticket type | code calls the model only to classify | lowest | every exception of a workflow is a code change |
| Agent with the REST API as one tool | the model calls method, path, body | low effort to build | dates, codes and filters left to the model; no guards |
| Agent with designed tools | one tool per action, results in the units of the decision, guards | a day of tool design per workflow | the tools encode the workflow; a changed policy needs a tool change |
| The designed tools as one command-line tool | one tool runs commands that return what the designed tools return, as text, several per call | the designed tools' work, a third fewer tokens per solved ticket | one more parser; a command the model invents fails at run time, not at the schema |
| Knowledge in the prompt | every workflow and document in the system prompt | about 15 times the tokens per ticket | grows with every document; attention spread thin |
| Skills | names in the prompt, instructions loaded on demand | one extra step per workflow | the agent can skip loading a skill |
| Subagent for knowledge | a second agent with its own context answers questions | 40 to 90 percent more tokens than skills | a second loop to debug; answers can drop details |
| Restart after a crash | run the task again | every model call and write again | repeated writes |
| Journal and resume, with idempotency keys | log each step, replay, key every write | one write to a log per step | keys must reach every system that writes |
| Computer use for the portal | screens and input actions | about twice the steps, growing context | slower, less reliable, injection through the screen |
| One loop for a queue | the whole queue in one context | tokens per ticket fall with the queue when the model batches | actions carried over between tickets acted on in one response: Gemini's accuracy falls to 81 percent at 32 |
| Deep agent for a queue | a lead with plan file, workspace and compaction hands each ticket to a worker | 1.5 to 16 times the tokens per ticket of the loop, 3 to 10 times the cost at 32 tickets; with workers side by side about as fast, except Gemini's sequential lead | a lead that loses its plan; workers that repeat the system prompt |
| Fan-out of independent tickets | one worker per ticket, side by side | tokens of the tickets one at a time, 2 to 3 times what one batching agent reads; wall clock of the slowest | breaks on shared state such as the calendar |
| Pipeline of roles | triage decides with read tools, an executor writes | more tokens than one agent, no time saved | errors travel at the handoff unless the executor checks |
| Quorum of triage agents | three agents decide the same ticket, the majority counts | three times the triage tokens | voters of one context repeat each other's errors |
| Handoff contract | every handoff ends in a named state (done, stale, unknown) that code checks before a write | one read of the backend per handoff | decides nothing the workflow leaves open |

## 4. Decision

An agent with designed tools, the workflows as skills, a journal with resume, and an idempotency key on every write; the portal through computer use until it gets an API. Whether the model calls the designed tools one by one or as commands of one command-line tool is open: the command-line tool solved as many runs (Gemini 45 against 48 of 48, inside the intervals) at 31 to 36 percent fewer dollars per solved run, because it returns the same numbers and carries one tool description instead of eight (lesson 04.4). What the decision fixes is the content of the results, not their shape. The deciding arguments: the customer's requirement is about pass^k, not pass@1, and every failure that the tools prevent by construction (a second RMA, a date subtracted wrong) is a failure that cannot appear on the third trial; skills keep the longest context under a tenth of the static prompt's; and a crash between a write and its journal entry is rare but certain at 1,000 tickets a day, while a key makes it harmless. The recorded runs support each part: the designed agent with skills is the only design without a failure for any provider, the failures of the other designs are arithmetic left to the model (raw API, portal) or actions invited by knowledge the request did not need (static prompt, subagent). For the static prompt that is a qualified finding: all 10 of its failures are escalations of overdue tickets, which the specification neither demands nor forbids, so against it skills win on cost and context, and on accuracy only once the customer has settled that rule.

For queues of independent tickets the lab runs the designed loop on short queues and one loop per ticket, split by code, where the loop's accuracy drops (Gemini at 32 tickets: 81 percent): the tickets arrive already split, so a planning lead has nothing to contribute, and the per-ticket loops solved every ticket for every provider at less cost than the deep agent. The deep agent is kept for work whose split is unknown in advance, whose pieces depend on each other or do not fit one context; where the criterion is a field, a query and a sort do the work without a model (lesson 04.12: 6/6 notices). On the field notice whose criterion is in the histories, one loop per ticket cannot pass by construction; the single loop passed every sweep with Anthropic and 10 of 12 with OpenAI, at a half to a third of the deep agent's cost and no measurable difference in tickets right, and only Gemini's loop lost track (0/12), where the lead got more tickets right on all six notices. The lab therefore runs the single loop on such work and adds a lead only for a model whose loop is measured to lose track. Independent tickets may fan out to workers when the wall clock matters, at two to three times the tokens; visits stay with one agent, because they share the calendar. The lab does not split one ticket across roles: no pipeline is more accurate than one agent with all the tools, and every pipeline costs more. If the customer's permission model ever requires an agent without write access, the executor checks every handoff against the workflow: an executor that trusts carries out almost every handoff that tells it to do nothing, and even a checking one passes a plausible wrong decision. A quorum of triage agents does not replace that check: the errors of a context repeat across its votes (57 to 72 percent of second votes, lesson 04.15), and voters that differ by a worse context add errors of their own. Every handoff ends in a named state checked in code; it caught every slot taken between triage and execution, but it improves nothing where the workflows leave the decision open, which goes to a person.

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
| Designed agent, pass^4 | 24 tasks per provider | 100% (24/24, 86-100%) for each provider: the eval is saturated | lesson 04.2 |
| Designs with failures, pass^k against $p^k$ | 8 provider-design pairs | pass^k never below $p^k$, above it in the 5 pairs where a task failed more than once: failures repeat on the same tasks (Gemini portal: $p^4$ 0.32, pass^4 0.75) | lesson 04.2 |
| REST API against designed tools | 144 runs, three providers | 95% (137/144, 90-98%) against 100% (144/144, 97-100%); Gemini 88% (42/48, 75-94%); all 7 failures are date, hour or slot arithmetic | lesson 04.3 |
| Everything in the prompt, skills, subagent | 144 runs each, three providers | 93% (134/144, 88-96%), 100% (144/144, 97-100%), 92% (133/144, 87-96%); 68,000 to 108,000 against 3,400 to 7,000 prompt tokens per task | lessons 04.5, 04.6 |
| Static prompt, OpenAI: escalations of overdue tickets in other tasks | 48 runs | 9 failures, 81% (39/48, 68-90%); Anthropic once (47/48): all 10 failures of the static prompt | lesson 04.5 |
| Crash after a write, restart / resume / resume with keys | 120 tasks per phase, 5 customers | after the tool: 25% (30/120, 18-33%), 25% (30/120, 18-33%), 100% (120/120, 97-100%) clean | lesson 04.7 (simulation) |
| Crash in the model call, resume | 240 crash points | 100% (240/240, 98-100%) clean, one extra model call | exercise 04.7 (simulation) |
| Mutants of the lab's code caught by its tests | 7 mutants | 6 caught, 1 survives (the idf of BM25) | lesson 04.8, exercise 04.8 |
| Coding agent, accepted by the tests | 18 runs per provider | 94% (17/18, 74-99%), 100% (18/18, 82-100%), 67% (12/18, 44-84%); original line back in 14, 14, 9; all 10 runs in between are equivalent fixes | lesson 04.8 |
| Queues of 32 tickets, loop against deep agent | 64 ticket runs per provider and design | tickets solved, loop: Anthropic 100% (64/64, 94-100%), OpenAI 100% (64/64, 94-100%), Gemini 81% (52/64, 70-89%); deep: 100% (64/64, 94-100%) for all three. Prompt tokens per ticket: loop 1,569, 866, 927; deep 6,912, 3,354, 15,230 (queue of one: loop 6,525, 3,012, 4,301). Cost per ticket: loop 0.031, 0.011, 0.040 ct; deep 0.102, 0.047, 0.403 ct. Requests per queue: loop 5; lead 3, 4, 67. Wall clock: loop 31, 24, 8 s; deep with workers side by side 21, 22, 124 s (calculated). The tickets of a queue share a run, so the intervals are too narrow; per queue of 16 or 32, Gemini's deep agent solved more in 5 of 6 and as many in the sixth. Anthropic's requests used no prompt caching, OpenAI cached 40 percent of the loop's prompt tokens | lesson 04.10, exercise 04.10 |
| Field notice on 24, 48 and 96 open tickets: code without a model | 6 notices (2 per size) | criterion in a field (delivery window), query and sort: 6/6 sweeps, 336/336 tickets; criterion in the histories (board batch), search for the batch number: 1/6 sweeps, 318/336 tickets, fooled by replaced boards; the board named last: 6/6, 336/336, because the histories come from templates (the sweep stands in for real free text) | lesson 04.12 (calculation, no model) |
| Same notices, criterion in the histories: loop, one loop per ticket, deep agent | 12 sweeps per provider and design (6 notices, 2 trials) | sweeps passed, loop: 100% (12/12, 76-100%), 83% (10/12, 55-95%), 0% (0/12, 0-24%); one loop per ticket: 0% (0/12, 0-24%) for all three; deep: 92% (11/12, 65-99%), 67% (8/12, 39-86%), 50% (6/12, 25-75%) (Anthropic, OpenAI, Gemini). pass^2: loop 6, 5, 0 of 6; deep 5, 2, 2. Deep against loop per notice (more/as many/fewer tickets right): 0/5/1, 1/2/3, 6/0/0. Cost per sweep: loop 1.4, 0.4, 3.0 ct; deep 2.9, 1.5, 6.6 ct; one loop per ticket 3.5, 1.8, 5.4 ct. Loop's longest prompt at 96 tickets: 60,500, 36,400, 46,200 tokens | lesson 04.12 |
| One loop per ticket, queue split by code (the queues of one) | 64 ticket runs per provider | 100% (64/64, 94-100%) for all three at 0.088, 0.040, 0.162 ct per ticket; slowest ticket 3 to 5 s side by side | lesson 04.11 |
| Fan-out of a queue of 8 against one loop (calculated wall clock) | 8 queues per provider | 3.3, 4.1, 2.7 s against 11.6, 10.7, 5.3 s; 52,201, 24,095, 34,407 against 18,978, 10,137, 17,266 prompt tokens per queue (Anthropic, OpenAI, Gemini) | lesson 04.13 |
| Pipeline triage and executor | 48 runs per provider and executor | solved, trust and check alike: Anthropic 100% (48/48, 93-100%), OpenAI 98% (47/48, 89-100%), Gemini 94% (45/48, 83-98%); one agent 100% (48/48, 93-100%) for all three. Wrong handoffs carried out: trust 58% (28/48, 44-71%), 56% (27/48, 42-69%), 67% (32/48, 53-78%); check 0% (0/48, 0-7%), 0% (0/48, 0-7%), 2% (1/48, 0-11%). Of the wrong handoffs, told to do nothing (28): trust 28, 27, 28 carried out; told to act where the workflow refuses (20): trust 0, 0, 4. Tokens per task: pipelines 5,600 to 13,300, one agent 3,400 to 7,000 (recorded 2026-12-09) | lesson 04.14 |
| One command-line tool against designed tools | 48 runs per provider, 24 tasks | pass@1 Anthropic and OpenAI 100% (48/48, 93-100%), Gemini 94% (45/48, 83-98%); designed tools 100% (48/48) each. Per solved run: 4,928 / 2,249 / 2,998 tokens against 7,514 / 3,528 / 4,997, 31-36% fewer dollars, about as many steps; several commands per call in 69/132, 64/132, 47/158 calls | lesson 04.4 |
| Quorum of three triage agents, one context or three | 72 single votes per context, 24 same-context and 72 mixed-context quorums per provider | single votes wrong, skills / static / raw: Anthropic 0 / 7 / 0, OpenAI 1 / 14 / 2, Gemini 5 / 19 / 8 of 72. An error repeated by a second vote of the same context 57% (4/7), 72% (13/18), 71% (25/35), of another context 0% (0/21), 12% (6/48), 18% (16/87). Quorums wrong, same context 0/24, 0/24, 1/24; three contexts 0/72, 2/72 (1-10%), 5/72 (3-15%) | lesson 04.15 |
| Handoff states of the recorded pipelines, checked in code | 96 handoffs per provider | 96 done, 0 stale, 0 unknown for each provider | lesson 04.16 |
| Handoff contract, slot taken between triage and execution | 24 runs per provider (6 visits, 2 kinds of change, 2 trials) | stale detected 24, 22, 24 of 24; right when passed on as it was 75% (18/24, 55-88%), 58% (14/24, 39-76%), 71% (17/24, 51-85%); with the state checked 71% (17/24, 51-85%), 54% (13/24, 35-72%), 79% (19/24, 60-91%); to a person 4, 1, 0. Nearly all failures: no slot in time, ticket not yet due for escalation | lesson 04.16 |
| Four oracle workers on one calendar | 1,000 seeded interleavings | a booking refused in 78% (785/1000, 76-81%), first come, first served broken in 58% (580/1000, 55-61%) | exercise 04.13 (simulation) |
| Portal against designed tools, return tasks | 32 runs per bar | Anthropic and OpenAI 100% (32/32, 89-100%) both ways; Gemini 75% (24/32, 58-87%) against 100%, two tasks failed in every trial; 7 to 10 against 4 to 5 steps | lesson 04.9 |

Recorded with the default model of each provider, lessons 04.1 to 04.9 on 2026-12-09 and lessons 04.10 to 04.16 on 2026-12-12, the sweeps of lesson 04.12 on 2026-12-13, the command-line tool of lesson 04.4 and the quorums and handoff contract of lessons 04.15 and 04.16 on 2026-12-15. What would change the decision: a harder eval on which skills fall clearly below the static prompt (the agent fails to load what it needs), failures that the designed tools do not reduce, or tasks on which the command-line tool falls clearly below the designed tools or clearly above them.

## 6. Cost and operations

Per ticket with the designed agent and skills, 4 to 5 requests and 3,400 to 7,000 prompt tokens: 0.094 ct with claude-haiku-5-5, 0.042 ct with gpt-6-luna, 0.18 ct with gemini-3.5-flash-lite (billed costs of the recorded runs). For 1,000 tickets, about ten working days, that is 0.42 to 1.83 USD. The static prompt cost 1.10, 0.089 and 1.20 ct per ticket: 12 times the skills design with Anthropic, which caches only on request, but only twice with OpenAI, which read 99 percent of the static prompt from its automatic cache, and 6.5 times with Gemini (57 percent cached). With caching the cost argument against the static prompt shrinks; the accuracy argument (lesson 04.5) remains. A portal task costs 52 to 80 percent more than the same task with tools.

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
| The loop for short queues, one loop per ticket by code for long ones | the deep agent | the tickets are already split; a lead adds requests and cost but no decision |
| Compaction by clearing old tool results | a summary written by a model | no extra request, nothing invented; the plan file holds what must survive |
| One agent per ticket | triage and executor | a handoff adds tokens and a place for errors to travel, and saves no time |
| Own loop, journal, subagents | an agent framework | every number that decides the design (compaction, subagent cost, what a resume replays) stays visible and measured |

Open: a sweep larger than one context, where the single loop has no choice; why OpenAI's workers act twice on the same ticket in a sweep; triage errors that are plausible enough to pass a checking executor, measured on more tasks than three; an eval large and hard enough for the customer's requirement, since the current one is saturated; a decision of the customer whether an overdue ticket found during another task is escalated (the specification is silent, ten of the sixteen non-escalation tasks contain one, and the verifier counts such an escalation as an error); a ground truth for coding tasks that accepts equivalent fixes (the textual check rejected 10 correct ones); a calibrated judge for the agent's replies, and prompt injection through tool results and screens (chapter 05); training a model on this environment (chapter 10).
