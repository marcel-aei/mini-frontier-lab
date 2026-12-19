# Chapter 04 · The Agent

**Act I · Rented Intelligence** · 16 lessons, 1 build session, 17 exercises, 1 checkpoint · branch `stage/04-the-agent`

## The customer's problem

The customer wants tasks done, not only answers. With the search of chapter 03 the assistant can tell the support team what the return policy says; the team still has to look up the ticket, check the delivery date against the product's return window, issue the return authorization or refuse it, book the technician, escalate the ticket that has been open too long. The customer's question is whether an agent can do this work in its systems, and how to know before it is let loose that it does the right thing on every ticket, not on most of them.

From this chapter on the customer has a support backend: `lab.agent.backend` generates tickets, accounts, a technician calendar and a return system from the customer of chapter 03, and its three written workflows (returns, technician visits, escalations) become 24 tasks with a verifier.

## The problem

An agent changes state. A wrong answer can be read and ignored; a wrong RMA is issued. So the agent is judged by the state it leaves behind, not by what it says, and on tasks where the right action is to refuse as well as on tasks where it is to act. One success per task says little: the customer needs the share of tasks the agent solves every time (pass^k), which falls with every trial while the share it can solve at least once (pass@k) rises. Between the two lie the design decisions of an agent: which tools it gets, how much of the customer's knowledge sits in its context, what happens when its process dies in the middle of a task, what it can do where no API exists, how it works through a queue of tickets that no single context holds well, and when the work is better split among several agents.

## What the lab can do afterwards

Turn a customer's workflow into tasks with a state verifier and controls; run an agent on them in a sandbox and report pass@k and pass^k with intervals; design tools for a model and measure them against the API they wrap and against one command-line tool, by what one success costs; bring knowledge into the context as skills or through a subagent and measure the tokens it costs; resume an agent after a crash without repeating a write; run a coding agent on the lab's own code with its tests as verifier; operate a web application without an API through its screens; run a long queue with a deep agent (a plan file, a workspace, compaction and workers) and say from which length it pays; and split work among agents only where it pays, measuring how often an error is passed on at a handoff, what a quorum of voters can stop, and what a handoff state checked in code catches.

```mermaid
flowchart LR
    cust["make_customer(seed)"] --> backend[("support backend<br/>tickets · calendar · RMAs")]
    cust --> tasks["24 tasks<br/>+ expected writes"]
    tasks --> loop["agent loop<br/>Claude · GPT · Gemini"]
    skills["skills<br/>load_skill"] --> loop
    sub["subagent<br/>consult"] --> loop
    loop -- "designed tools · REST API · shell · portal screens" --> backend
    loop --> journal[("journal<br/>resume + keys")]
    backend --> verifier["verifier<br/>state, not words"]
    verifier --> metrics["pass@k · pass^k<br/>with interval"]
    repo["lab's own code<br/>+ one mutant"] --> coder["coding agent"] --> tests["tests as verifier"]
    queue["queue of tickets"] --> lead["lead<br/>plan.md · workspace · compaction"]
    lead -- "delegate" --> loop
    triage["triage<br/>read tools · quorum"] -- "handoff: done · stale · unknown" --> exec["executor<br/>write tools"] --> backend
```

## Lessons

| No. | Lesson | Format | Core idea |
|---|---|---|---|
| 04.1 | [Workflows as Tasks with a Verifier](lessons/01-workflows-as-tasks.ipynb) | Concept | The customer's workflows as 24 tasks with a state verifier, checked with two controls |
| 04.2 | [pass@k and pass^k](lessons/02-pass-k.ipynb) | Concept | The share of tasks solved on every attempt, and failures that stick to tasks |
| 04.3 | [Designed Tools and the Raw API](lessons/03-designed-tools-and-the-raw-api.ipynb) | Concept | Tools designed for the model against the REST API wrapped as one tool; what one success costs |
| 04.4 | [One Shell Tool](lessons/04-one-shell-tool.ipynb) | Concept | One command-line tool with the content of the designed tools: as many successes, a third fewer tokens |
| 04.5 | [Skills](lessons/05-skills.ipynb) | Concept | Everything in the prompt against skills loaded on demand: the context budget, and what the context invites |
| 04.6 | [Subagents](lessons/06-subagents.ipynb) | Concept | A subagent with its own context: a small main context, extra requests, and advice the main agent cannot check |
| 04.7 | [Durable State](lessons/07-durable-state.ipynb) | Concept | A crash at every write: restart, resume from a journal, and idempotency keys |
| 04.8 | [A Coding Agent on Its Own Repo](lessons/08-a-coding-agent-on-its-own-repo.py) | Program | Mutants of the lab's code in a sandbox, the lab's tests as verifier, and where the verifier is weaker than the ground truth |
| 04.9 | [Computer Use](lessons/09-computer-use.ipynb) | Concept | The return workflow through a portal without an API: screens, input actions, and what they cost |
| 04.10 | [A Deep Agent on a Long Queue](lessons/10-a-deep-agent-on-a-long-queue.ipynb) | Concept | Queues of 1 to 32 tickets: the loop against a lead with a plan file, a workspace, compaction and workers |
| 04.11 | [One Loop per Ticket](lessons/11-one-loop-per-ticket.ipynb) | Concept | A queue split by code into one loop per ticket, against the loop and the deep agent |
| 04.12 | [Work That Must Be Read First](lessons/12-work-that-must-be-read-first.ipynb) | Concept | A field notice whose affected tickets must be found in their histories and ranked: code, one loop per ticket, the loop and the lead |
| 04.13 | [Fan-Out](lessons/13-fan-out.ipynb) | Concept | Independent tickets to workers side by side: wall clock against tokens, and where shared state breaks it |
| 04.14 | [A Pipeline of Roles](lessons/14-a-pipeline-of-roles.ipynb) | Concept | Triage and executor joined by a handoff: what it costs and how often a wrong handoff is carried out |
| 04.15 | [A Quorum](lessons/15-a-quorum.ipynb) | Concept | Three triage agents vote, from one context or three, against the independence the vote assumes |
| 04.16 | [A Handoff Contract](lessons/16-a-handoff-contract.ipynb) | Concept | Handoff states checked in code when the calendar changes between the agents, and what they cannot decide |
| 04.17 | [Build: The Agent](lessons/17-build-the-agent.py) | Build session | `lab.agent` in seven commits, accepted against the recorded scenarios |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 04.1 | A third control: the agent that always does what the request names | [`ex01_always_acts.py`](solutions/ex01_always_acts.py) |
| 04.2 | pass^k three ways: unbiased, pooled p^k, and per task | [`ex02_pass_hat_k.py`](solutions/ex02_pass_hat_k.py) |
| 04.3 | Which failures the designed tools prevent, which they make less likely, which remain | [`ex03_failure_analysis.py`](solutions/ex03_failure_analysis.py) |
| 04.4 | Where the shell tool saves its tokens: batching, steps, the first request | [`ex04_shell_batching.py`](solutions/ex04_shell_batching.py) |
| 04.5 | The cost per task of each design, with and without prompt caching | [`ex05_context_cost.py`](solutions/ex05_context_cost.py) |
| 04.6 | What the subagent's own requests cost | [`ex06_subagent_overhead.py`](solutions/ex06_subagent_overhead.py) |
| 04.7 | A crash after the model answered and before the journal has it | [`ex07_crash_in_model_call.py`](solutions/ex07_crash_in_model_call.py) |
| 04.8 | A change of the lab's code that the tests miss, and the test that catches it | [`ex08_surviving_mutant.py`](solutions/ex08_surviving_mutant.py) |
| 04.9 | The cost of a computer-use task as a function of its screens | [`ex09_screen_cost.py`](solutions/ex09_screen_cost.py) |
| 04.10 | Test the expected crossover in tokens per ticket, then find the queue length at which the deep agent solves measurably more and what it costs | [`ex10_crossover.py`](solutions/ex10_crossover.py) |
| 04.11 | From which queue length one loop over the queue is cheaper than one loop per ticket, and what it gives up | [`ex11_split_cost.py`](solutions/ex11_split_cost.py) |
| 04.12 | The wrong tickets of the sweep: affected tickets missed, and writes where the notice does not apply | [`ex12_sweep_errors.py`](solutions/ex12_sweep_errors.py) |
| 04.13 | Four perfect agents side by side on one calendar: refused bookings and broken order | [`ex13_shared_calendar.py`](solutions/ex13_shared_calendar.py) |
| 04.14 | The rate of carried-out wrong handoffs by kind | [`ex14_rho_by_kind.py`](solutions/ex14_rho_by_kind.py) |
| 04.15 | Wrong quorums expected from independent votes against the measured ones, per context | [`ex15_quorum_independence.py`](solutions/ex15_quorum_independence.py) |
| 04.16 | What the failures of the contract runs have in common | [`ex16_contract_failures.py`](solutions/ex16_contract_failures.py) |
| 04.17 | A fourth workflow, cancelling a visit, with tasks, verifier and controls | [`ex17_new_workflow.py`](solutions/ex17_new_workflow.py) |

```bash
make exercises CHAPTER=04
```

## Interview exercise (without AI)

An agent solves a task with probability 0.9 on each trial, independently: what is pass^8? On another eval half of the tasks are always solved and the other half with probability 0.8: what are pass@1 and pass^8, and why do they differ? A task was run 10 times and succeeded 8 times: estimate pass@4 and pass^4 without bias. The customer runs the agent on 1,000 tickets a day and accepts at most one wrong action a day: which success rate per ticket does that require, and how many runs without a failure show it with 95 percent confidence? And with a crash rate of 1 in 2,000 steps, 4 writes per task and 30 percent of each write step between the write and its journal entry, how many repeated writes a day come from 1,000 tasks, and what removes them? Reference solution for comparing afterwards: [`interview_agent_reliability.py`](solutions/interview_agent_reliability.py).

## The next question

The agent does the work, and the eval of this chapter can no longer say how well: on single tickets it is saturated, every model solves every task of lessons 04.1 and 04.2 in every trial, and the first failures appear only where the work gets longer, in the long queues and the field notice of lessons 04.10 and 04.12 (Gemini's loop at 52 of 64 tickets in queues of 32). An eval that fails only at its edges shows neither progress nor that one wrong action in a thousand tickets is not exceeded; its edges have to become its tasks. And the agent reads what customers write and can send email, while nobody has tested what happens when a customer's message contains instructions. Before the customer goes live, and before the lab trains a model of its own on this work, it needs a measurement it can trust. Chapter 05 builds it: tasks hard enough to separate agents, a verifier that cannot be fooled, a judge for what the verifier cannot see, and a test of the agent against attacks in its data.

## Design doc

[design/04-the-agent.md](../../design/04-the-agent.md): the agent that handles the customer's tickets, its tools, its context, its recovery after a crash, and the eval that decides whether it may act alone.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the verifier passes its controls for five customers, the designed agent reaches its pass@1 and pass^4 on 24 tasks with four trials, the agent survives a crash at every write, the coding agent's sandbox catches every mutant and holds, the deep agent solves long queues at least as reliably as the simple loop, and a checking executor stops most wrong handoffs.

```bash
make checkpoint CHAPTER=04
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/agent/backend.py` | the support backend: accounts, calendar, writes, idempotency keys |
| `src/lab/agent/tasks.py` | the 24 tasks per customer, the verifier, the oracle |
| `src/lab/agent/tools.py` | designed tools, the REST API as one tool, one command-line tool, skills |
| `src/lab/agent/loop.py` | the agent loop with its four designs, the subagent behind `consult` |
| `src/lab/agent/metrics.py` | pass@k and pass^k, unbiased, per task |
| `src/lab/agent/durable.py` | journal, resume, crash injection, the oracle as a client |
| `src/lab/agent/coding.py` | the sandbox, the mutants, the coding tools |
| `src/lab/agent/screen.py` | the returns portal: screens and input actions |
| `src/lab/agent/deep.py` | queues of tickets, the deep agent: plan file, workspace, compaction, workers |
| `src/lab/agent/sweep.py` | the field notice: tickets to find and rank, the loop, one loop per ticket and the lead |
| `src/lab/agent/multi.py` | triage and executor, handoffs right and wrong, quorums of triage agents, the handoff contract, the fan-out, the error parts |
| `src/lab/agent/examples.py` | the recorded scenarios of the chapter |
| `src/lab/clients/base.py` | the HTTP transport now waits and repeats on rate limits and overload |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Yao et al.: τ-bench (2024)](https://arxiv.org/abs/2406.12045): tasks with a state verifier in a simulated customer service, and the pass^k metric of lesson 04.2
- [Chen et al.: Evaluating Large Language Models Trained on Code (2021)](https://arxiv.org/abs/2107.03374): the unbiased estimator of pass@k
- [Anthropic: Building effective agents (2024)](https://www.anthropic.com/engineering/building-effective-agents) and [Writing effective tools for agents (2025)](https://www.anthropic.com/engineering/writing-tools-for-agents): workflows against agents, and tool design for a model
- [Anthropic: Effective context engineering for AI agents (2025)](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) and [Agent Skills (2025)](https://www.anthropic.com/engineering/equipping-agents-for-the-real-world-with-agent-skills): the context budget and skills loaded on demand
- [Anthropic: How we built our multi-agent research system (2025)](https://www.anthropic.com/engineering/multi-agent-research-system): subagents as a product architecture, and what they cost in tokens
- [Cemri et al.: Why Do Multi-Agent LLM Systems Fail? (2025)](https://arxiv.org/abs/2503.13657): a taxonomy of failures in multi-agent systems, most of them at the boundaries between agents, the handoffs of lessons 04.14 to 04.16
- [Cognition: Don't Build Multi-Agents (2025)](https://cognition.ai/blog/dont-build-multi-agents): the case for one context over many, and why decisions split across agents conflict
- Agent frameworks and the providers' agent SDKs package the loop, checkpoints, subagents, compaction and handoffs of this chapter; lesson 04.10 names the questions to ask of any of them, and [docs/state-of-the-art.md](../../docs/state-of-the-art.md) tracks the current ones
- Durable execution: [Temporal](https://docs.temporal.io/workflows) and the [Stripe API on idempotent requests](https://docs.stripe.com/api/idempotent_requests): the journal and the keys of lesson 04.7 as infrastructure
- [Jimenez et al.: SWE-bench (2023)](https://arxiv.org/abs/2310.06770): coding agents on real repositories with their tests as verifier; mutation testing as a check of the verifier
- [Xie et al.: OSWorld (2024)](https://arxiv.org/abs/2404.07972) and [Zhou et al.: WebArena (2023)](https://arxiv.org/abs/2307.13854): computer use on real applications, with screenshots or accessibility trees
- [Greshake et al.: Indirect prompt injection (2023)](https://arxiv.org/abs/2302.12173): why a screen or a tool result is data, not an instruction; chapter 05 tests it
- Agent frameworks change faster than a course: [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) and the agent SDKs of the providers build the same loop, journal, subagents and compaction

## A note on the cassettes

The cassettes in `data/fixtures/04` store a SHA-256 digest of each request body. The tool results the agent sees come from the sandbox at replay time, so a replayed run executes the backend, the portal and the tests again and must produce the same requests byte for byte. All cassettes in this commit are real responses of the default model of each provider, recorded with the workflow *Record fixtures*: lessons 04.1 to 04.9 with chapter 04 (about 5,000 requests, under 5 dollars), lessons 04.10 to 04.16 (`queue-*`, `roles-*`) with `only: agents` (about 12,000 requests, about 3.40 dollars), see [docs/api-keys.md](../../docs/api-keys.md). The sweeps of lesson 04.12 (`sweep-*`) were recorded the same way in a later run (about 5,900 requests, about 3.20 dollars). The command-line tool of lesson 04.4 (`agent-shell-*`) and the quorums and the handoff contract of lessons 04.15 and 04.16 (`triage-*`, `contract-*`) were recorded later with `only: synthetic` (about 4,700 requests); `uv run python scripts/synthetic_chapter04.py --synthetic` writes synthetic stand-ins for cassettes not yet recorded and keeps every recorded one. The synthetic generator (`scripts/synthetic_chapter04.py`, `make fixtures`) stays for development; it refuses to overwrite recorded cassettes.
