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

### Tasks with a verifier

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 04.1 | [Workflows as Tasks with a Verifier](lessons/01-workflows-as-tasks.ipynb) | How does a workflow become a task that a verifier can check? | 24 tasks checked on the state the agent leaves; the verifier passes two controls, the designed agent 96 of 96 runs per provider |
| 04.2 | [pass@k and pass^k](lessons/02-pass-k.ipynb) | How often does the agent succeed on every attempt? | Every time, and that is the finding: the eval is saturated, and 288 runs without a failure bound the failure rate only below 1 percent |

### Tools and context

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 04.3 | [Designed Tools and the Raw API](lessons/03-designed-tools-and-the-raw-api.ipynb) | Are tools designed for the model worth the work, against the REST API as one tool? | Slightly: 137 against 144 of 144 runs, and every failure is arithmetic the designed tools do for the model |
| 04.4 | [One Shell Tool](lessons/04-one-shell-tool.ipynb) | Does one command-line tool do as well, for fewer tokens? | As many successes, a third fewer tokens per solved run |
| 04.5 | [Skills](lessons/05-skills.ipynb) | Everything in the prompt, or skills loaded when the task needs them? | Skills read 15 to 20 times fewer tokens per task; what that saves depends on each provider's cache |
| 04.6 | [Subagents](lessons/06-subagents.ipynb) | What does a subagent with its own context cost, and what does its advice do? | A small main context, 40 to 90 percent more tokens per task, and 133 against 144 of 144 runs: the main agent follows advice it cannot check |

### Durability and other interfaces

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 04.7 | [Durable State](lessons/07-durable-state.ipynb) | How does an agent continue after a crash without doing a write twice? | Restart is clean in 25 percent of the crashes after a write; resume with idempotency keys in 360 of 360 runs |
| 04.8 | [A Coding Agent on Its Own Repo](lessons/08-a-coding-agent-on-its-own-repo.py) (program) | Can a coding agent fix mutants of the lab's own code, judged by the lab's tests? | The tests accept 47 of 54 runs, the original line is back in 37; every run in between is a correct fix written differently |
| 04.9 | [Computer Use](lessons/09-computer-use.ipynb) | What does a workflow cost through a portal without an API? | Twice the steps and 52 to 80 percent more cost per task; Gemini fails the returns whose days the portal leaves it to count |

### Long queues and several agents

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 04.10 | [A Deep Agent on a Long Queue](lessons/10-a-deep-agent-on-a-long-queue.ipynb) | When does a lead with a plan file and workers beat the loop on a long queue? | Not on tokens at any length: the loop batches tickets, and its tokens per ticket fall as the queue grows |
| 04.11 | [One Loop per Ticket](lessons/11-one-loop-per-ticket.ipynb) | What if code splits the queue into one loop per ticket? | The best design here: 64 of 64 tickets per provider, cheaper than the deep agent at any length |
| 04.12 | [Work That Must Be Read First](lessons/12-work-that-must-be-read-first.ipynb) | Which design finds and ranks the tickets a field notice affects? | Code where the criterion is in a field; one loop per ticket fails every sweep, because it never sees the others |
| 04.13 | [Fan-Out](lessons/13-fan-out.ipynb) | What do workers side by side save in time, and what do they cost? | Two to three and a half times faster, two to three times the tokens, and wrong where tickets share the calendar |
| 04.14 | [A Pipeline of Roles](lessons/14-a-pipeline-of-roles.ipynb) | How often does an executor carry out a wrong handoff? | In 56 to 67 percent: it obeys almost every wrong "do nothing", and refuses most forbidden actions on its own |
| 04.15 | [A Quorum](lessons/15-a-quorum.ipynb) | Do three triage votes lower the error as much as independent votes would? | Not from one context: its votes repeat each other's errors; votes from different contexts rarely do |
| 04.16 | [A Handoff Contract](lessons/16-a-handoff-contract.ipynb) | What does a handoff state checked in code catch when the calendar changes between the agents? | Every change of the calendar, without a better end result: the backend already refuses a taken slot |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 04.17 | [Build: The Agent](lessons/17-build-the-agent.py) | How is the agent built? | `lab.agent` in seven commits, accepted against the recorded scenarios |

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
