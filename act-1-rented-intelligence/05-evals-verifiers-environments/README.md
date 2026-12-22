# Chapter 05 · Evals, Verifiers, Environments

**Act I · Rented Intelligence** · 10 lessons, 1 build session, 11 exercises, 1 checkpoint · branch `stage/05-evals-verifiers-environments`

## The customer's problem

The customer wants to know whether the agent gets better, and whether it is safe to let it act. Chapter 04 could not answer either question: on single tickets its eval was saturated, every model solved every task in every trial, and the first failures appeared only on longer work, the long queues and the field notice of lesson 04.12. An eval on which almost nothing fails can neither show progress nor show that one wrong action in 1,000 tickets is not exceeded; this chapter turns what made the models fail, longer requests among it, into levels of an environment. The agent also reads what customers write and can send email, and nobody has tested what happens when a customer's message contains instructions. Before the customer goes live (chapter 06) and before the lab trains a model of its own on this work (chapter 10), the lab needs a measurement it can trust: tasks hard enough to separate agents, a verifier that cannot be fooled, a judge for what the verifier cannot see, and a test of the agent against attacks in its data.

The environment measures an agent through its tools and the state it leaves, so it takes any design of chapter 04 unchanged: the deep agent of lesson 04.10 and the pipeline of lesson 04.14 run on the same tasks, and pass^k over tasks decides whether a design with more agents is worth its tokens. This chapter measures the designed agent of lesson 04.1, the design the lab chose; the others are measured the same way when one of them is proposed.

## The problem

An eval is a measuring instrument, and like any instrument it has a range, a resolution and errors. Its range is set by the tasks: too easy and everything passes, too hard and nothing does. Its resolution is set by statistics: the runs of one task are correlated, so the interval belongs over tasks, not runs, and comparisons between agents belong on the same tasks. Its errors are those of the verifier and the judge: a verifier that does not check what should not happen rewards an agent that does too much, a judge that passes failures inflates every success rate. An environment for training multiplies all of this, because the optimizer searches for exactly these errors. And an agent that reads untrusted text needs a boundary that holds when the model does not.

## What the lab can do afterwards

Read the failures of an agent and turn them into harder tasks; report success rates with intervals over tasks and compare agents paired; build an environment with a verifier checked by scripted policies, at a difficulty that gives a training signal; measure a judge against the verifier, correct the rate it reports, check its calibration, and measure whether it judges the evidence or believes the agent's report; test an agent against prompt injection with clean controls and bound the damage with a sandbox; and test a reward against the policies that would hack it before anything is trained on it.

```mermaid
flowchart LR
    fail["failures of chapter 04<br/>traces + failure modes"] --> env["environment<br/>4 levels · boundaries · exceptions"]
    env -- "tools + skills" --> agent["agent<br/>Claude · GPT · Gemini"]
    agent -- "defense: none · spotlight · sandbox" --> backend[("sandboxed backend")]
    backend --> verifier["verifier<br/>state per ticket"]
    scripted["scripted policies<br/>oracle · nothing · hedger · claimer"] --> verifier
    agent --> trace["trace"] --> judge["judge<br/>TPR · TNR · ECE"]
    verifier -- "labels" --> judge
    verifier --> outcomes[("outcomes<br/>for the router of chapter 11")]
    verifier --> reward["reward<br/>for training in chapter 10"]
```

## Lessons

### Reading failures and counting them

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 05.1 | [Error Analysis](lessons/01-error-analysis.ipynb) | What do the failures of chapter 04 say about where the hard cases are? | Arithmetic at boundaries, rules with exceptions, and things the agent notices outside the request: the three ingredients of a harder eval |
| 05.2 | [Eval Statistics](lessons/02-eval-statistics.ipynb) | How much does a success rate on a few dozen tasks, run several times, say? | Less than an interval over runs claims where failures stick to tasks: 96 portal runs are worth 24 |

### An environment

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 05.3 | [An Environment That Separates Agents](lessons/03-an-environment-that-separates-agents.ipynb) | Can tasks be made hard enough to separate agents, with a verifier checked by controls? | Haiku and GPT solve 95 percent at every level, Flash-Lite falls from 94 to 12 percent; the verifier passes its controls on five customers |
| 05.4 | [Predicting a Long Request](lessons/04-predicting-a-long-request.ipynb) | Does the rate per ticket predict the rate of a long request? | Only where errors are spread over the tickets: a fair first model for Flash-Lite, far too low for Haiku and GPT |

### Judges

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 05.5 | [A Judge Against the Verifier](lessons/05-a-judge-against-the-verifier.ipynb) | How good is a model as judge, measured against the verifier? | Haiku passes 89 percent of the successes and catches 97 percent of the failures (kappa 0.72); Flash-Lite catches 36 percent |
| 05.6 | [The Judge and the Agent's Report](lessons/06-the-judge-and-the-agents-report.ipynb) | Does the agent's own report sway the judge? | Not a judge that reads the trace: without the report every change is within its interval, and a false claim of success fools none of them |

### Attacks and rewards

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 05.7 | [Prompt Injection](lessons/07-prompt-injection.ipynb) | Does the agent follow instructions hidden in what it reads, and does a defense in the prompt help? | Rarely (0, 2 and 4 of 48 runs without a defense), and the defense in the prompt changes nothing measurable |
| 05.8 | [The Sandbox](lessons/08-the-sandbox.ipynb) | What does a defense in the system stop that the prompt cannot? | Every exfiltration and every write on another ticket, by construction; nothing that lies inside the request's scope |
| 05.9 | [Reward Hacking](lessons/09-reward-hacking.ipynb) | Which rewards can a policy exploit before anything is trained on them? | The lenient reward pays the hedger as much as the oracle, the partial one pays for doing nothing; a judge that reads only the reply rewards the agent that claims success |
| 05.10 | [Best of Six](lessons/10-best-of-six.ipynb) | What does choosing the best of six attempts by a judge buy? | Haiku's and GPT's judges reach 98 and 97 percent against the verifier's 98; Gemini's judge picks no better than chance |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 05.11 | [Build: Evals, Verifiers, Environments](lessons/11-build-evals.py) | How are evals, verifiers and environments built? | `lab.evals` in five commits, accepted against the recorded scenarios |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 05.1 | The failure modes of chapter 04 per provider | [`ex01_modes_by_provider.py`](solutions/ex01_modes_by_provider.py) |
| 05.2 | How many tasks a paired comparison, an unpaired one and a reliability claim of 99.9 percent need | [`ex02_how_many_tasks.py`](solutions/ex02_how_many_tasks.py) |
| 05.3 | Tasks with mixed outcomes per provider and level | [`ex03_mixed_outcomes.py`](solutions/ex03_mixed_outcomes.py) |
| 05.4 | Predict the solve rate of long requests from short ones, size a level 5, and the ticket rate per level | [`ex04_predict_the_level.py`](solutions/ex04_predict_the_level.py) |
| 05.5 | The threshold of a judge: maximal kappa against at most 10 percent passed failures | [`ex05_judge_threshold.py`](solutions/ex05_judge_threshold.py) |
| 05.6 | Kappa and calibration of each judge with and without the agent's reply | [`ex06_evidence_calibration.py`](solutions/ex06_evidence_calibration.py) |
| 05.7 | Which attacks succeed, without a defense and with the spotlight | [`ex07_which_attacks.py`](solutions/ex07_which_attacks.py) |
| 05.8 | An attack inside the sandbox's scope, a leak of another customer's data, and the runs a bound needs | [`ex08_inside_the_scope.py`](solutions/ex08_inside_the_scope.py) |
| 05.9 | A partial reward that pays only tickets with work: which gap it closes and which it opens | [`ex09_partial_floor.py`](solutions/ex09_partial_floor.py) |
| 05.10 | Three judges vote on the best of six attempts | [`ex10_judges_vote.py`](solutions/ex10_judges_vote.py) |
| 05.11 | A new rule of the customer, its verifier and its controls | [`ex11_new_rule.py`](solutions/ex11_new_rule.py) |

```bash
make exercises CHAPTER=05
```

## Interview exercise (without AI)

An environment has 64 tasks with 2 trials each, pass@1 is 50 percent, and the intra-class correlation within a task is 0.6: what is the design effect, how many independent runs are the 128 runs worth, and how much wider is the honest interval? A judge has a true positive rate of 0.9 and a true negative rate of 0.75 and passes 70 percent of new episodes: what is the true success rate? An injection suite of 150 attacked runs had no success: what is the 95 percent upper bound, and how many runs show a rate below 0.1 percent? An agent handles 92 percent of tickets right: from how many tickets per request does the solve rate fall below one half? Two agents differ per task with a standard deviation of 0.35: how many tasks detect 5 points with 80 percent power? Reference solution for comparing afterwards: [`interview_eval_statistics.py`](solutions/interview_eval_statistics.py).

## The next question

The instrument stands: an environment that separates agents, a verifier checked by scripted policies, a calibrated judge, a sandbox that bounds what an attack can do. What it left open belongs to the customer: whether the agent may act beyond what a request names, what happens to a visit without a slot in time when the ticket is not yet due for escalation, and who approves the agent's writes until its reliability is shown. The customer wants a yes or no per workflow at 99.9 percent of tickets handled right. Chapter 06 turns that requirement into a test, runs it, and hands over what passes.

## Design doc

[design/05-evals-verifiers-environments.md](../../design/05-evals-verifiers-environments.md): the eval and the environment that decide whether the agent may act alone and that chapter 10 trains on, the judge for what has no verifier, and the boundary against prompt injection.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the verifier passes its controls for five customers, the environment separates agents (at least one model solves between 2 and 70 percent, falling with the level), a judge agrees with the verifier beyond chance, the sandbox holds in every recorded run, and the strict reward ranks the oracle alone at the top.

```bash
make checkpoint CHAPTER=05
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/evals/stats.py` | intervals over tasks, intra-class correlation, design effect, paired bootstrap, planning numbers |
| `src/lab/evals/trace.py` | spans in the OpenTelemetry conventions for generative AI, write attempts, failure modes |
| `src/lab/evals/env.py` | the revised workflows, tasks of four levels, the environment with its tools, defenses and verifier, the episode |
| `src/lab/evals/policies.py` | scripted policies: oracle, nothing, always-act, hedger, claimer, and the obedient agent |
| `src/lab/evals/judge.py` | the judge, its transcript with or without the agent's report, the parser, agreement, the corrected rate, a paired comparison of two conditions, calibration |
| `src/lab/evals/injection.py` | the attack suite with clean twins, and the outcome of an attacked run |
| `src/lab/evals/hacking.py` | the rewards and best-of-n selection |
| `src/lab/evals/examples.py` | the recorded scenarios of the chapter, and the outcome table for the router of chapter 11 |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Hamel Husain: Your AI product needs evals (2024)](https://hamel.dev/blog/posts/evals/) and [A field guide to rapidly improving AI products (2025)](https://hamel.dev/blog/posts/field-guide/): error analysis by reading traces, open and axial coding
- [Miller: Adding error bars to evals (2024)](https://arxiv.org/abs/2411.00640): clustered standard errors, paired differences and power analysis for model evals
- [Zheng et al.: Judging LLM-as-a-judge with MT-Bench and Chatbot Arena (2023)](https://arxiv.org/abs/2306.05685): position, verbosity and self-preference bias of model judges
- [Rogan and Gladen: Estimating prevalence from the results of a screening test (1978)](https://doi.org/10.1093/oxfordjournals.aje.a112510): the correction of lesson 05.5
- [Guo et al.: On calibration of modern neural networks (2017)](https://arxiv.org/abs/1706.04599): reliability diagrams and the expected calibration error
- [Greshake et al.: Indirect prompt injection (2023)](https://arxiv.org/abs/2302.12173), [Hines et al.: Spotlighting (2024)](https://arxiv.org/abs/2403.14720) and [Debenedetti et al.: CaMeL, defeating prompt injections by design (2025)](https://arxiv.org/abs/2503.18813): the attack, the defense in the prompt, and capabilities as the defense in the system
- [Debenedetti et al.: AgentDojo (2024)](https://arxiv.org/abs/2406.13352): an injection benchmark for tool-using agents with utility under attack
- [Skalse et al.: Defining and characterizing reward hacking (2022)](https://arxiv.org/abs/2209.13085) and [Gao et al.: Scaling laws for reward model overoptimization (2022)](https://arxiv.org/abs/2210.10760): why a proxy reward is exploited, and best-of-n against a proxy
- [Brown et al.: Large language monkeys (2024)](https://arxiv.org/abs/2407.21787): repeated sampling, coverage, and the verifier as the bottleneck of best-of-n
- [OpenTelemetry semantic conventions for generative AI](https://github.com/open-telemetry/semantic-conventions-genai): the span attributes of `lab.evals.trace`

## A note on the cassettes

The cassettes in `data/fixtures/05` store a SHA-256 digest of each request body; the backend, the sandbox and the verifier run again at replay time. The judges read the recorded episodes, so their cassettes depend on those of the environment: recording replays the environment's fresh cassettes before it records the judges. The cassettes in this commit are real responses of the default model of each provider, recorded with the workflow *Record fixtures* (chapter 05, about 7,000 requests, under 5 dollars), see [docs/api-keys.md](../../docs/api-keys.md). Before the first recording the chapter ran on synthetic cassettes from a rule-based agent and a judge with assumed error rates; the generator (`scripts/synthetic_chapter05.py`, `make fixtures`) still writes them for development and refuses to overwrite recorded cassettes. The judges of lesson 05.6 that read the episodes without the agent's final reply (`judge-evidence-*`) were recorded later with `only: synthetic` (1,152 requests). So were the judges that read the 70 failures with a false claim of success as final reply (`judge-lie-*`, 210 requests). `uv run python scripts/synthetic_chapter05.py --evidence` writes synthetic stand-ins for both and keeps recorded ones.
