# Frontier Lab in Miniature

A course in 16 chapters that builds the core of a frontier AI lab at small scale: from the first API request to a model of its own, trained on an environment the lab built itself, and run in production. One system grows along the way. The chat app from chapter 02 gains search, an agent and evals, then a model of its own, runs on GKE and is finally improved by the lab itself.

**The scenario.** You found a small lab, and from chapter 01 on you have a customer: a mid-sized company, synthetic and generated from a seed, with documents, support conversations, workflows and a ground truth. Every chapter starts with a problem of this customer that the previous chapter made visible. In Act I you serve the customer with rented frontier models. In Act II the customer brings a high-volume workflow whose data may be processed only on systems it controls in the EU, which rules out every provider API whatever its price (chapter 06 shows the condition, the cost it bounds, and that a gateway which masks the personal data does not meet it): you learn how training works on a small model of your own, and deliver an open-weight model that you post-train with the same pipeline on the customer's environment. In Act III the customer asks what its model from chapter 10, with the calibrated router of chapter 11 in front of it, costs at which SLO; every chapter of the act answers one part of that question, and in the end the lab improves the system on its own.

**The loop.** The course follows the loop that the work of AI labs revolves around:

```text
Eval  ->  Verifier  ->  Environment  ->  Training  ->  Eval
```

A customer workflow becomes an eval, the eval gets a verifier, task plus verifier plus sandbox make an RL environment, a model is trained on it, and the result is measured again. Act I builds the left half of the loop, Act II the right half, Act III makes it fast, cheap and autonomous. Chapter 10 closes it: the lab's model trains on the environment that Act I built from the customer's case.

**Three numbers you can compare.** Every act ends with a measurement that can be put next to public references: Act I pass@1 and pass^2 of the small models on the customer's hardened agent suite, paired against the frontier models of the same providers, and a go/no-go per workflow at the customer's 99.9 percent target, Act II pass@1 and pass^2 of the lab's post-trained open-weight model on chapter 05's suite, paired against the providers' small API models that chapter 05 measured there, with the cost per task, Act III dollars per million tokens for the chapter-10 model with the router of chapter 11 at a held SLO.

Every chapter has six parts:

- **Lessons**: a notebook, a whiteboard or a short program, each explaining one idea.
- A **build session** that adds the chapter's code to `src/lab`, as a git branch with one commit per step.
- **Exercises** with reference solutions that run without an API key and are tested in CI.
- A **checkpoint**: a test suite with a measurable goal that shows the chapter's code works.
- A **design doc** in [`design/`](design/): problem, options, decision, measurement, cost, with the chapter's own numbers.
- An **interview exercise without AI**: solved without assistance, as in the coding and deep-dive rounds at the labs; the solution is in the repository for comparison afterwards. The interview questions at the end of each lesson are open questions for practice and have no reference solution.

## Quickstart

```bash
git clone https://github.com/marcel-aei/mini-frontier-lab && cd mini-frontier-lab
make setup          # uv sync (PyTorch included), pre-commit hooks
make test           # backbone tests, solutions and checkpoints
make lessons        # execute all notebooks (CPU, under 10 minutes)
make checkpoint CHAPTER=01
make exercises CHAPTER=01
```

`make setup` installs PyTorch with the rest: the CPU build from PyTorch's own index on Linux and Windows, the regular build from PyPI on macOS. Training on GPUs from chapter 09 on uses its own environment. The web sample of chapter 08 is part of the repository; only drawing it again needs the network and `pyarrow`, which `uv run --with pyarrow` adds for that one command.

Without an API key everything runs in **sample mode** against recorded responses. For real calls, copy `.env.example` to `.env`, add your keys and set `EXTERNAL_MODE=live`. How to create the keys, and how to record real cassettes with the GitHub workflow *Record fixtures*, is described in [docs/api-keys.md](docs/api-keys.md). What it takes to produce every recording again, the GPU runs included, is in [docs/reproducing.md](docs/reproducing.md).

Notebooks open in Jupyter, VS Code, Google Colab and on GitHub. Formulas use plain `$...$` and `$$...$$` math that KaTeX and MathJax both render, and plots use Computer Modern via matplotlib's mathtext, so no TeX installation is needed.

## The map

| Act | Chapter | The customer's problem | What gets built and taught | Checkpoint | Status |
|---|---|---|---|---|---|
| **I · Rented Intelligence** | [01 First Contact](act-1-rented-intelligence/01-first-contact/) | What does a request cost, and which model? | One client for all providers without an SDK, tokens, cost, latency, chat templates, thinking, structured output, constrained decoding, tool loop, MCP | The tool loop passes the cassette suite, the cost matches the bill | **ready** |
| | [02 The Chat App](act-1-rented-intelligence/02-the-chat-app/) | The staff want an assistant | Conversation tree, cache layout, context rot measured, compaction, memory, streaming with cancel and resume | Recall of planted facts at half the token budget | **ready** |
| | [03 Search](act-1-rented-intelligence/03-search/) | The assistant does not know the documents | The synthetic customer, embeddings (contrastive, two-tower), BM25 plus dense, reranking, contextual retrieval, search as a tool and as an MCP server | Ablation on questions with ground truth: recall@10 per technique, with interval | **ready** |
| | [04 The Agent](act-1-rented-intelligence/04-the-agent/) | The customer wants tasks done, not only answers | Agent loop, tool design (designed tools, the raw API, one command-line tool), context engineering, durable state, subagents and skills, a coding agent on its own repo, computer use, deep agents for long queues, multi-agent fan-out and handoffs, quorums and handoff states | pass@k and pass^k on sandbox tasks | **ready** |
| | [05 Evals, Verifiers, Environments](act-1-rented-intelligence/05-evals-verifiers-environments/) | How do we see that the agent improves, and that it is safe? | Error analysis, golden sets, a calibrated judge that reads the evidence rather than the agent's report, tracing, prompt injection and sandboxing, then task plus verifier plus sandbox as an RL environment, first reward hacking | An environment that separates agents (at least one model between 2 and 70 percent), a judge measured against the verifier, an injection suite without exfiltration | **ready** |
| | [06 The First Customer](act-1-rented-intelligence/06-the-first-customer/) | The customer hands its support workflows to the agent only if it is 99.9 percent reliable: go or no-go? | The handover. The requirement written as a pass^k target on the hardened suite from 05; how many independent runs it takes to show 99.9 percent with a 95 percent interval (about 3,000 without a single failure), and what that means for the size of the suite and for k; the scope cut to the tasks that meet it, with escalation to a person for the rest; a pilot on shadow traffic; the go/no-go report the customer signs; a data flywheel that turns pilot failures into new tasks of the suite; the gateway in front of the providers: pseudonyms for personal data with restoration, measured against ground truth in fields and free text, with rules and a local named-entity model, a guard on the signed invariants of every write, quotas per tenant, an audit log with the cost of each request; the deployment in Terraform; the customer's next question, which leads into Act II | **Act number:** pass@1 and pass^2 of the small models on the hardened customer suite, paired against the frontier models, with intervals over tasks, and a go/no-go per workflow against the 99.9 percent target | **ready** |
| **II · A Model of Our Own** | [07 Transformer and Arithmetic](act-2-a-model-of-our-own/07-transformer-and-arithmetic/) | The customer's next workflow needs a model on hardware it controls in the EU (end of 06): how is a model made, and what does it compute? | GPT from scratch (RoPE, RMSNorm, SwiGLU), FLOP and memory math, number formats, KV cache, sampling, logprobs; interpretability on the own model: grokking, Fourier circuit, probes, activation patching | The memory forecast matches the measurement, the model solves modular addition, patching finds the circuit | **ready** |
| | [08 Data](act-2-a-model-of-our-own/08-data/) | What does it learn from, which of the customer's text may go in, and can it come out again? | BPE tokenizer equal to nanochat's trainer, vocabulary size and the customer's text, a quality classifier distilled from an LLM judge, MinHash dedup, redaction of personal data measured against a ground truth, contamination against every test of the course, mixture of web and domain text, memorization of planted records | The tokenizer equals the reference; the pipeline runs on a FineWeb sample with measured filters; the contamination check finds every deliberately planted test item without a false alarm | **ready** |
| | [09 Pretraining](act-2-a-model-of-our-own/09-pretraining/) | How much model for how much money, and should the lab pretrain the customer's model at all or post-train an open-weight one? | Muon, WSD, stability, your own scaling-law fit, ablations at equal compute (dense against MoE, MHA against GQA and MLA), mid-training with context extension measured by the loss at each position and the recall test from 02, evals during training | CORE score per dollar against [nanochat](https://github.com/karpathy/nanochat); every ablation with interval | **ready** |
| | [10 Post-Training and RL](act-2-a-model-of-our-own/10-post-training-and-rl/) | The installer batches from 06 must stay on systems the customer controls in the EU, which no provider API meets, at the reliability the handover showed | One pipeline, two tracks: the lab's own model on single-ticket cards of the environment from 05, the measured track, and an open-weight model on the full agent environment, the delivered one. SFT as distillation from frontier traces with the verifier as filter, LoRA, PPO as classical RLHF's algorithm and GRPO as PPO without a critic, the details of GRPO (Dr. GRPO, DAPO, KL, several updates per batch) against seed noise, reward hacking against weak checks with an audit, asynchronous rollouts with the importance ratio, merging by weight arithmetic | **Act number:** pass@1 and pass^2 of the post-trained open-weight model on the customer suite from 05, per level, paired against the providers' API models measured there, with intervals over tasks and the cost per task; on the lab's own model, distilled and RL-trained success on 1,000 fresh tickets with paired intervals, every GRPO variant against the spread of three seeds, a reward hack found by audit | **ready** |
| | 11 Preferences, Alignment and Interpretability | The model must refuse what the customer forbids, do what it allows, and the chat app must know when to send a request to it and when to the API | Reward models (Bradley-Terry) and DPO as the line from RLHF to preference optimization, preferences from a model spec, refusal and over-refusal evals, the refusal direction and steering, SAE features; the router as a calibrated decision model: one forward pass, no generation, trained with a proper scoring rule on the verifier outcomes from 05 | Refusal and over-refusal rates with intervals before and after DPO; the router in the chat app sends the workflow to the own model and the rest to the API, with its calibration error (ECE) and interval, the success against the API alone, and the cost per episode below which the own model would pay off | ready |
| **III · Scale and Operate** | 12 Hardware and Parallelism | Which accelerator does the chapter-10 model need, and what does one retraining cost when the suite grows? | GPU and TPU model, roofline, profiling, Triton, FlashAttention, collectives, DDP, FSDP, tensor parallelism, checkpoints on Spot; all on the chapter-10 model and its retraining run | Own FlashAttention forward beats naive attention, the layout planner predicts memory, the roofline bound on cost per token of the chapter-10 model per accelerator is a calculation the profile confirms | planned |
| | 13 Serving from Scratch | How many of the customer's requests can one GPU serve with the chapter-10 model and the router from chapter 11, and at which latency? | An SLO and a load profile with three classes from the customer's traffic, prefill and decode (why a prefill-only router call costs a fraction of a generated answer), KV capacity of the hybrid model, a small engine with continuous batching, paged KV and prefix caching, queues and a simulator, the router inside the server | The simulator predicts throughput and p99 latency of the lab's engine on the customer's load profile, and the measurement confirms it within its interval | planned |
| | 14 Inference Efficiency | How cheap can the same requests get without losing reliability? | The profile and its levers, INT8 and INT4 weights, FP8 and FP4, quality against format measured as the pass^k from 06 and the router's ECE, speculative decoding against batching, chunked prefill and disaggregation, a production engine that confirms the simulator, L4 against H100 as a cost curve | Dollars per million tokens on one GPU at the latency target, without loss of pass^k beyond the interval; a production engine's benchmark confirms the simulator | planned |
| | 15 Platform on GKE | The customer goes live: what does the chapter-10 model with the router from chapter 11 cost at its SLO? | A capacity plan, infrastructure as code in EU regions only, cold starts, routing with fallback (installer batches never go to the API), autoscaling on the customer's traffic profile, tenants, observability, SLOs with an error budget and a quality SLO, a canary sized by a power calculation, load test, failure drill, chargeback | **Act number:** dollars per million tokens for the chapter-10 model with the router from chapter 11 at a held SLO, against the frontier API alone from 06 | planned |
| | 16 Finale: The Lab Improves Itself | Can the system get cheaper at the same SLO without you? | The verifier as the ceiling, an experiment agent for training runs, prompt and harness optimization (e.g. GEPA) on the deep agent of 04.10, CoT monitoring, reward-hacking audit, the whole loop once autonomously: new tasks from the flywheel, retraining, a recalibrated router, redeployment | The experiment agent improves a run on a held-out split without seeing the eval; the act number from 15 measured again, with interval | planned |

A chapter is done when its checkpoint is green in CI and its interview exercise has been solved without AI; only then does the next one start. A new lesson needs a reason at the customer; a topic without one goes to [ATLAS.md](ATLAS.md). Volatile topics are tracked in [docs/state-of-the-art.md](docs/state-of-the-art.md) until they are stable enough for a lesson.

## Repository layout

```text
src/lab/              the backbone, grows chapter by chapter (so far: core, clients, chat, customer, search, agent, evals, handover, gateway, model, data, pretrain, posttrain)
tests/                tests for the backbone
act-N-.../NN-slug/    one chapter: README.md, lessons/, solutions/, checkpoint/
data/fixtures/        recorded API responses (cassettes), recorded training runs (from chapter 07) and a web sample (chapter 08), for sample mode
design/               one design doc per chapter
docs/                 lesson format, API keys, reproducing, state of the art, GCP and costs
templates/            templates for new lessons, chapters, checkpoints, design docs
scripts/              execute notebooks, check lessons, record cassettes, draw the web sample, train the recorded runs
.claude/              repo harness for Claude Code: skills new-lesson and check-lesson, one hook
```

**The file extension is the medium:** `.ipynb` is a concept lesson with formulas and plots, `.excalidraw` a whiteboard, `.py` a program or a build session. Notebooks import from `lab` and contain little logic. The format is described in [docs/lesson-format.md](docs/lesson-format.md).

**Branches:** `main` holds the final state. Every build session has a branch `stage/NN-slug` with one commit per step. Its first commit replaces the chapter's code with empty modules and red tests, the rest of the repository as it is; each further commit turns more tests green, and the last one equals `main`. CI checks that every ladder ends at the current code. Check one out with `make stage CHAPTER=NN`.

**Sizes:** every experiment has three configurations, selected via `LAB_SIZE`: `tiny` (CPU, under 2 minutes, CI), `small` (one L4) and `full`, the size of the chapter's recorded runs. In chapters 07 and 08 `full` still runs on a CPU (under an hour per run); from chapter 09 on it means GPUs on GCP.

## License

Code under [MIT](LICENSE), teaching content under [CC BY 4.0](LICENSE-CONTENT).
