# Frontier Lab in Miniature

A course in 16 chapters that builds the core of a frontier AI lab at small scale: from the first API request to a model of its own, trained on an environment the lab built itself, and run in production. One system grows along the way. The chat app from chapter 02 gains search, an agent and evals, then a model of its own, runs on Kubernetes and is finally improved by the lab itself.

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

**Working through a chapter.** Read the customer's problem in the chapter's README, then take the lessons in order and solve each lesson's exercises before the next. The lesson table of every chapter README gives each lesson's question and the answer its measurement gives, grouped into blocks, so it doubles as a summary of the chapter. Then follow the build session on its branch, run the checkpoint, solve the interview exercise without AI, and read the design doc, which collects the chapter's decisions and numbers. The finished chapters hold 193 lessons, 15 build sessions and 196 exercises.

## Quickstart

```bash
git clone https://github.com/marcel-aei/mini-frontier-lab && cd mini-frontier-lab
make setup          # uv sync (PyTorch included), pre-commit hooks
make test           # backbone tests, solutions and checkpoints
make lessons        # execute all notebooks (CPU)
make checkpoint CHAPTER=01
make exercises CHAPTER=01
```

`make setup` installs PyTorch with the rest: the CPU build from PyTorch's own index on Linux and Windows, the regular build from PyPI on macOS. Training on GPUs from chapter 09 on uses its own environment. The web sample of chapter 08 is part of the repository; only drawing it again needs the network and `pyarrow`, which `uv run --with pyarrow` adds for that one command.

Without an API key everything runs in **sample mode** against recorded responses. For real calls, copy `.env.example` to `.env`, add your keys and set `EXTERNAL_MODE=live`. How to create the keys, and how to record real cassettes with the GitHub workflow *Record fixtures*, is described in [docs/api-keys.md](docs/api-keys.md). What it takes to produce every recording again, the GPU runs included, is in [docs/reproducing.md](docs/reproducing.md).

Notebooks open in Jupyter, VS Code, Google Colab and on GitHub. Formulas use plain `$...$` and `$$...$$` math that KaTeX and MathJax both render, and plots use Computer Modern via matplotlib's mathtext, so no TeX installation is needed.

## The map

| Act | Chapter | The customer's question | What gets built | Checkpoint | Status |
|---|---|---|---|---|---|
| **I · Rented Intelligence** | [01 First Contact](act-1-rented-intelligence/01-first-contact/) · 5 | What does a request cost, and which model? | One client for all providers, tokens and cost, structured output, the tool loop, MCP | The tool loop passes the suite, the cost matches the bill | ready |
| | [02 The Chat App](act-1-rented-intelligence/02-the-chat-app/) · 6 | The staff want an assistant | Conversation tree, cache layout, context rot, compaction, memory, streaming | Recall of planted facts at half the token budget | ready |
| | [03 Search](act-1-rented-intelligence/03-search/) · 9 | The assistant does not know the documents | Embeddings, BM25 plus dense, reranking, search as a tool | Recall@10 per technique, with interval | ready |
| | [04 The Agent](act-1-rented-intelligence/04-the-agent/) · 16 | The customer wants tasks done, not only answers | Agent loop, tool design, context engineering, subagents and skills, deep agents, multi-agent | pass@k and pass^k on sandbox tasks | ready |
| | [05 Evals, Verifiers, Environments](act-1-rented-intelligence/05-evals-verifiers-environments/) · 10 | How do we see that the agent improves, and that it is safe? | Error analysis, a calibrated judge, prompt injection, an RL environment, reward hacking | An environment that separates agents; a judge measured against the verifier | ready |
| | [06 The First Customer](act-1-rented-intelligence/06-the-first-customer/) · 15 | Is the agent 99.9 percent reliable: go or no-go? | pass^k on the hardened suite, scope cut, shadow pilot, flywheel, a gateway with pseudonyms, Kubernetes manifests | **Act number I:** pass@1 and pass^2, small against frontier models, go/no-go per workflow | ready |
| **II · A Model of Our Own** | [07 Transformer and Arithmetic](act-2-a-model-of-our-own/07-transformer-and-arithmetic/) · 14 | How is a model made, and what does it compute? | GPT from scratch, FLOP and memory math, KV cache, sampling, grokking and its circuit | Memory forecast matches, patching finds the circuit | ready |
| | [08 Data](act-2-a-model-of-our-own/08-data/) · 12 | What does it learn from, and can the customer's text come out again? | BPE tokenizer, quality classifier, dedup, redaction, contamination, mixture, memorization | Tokenizer equals the reference, every planted test item found | ready |
| | [09 Pretraining](act-2-a-model-of-our-own/09-pretraining/) · 19 | How much model for how much money, and pretrain at all? | Muon, WSD, a scaling-law fit, ablations at equal compute, mid-training, a run on 8 H100 | CORE per dollar against nanochat | ready |
| | [10 Post-Training and RL](act-2-a-model-of-our-own/10-post-training-and-rl/) · 14 | Can a model on the customer's own systems do the installer batches? | SFT as distillation, LoRA, PPO and GRPO, reward hacking, asynchronous rollouts, merging | **Act number II:** pass@1 and pass^2 of the open-weight model, paired against the APIs, cost per task | ready |
| | [11 Preferences, Alignment and Interpretability](act-2-a-model-of-our-own/11-preferences-alignment-and-interpretability/) · 9 | What must the model refuse, and which requests should it get? | Reward models and DPO, refusal and its direction, SAE features, a calibrated router and judge | Refusal rates before and after DPO; the router's ECE and success against the API | ready |
| **III · Scale and Operate** | [12 Hardware and Parallelism](act-3-scale-and-operate/12-hardware-and-parallelism/) · 17 | Which accelerator does the model need, and what does a retraining cost? | Roofline on an H100, profiles, Triton and FlashAttention, fp8, a memory planner, DDP and ZeRO-3 on 8 GPUs, checkpoints for preemptible machines | Every single-GPU measurement behind its roofline bound, parallel code equals one process | ready |
| | [13 Serving from Scratch](act-3-scale-and-operate/13-serving-from-scratch/) · 15 | How many requests can one GPU serve, at which latency? | Objectives per class, continuous batching, paged KV, prefix caching, preemption, a simulator checked against the engine | The engine equals plain generation; the simulator predicts the engine's recorded loads | ready |
| | [14 Inference Efficiency](act-3-scale-and-operate/14-inference-efficiency/) · 16 | How cheap can the requests get without losing reliability? | INT8, INT4, FP8, speculative decoding, chunked prefill, a production engine against the simulator | Dollars per million tokens at the latency target, no loss of pass^k | ready |
| | [15 Platform on Kubernetes](act-3-scale-and-operate/15-platform-on-kubernetes/) · 16 | What does the model with its router cost at the customer's SLO? | Capacity plan, EU-only infrastructure as code, autoscaling, SLOs and error budgets, canary, chargeback | **Act number III:** dollars per million tokens at a held SLO, against the API | ready |
| | 16 Finale: The Lab Improves Itself | Can the system get cheaper at the same SLO without you? | An experiment agent, prompt and harness optimization, CoT monitoring, the whole loop once autonomously | The act number from 15 measured again, improved without you | planned |

The number after each chapter is its count of lessons; every chapter adds a build session. Each chapter README states the problem in full, gives every lesson's question and measured answer, and the checkpoint's goal in detail.

A chapter is done when its checkpoint is green in CI and its interview exercise has been solved without AI; only then does the next one start. A new lesson needs a reason at the customer; a topic without one goes to [ATLAS.md](ATLAS.md). Volatile topics are tracked in [docs/state-of-the-art.md](docs/state-of-the-art.md) until they are stable enough for a lesson.

## Repository layout

```text
src/lab/              the backbone, grows chapter by chapter (so far: core, clients, chat, customer, search, agent, evals, handover, gateway, model, data, pretrain, posttrain, align, decision, hardware, serve)
tests/                tests for the backbone
act-N-.../NN-slug/    one chapter: README.md, lessons/, solutions/, checkpoint/
data/fixtures/        recorded API responses (cassettes), recorded training runs (from chapter 07) and a web sample (chapter 08), for sample mode
design/               one design doc per chapter
docs/                 lesson format, API keys, reproducing, GPU providers, costs, state of the art
templates/            templates for new lessons, chapters, checkpoints, design docs
scripts/              execute notebooks, check lessons, record cassettes, draw the web sample, train the recorded runs
.claude/              repo harness for Claude Code: skills new-lesson and check-lesson, one hook
```

**The file extension is the medium:** `.ipynb` is a concept lesson with formulas and plots, `.excalidraw` a whiteboard, `.py` a program or a build session. Notebooks import from `lab` and contain little logic. The format is described in [docs/lesson-format.md](docs/lesson-format.md).

**Branches:** `main` holds the final state. Every build session has a branch `stage/NN-slug` with one commit per step. Its first commit replaces the chapter's code with empty modules and red tests, the rest of the repository as it is; each further commit turns more tests green, and the last one equals `main`. CI checks that every ladder ends at the current code. Check one out with `make stage CHAPTER=NN`.

**Sizes:** every experiment has three configurations, selected via `LAB_SIZE`: `tiny` (CPU, under 2 minutes, CI), `small` (one GPU) and `full`, the size of the chapter's recorded runs. In chapters 07 and 08 `full` still runs on a CPU (under an hour per run); from chapter 09 on it means rented GPUs, H100s and a bucket at Nebius ([docs/gpu-providers.md](docs/gpu-providers.md)).

## License

Code under [MIT](LICENSE), teaching content under [CC BY 4.0](LICENSE-CONTENT).
