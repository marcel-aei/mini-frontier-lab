# Frontier Lab in Miniature

A course in 20 chapters that builds the core of a frontier AI lab at small scale, from the first API request to a model of its own, its evaluation and its operation. A single system grows along the way. The chat app from chapter 02 gains knowledge, an agent, evals, then a model of its own, finally runs on GKE and gets improved by one of the lab's own agents.

Every chapter has four parts:

- **Lessons**: a notebook, a whiteboard or a short program, each explaining one idea.
- A **build session** that adds the chapter's code to `src/lab`, as a git branch with one commit per step.
- **Exercises** with reference solutions that run without an API key and are tested in CI.
- A **checkpoint**: a test suite with a measurable goal that shows the chapter's code works.

## Quickstart

```bash
git clone https://github.com/marcel-aei/mini-frontier-lab && cd mini-frontier-lab
make setup          # uv sync, pre-commit hooks
make test           # backbone tests, solutions and checkpoints
make lessons        # execute all notebooks (CPU, under 5 minutes)
make checkpoint CHAPTER=01
make exercises CHAPTER=01
```

Without an API key everything runs in **sample mode** against recorded responses. For real calls, copy `.env.example` to `.env`, add your keys and set `EXTERNAL_MODE=live`. How to create the keys, and how to record real cassettes with the GitHub workflow *Record fixtures*, is described in [docs/api-keys.md](docs/api-keys.md).

Notebooks open in Jupyter, VS Code, Google Colab and on GitHub. Formulas use plain `$...$` and `$$...$$` math that KaTeX and MathJax both render, and plots use Computer Modern via matplotlib's mathtext, so no TeX installation is needed.

## The map

| Act | Chapter | What the lab can do afterwards | Status |
|---|---|---|---|
| **I · Rented Intelligence** | [01 First Contact](act-1-rented-intelligence/01-first-contact/) | Every frontier model behind one client, with cost, structured output and a tool loop without an SDK | **ready** |
| | [02 The Chat App](act-1-rented-intelligence/02-the-chat-app/) | A Claude-like app with a conversation tree, streaming, cache layout, compaction and memory | **ready** |
| | 03 Knowledge | Your own embeddings, hybrid search, reranking, contextual retrieval, agentic search as an MCP server | planned |
| | 04 The Agent | Agent loop, tool design, context engineering, durable execution, subagents, skills, hooks | planned |
| | 05 Evals and Safety | Error analysis, golden sets, a calibrated judge, tracing, injection defense, sandboxing | planned |
| | 06 The First Customer | An FDE engagement from discovery to deploy, in 8 ladder steps | planned |
| **II · A Model of Our Own** | 07 Workbench | Autograd, backprop, tensors, FLOP and memory math, number formats | planned |
| | 08 Data and Tokenizer | Crawl to text, quality filters, MinHash dedup, mixing, synthetic rephrasing, BPE | planned |
| | 09 The Transformer | GPT from scratch with RoPE, RMSNorm, SwiGLU, KV cache and sampling | planned |
| | 10 Pretraining Like a Lab | Muon, WSD, stability, your own scaling laws, data ablations, mid-training | planned |
| | 11 Eval Infrastructure | Eval harness, confidence intervals, contamination, your own capability eval | planned |
| | 12 Post-Training | SFT, LoRA, reward model, DPO, GRPO with verifiers, a small RL system, distillation | planned |
| | 13 Alignment and Safety | Model spec, constitutional AI, red teaming, refusal evals, interpretability | planned |
| **III · Scale and Operate** | 14 GPUs and Kernels | A mental model of the GPU, roofline, Triton, FlashAttention, profiling, TPUs | planned |
| | 15 Distributed Training | Collectives, DDP, ZeRO/FSDP, tensor and pipeline parallelism, checkpoints | planned |
| | 16 Architecture Upgrades | GQA, MLA, MoE, hybrid attention, multi-token prediction, vision encoder | planned |
| | 17 Inference and Serving | Prefill/decode, quantization down to FP4, speculative decoding, batching, prefix caching | planned |
| | 18 Platform on GKE | Kind, GKE via Terraform, vLLM behind Inference Gateway, autoscaling, SLOs, chaos | planned |
| | 19 Lab Operations and System Design | Back-of-the-envelope, ChatGPT end to end, training and RL platform, SRE | planned |
| | 20 Finale: Self-Improvement | Verifiers as the ceiling, GEPA, harness evolution, autoresearch, reward hacking audit | planned |

Season 1 is Act I. A chapter is done when its checkpoint is green in CI and all its lessons are published; only then does the next one start. Anything that does not get its own lesson is listed in [ATLAS.md](ATLAS.md).

## Repository layout

```text
src/lab/              the backbone, grows chapter by chapter (so far: core, clients, chat)
tests/                tests for the backbone
act-N-.../NN-slug/    one chapter: README.md, lessons/, solutions/, checkpoint/
data/fixtures/        recorded API responses (cassettes) for sample mode
docs/                 lesson format, API keys, state of the art, GCP and costs
templates/            templates for new lessons, chapters, checkpoints, design docs
scripts/              execute notebooks, check lessons, record cassettes
.claude/              repo harness for Claude Code: skills new-lesson and check-lesson, one hook
```

**The file extension is the medium:** `.ipynb` is a concept lesson with formulas and plots, `.excalidraw` a whiteboard, `.py` a program or a build session. Notebooks import from `lab` and contain little logic. The format is described in [docs/lesson-format.md](docs/lesson-format.md).

**Branches:** `main` holds the final state. Every build session has a branch `stage/NN-slug` that starts from the state of the previous chapter, with one commit per step; each commit turns more tests green. Check one out with `make stage CHAPTER=NN`.

**Sizes:** every experiment has three configurations: `tiny` (CPU, under 2 minutes, CI), `small` (one L4) and `full` (multi-GPU on GCP), selected via `LAB_SIZE`.

## More routes

This course is the first route. More routes (Probabilistic ML, Probabilistic Numerics, Deep Learning) will live in their own folders `route-<name>/` at the root, with the same lesson format. Shared code goes into `src/lab`, route-specific code into a subpackage `src/lab/<route>/`.

## License

Code under [MIT](LICENSE), teaching content under [CC BY 4.0](LICENSE-CONTENT).
