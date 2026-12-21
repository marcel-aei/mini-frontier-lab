# Atlas

The best external source for everything that does not get its own lesson, with one sentence on why it matters. A topic lands here when it has no reason at the customer, or when it is a field of its own. The links are starting points and must be checked before each release. Chapter-specific links are also listed in each chapter's README.

## Background per chapter

| Area | Chapter | Source | Why |
|---|---|---|---|
| AI engineering as a product discipline | 01–06 | [Chip Huyen: AI Engineering (O'Reilly)](https://www.oreilly.com/library/view/ai-engineering/9781098166298/) | The standard reference for Act I, from sampling to inference cost |
| Context rot, compaction, memory | 02, 04 | [Chroma: Context Rot](https://www.trychroma.com/research/context-rot), [Effective context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | Measured degradation with input length, and the strategies that counter it |
| Agent patterns, workflows | 04 | [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | The clearest split between workflow and agent, with patterns you can build right away |
| LLM application security | 05, 06 | [OWASP Top 10 for LLM applications](https://genai.owasp.org/llm-top-10/) | The common list of risks, from prompt injection to unbounded consumption; chapters 05 and 06 measure the defenses against four of them |
| Evals in practice | 05 | [Hamel Husain: Your AI product needs evals](https://hamel.dev/blog/posts/evals/) | Error analysis before metrics, from real projects |
| GPT foundations | 07 | [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), [LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch) | The path to a GPT in code you can type along |
| Full training stack, assignments | 07–11 | [Stanford CS336](https://cs336.stanford.edu/), [nanochat](https://github.com/karpathy/nanochat) | Assignments as a backbone and one continuous artifact; nanochat is the reference for chapter 09's number |
| Pretraining decisions and ablations | 08, 09 | [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | Honest ablations from a small lab, failed runs included |
| Post-training, RLHF, DPO, PPO | 10, 11 | [RLHF Book](https://rlhfbook.com/) | Derivations that do not fit into a lesson |
| Interpretability and safety exercises | 07, 11 | [Transformer Circuits](https://transformer-circuits.pub/), [ARENA](https://www.arena.education/) | Primary source plus exercises to rebuild |
| GPU programming | 12 | [GPU MODE Lectures](https://github.com/gpu-mode/lectures) | Kernels from people who write them in production |
| Parallelism and scaling | 12 | [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) | Memory and communication math for every kind of parallelism |
| Background on architectures and RL | 09, 10 | [Lil'Log](https://lilianweng.github.io/) | Dense overviews with complete references |

## Agent patterns by name

The common names of agent patterns, and where the course builds and measures each one. The names come from talks, papers and framework documentation; the mechanism behind each is what the lesson measures.

| Pattern | Where | What is measured there |
|---|---|---|
| Tool loop (reason, act, observe; ReAct) | 01.4, 04.1, 04.2 | the loop without an SDK; pass@k and pass^k of the loop on the customer's tasks |
| Prompt chaining | 03.4 to 03.6 | fixed steps one after the other: a context per chunk, then retrieval, fusion and reranking |
| Routing | 03.7 (exercise), 11 | one search first and the tool only when needed; later the router that sends a ticket to the lab's own model or a frontier model |
| Parallelization: sectioning | 04.13 | a fan-out of independent tickets: wall clock against tokens, and where shared state breaks it (exercise 04.13) |
| Parallelization: voting | 04.15, 05.10 (exercise) | a quorum of three triage agents from one context or from three, and why errors tied to a context survive the vote; three judges vote on the best of six attempts |
| Orchestrator and workers | 04.6, 04.10 | a subagent behind a tool; a lead that delegates every ticket to a worker with a fresh context |
| Plan and execute | 04.10 | a plan file written first and marked as the work proceeds, which survives compaction |
| Evaluator and optimizer, reflection | 05.5, 05.10 | a calibrated judge and its two error rates, with and without the agent's own report and against a false claim of success; best-of-n against a judge, and how the optimizer finds the judge's errors |
| Handoffs, a pipeline of roles | 04.14, 04.16 | triage and executor: the error that travels across a handoff, with and without a check; handoff states (done, stale, unknown) checked in code |
| Tool design, one command-line tool | 04.3, 04.4 | designed tools against the raw REST API and against one shell tool with the same results: success, pass^2 and the cost of one success |
| Agentic search without an index (grep and read) | 03.8 | the agent with grep and reading over the documents against the agent with a search tool, on the same one- and two-hop questions |
| Skills, context loaded on demand | 04.5 | tokens and accuracy against everything in the prompt |
| Compaction and memory | 02.5, 04.10 | four strategies on long chats; clearing old tool results in a long run |
| Durable execution, checkpoint and resume | 04.7 | a journal, resume after a crash and idempotency keys at every crash point |
| Computer use | 04.9 | screens and input actions against designed tools, in steps and tokens |
| Human in the loop | 06.5, 06.7 | proposals that a person confirms where the gate failed; a shadow pilot beside the team |
| Guardrails on actions | 06.9 | a guard on the signed invariants of every write, before it happens |
| Self-improvement | 16 | an agent that improves the lab's own runs and harness against a held-out verifier |

## Topics without a lesson

| Topic | Near chapter | Source | Why it has no lesson |
|---|---|---|---|
| RAG variants: HyDE, RAPTOR, CRAG, multi-query | 03 | [RAG from Scratch](https://github.com/langchain-ai/rag-from-scratch) | Search is a tool of the agent, not a fixed pipeline; every variant is a short notebook there |
| Approximate nearest-neighbour indexes, vector quantization | 03, 14 | [HNSW](https://arxiv.org/abs/1603.09320), [The Faiss library](https://arxiv.org/abs/2401.08281) | The customer's 446 chunks need brute force only; the interview exercise of chapter 03 sizes the case where they do not |
| Late interaction and learned sparse retrieval | 03 | [ColBERT](https://arxiv.org/abs/2004.12832), [SPLADE](https://arxiv.org/abs/2107.05720) | Between a two-tower model and a cross-encoder; chapter 03 measures the two ends |
| Agent frameworks, LangGraph | 04 | [LangGraph documentation](https://docs.langchain.com/oss/python/langgraph/overview) | Frameworks change faster than a course; chapter 04 teaches the pattern from scratch, and lesson 04.10 names what a framework takes over and what it hides |
| Trained recognizers for personal data | 06 | [Microsoft Presidio](https://github.com/microsoft/presidio) | Pattern rules and trained recognizers in one framework; lesson 06.12 measures rules alone, lesson 06.13 adds a named-entity model, both against the batches' ground truth |
| Tamper-evident logs beyond a hash chain | 06 | [Crosby and Wallach: Efficient data structures for tamper-evident logging (2009)](https://www.usenix.org/legacy/event/sec09/tech/full_papers/crosby.pdf) | Proofs for single entries and for consistency between versions; the chain of lesson 06.10 is the simplest case |
| Multi-agent deep research | 04 | [How we built our multi-agent research system](https://www.anthropic.com/engineering/multi-agent-research-system) | A product architecture, built on the subagents and the fan-out of chapter 04 (lessons 04.6, 04.10, 04.13) |
| Agent benchmarks with state verifiers | 04 | [τ-bench (Yao et al., 2024)](https://arxiv.org/abs/2406.12045) | Simulated customer service with database checks and pass^k, the model of the tasks in chapter 04 |
| Durable execution | 04 | [Temporal: Workflows](https://docs.temporal.io/workflows) | The journal and resume of lesson 04.7 as infrastructure, with retries and timers |
| Computer-use benchmarks | 04 | [OSWorld (Xie et al., 2024)](https://arxiv.org/abs/2404.07972) | Real desktop applications with screenshots; shows how far screen agents are from API agents |
| Autograd by hand | 07 | [micrograd](https://github.com/karpathy/micrograd) | A classic to type along; chapter 07 starts at the transformer |
| Transcoders and attribution graphs | 07, 11 | [Circuit tracing: methods](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) | Interpretability as a field of its own; the course practices patching, probes and SAE features on its own model |
| Dangerous-capability evals and responsible scaling policies | 11, 16 | [Evaluating Frontier Models for Dangerous Capabilities](https://arxiv.org/abs/2403.13793), [Anthropic RSP](https://www.anthropic.com/responsible-scaling-policy) | Governance and evals at frontier scale, beyond what a small model can show |
| Synthetic rephrasing of pretraining data | 08 | [Maini et al.: Rephrasing the web (2024)](https://arxiv.org/abs/2401.16380) | Rephrasing every domain document costs one model call each; chapter 08 measures what repeating the documents does instead |
| Multi-token prediction | 09 | [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437) | No reason at the customer; an ablation for those who want one |
| Vision encoders and VLMs | 09 | [Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485) | The customer case is text; multimodality would need its own scenario |
| Linear attention, state-space models | 09, 13 | [Mamba](https://arxiv.org/abs/2312.00752), [Gated Delta Networks](https://arxiv.org/abs/2412.06464) | Architecture only with a reason; the course ablates MoE, GQA and MLA, which training and serving cost motivate |
| Pipeline and context parallelism | 12 | [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) | Needed only beyond the model sizes of this course |
| Multi-LoRA serving | 13 | [S-LoRA](https://arxiv.org/abs/2311.03285) | One adapter per customer is a serving variant of chapter 10's LoRA |

Volatile topics (diffusion LMs, Titans, test-time training) are listed with a forecast in [docs/state-of-the-art.md](docs/state-of-the-art.md) until one is stable enough for its own lesson.
