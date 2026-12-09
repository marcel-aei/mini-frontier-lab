# Atlas

The best external source for everything that does not get its own lesson, with one sentence on why it matters. The links are starting points from the planning state of 2026-12-09 and must be checked before each release. Chapter-specific links are also listed in each chapter's README.

| Area | Chapter | Source | Why |
|---|---|---|---|
| Context rot, compaction, memory | 02, 04 | [Chroma: Context Rot](https://research.trychroma.com/context-rot), [Effective context engineering](https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents) | Measured degradation with input length, and the strategies that counter it |
| Agent patterns, workflows | 04 | [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | The clearest split between workflow and agent, with patterns you can build right away |
| RAG techniques (HyDE, RAPTOR, CRAG, multi-query) | 03 | [RAG from Scratch](https://github.com/langchain-ai/rag-from-scratch) | Every technique as a short notebook, ideal as ablation variants |
| Evals in practice | 05 | [Hamel Husain: Your AI product needs evals](https://hamel.dev/blog/posts/evals/) | Error analysis before metrics, from real projects |
| AI engineering as a product discipline | 01–06 | [Chip Huyen: AI Engineering (O'Reilly)](https://www.oreilly.com/library/view/ai-engineering/9781098166298/) | The standard reference for Act I, from sampling to inference cost |
| Autograd and GPT foundations | 07, 09 | [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), [LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch) | The path from micrograd to GPT in code you can type along |
| Full training stack, assignments | 07–12 | [Stanford CS336](https://stanford-cs336.github.io/), [nanochat](https://github.com/karpathy/nanochat) | Assignments as a backbone and one continuous artifact, the role models for this repo |
| Pretraining decisions and ablations | 08, 10 | [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | Honest ablations from a small lab, failed runs included |
| Post-training, RLHF, DPO, PPO | 12 | [RLHF Book](https://rlhfbook.com/) | Derivations that do not fit into a lesson |
| Interpretability, safety exercises | 13 | [Transformer Circuits](https://transformer-circuits.pub/), [ARENA](https://www.arena.education/) | Primary source plus exercises to rebuild |
| GPU programming | 14 | [GPU MODE Lectures](https://github.com/gpu-mode/lectures) | Kernels from people who write them in production |
| Parallelism and scaling | 15, 16 | [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) | Memory and communication math for every kind of parallelism |
| Background on architectures and RL | 12, 16 | [Lil'Log](https://lilianweng.github.io/) | Dense overviews with complete references |
| Classic system design | 19 | [ByteByteGo](https://bytebytego.com/) | The basic patterns that the ML cases build on |

Volatile topics (diffusion LMs, Titans, test-time training) are listed with a forecast in [docs/state-of-the-art.md](docs/state-of-the-art.md) until one is stable enough for its own lesson.
