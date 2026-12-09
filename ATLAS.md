# Atlas

Die beste externe Quelle für alles, was kein eigenes Video bekommt, mit einem Satz, warum es zählt. Die Links sind Startwerte aus dem Planungsstand vom 2026-12-09 und vor jeder Veröffentlichung zu prüfen. Kapitelspezifische Links stehen zusätzlich im README jedes Kapitels.

| Bereich | Kapitel | Quelle | Warum |
|---|---|---|---|
| Agenten-Muster, Workflows | 04 | [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | Die klarste Trennung von Workflow und Agent, mit Mustern, die man sofort baut |
| RAG-Techniken (HyDE, RAPTOR, CRAG, Multi-Query) | 03 | [RAG from Scratch](https://github.com/langchain-ai/rag-from-scratch) | Jede Technik als kurzes Notebook, ideal als Ablationsvarianten |
| Evals in der Praxis | 05 | [Hamel Husain: Your AI product needs evals](https://hamel.dev/blog/posts/evals/) | Error Analysis vor Metriken, aus echten Projekten |
| AI Engineering als Produktdisziplin | 01–06 | [Chip Huyen: AI Engineering (O'Reilly)](https://www.oreilly.com/library/view/ai-engineering/9781098166298/) | Das Standardwerk für Akt I, von Sampling bis Inference-Kosten |
| Grundlagen Autograd und GPT | 07, 09 | [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html), [LLMs from Scratch](https://github.com/rasbt/LLMs-from-scratch) | Der Weg von micrograd zu GPT in Code, den man nachtippen kann |
| Ganzer Trainingsstack, Assignments | 07–12 | [Stanford CS336](https://stanford-cs336.github.io/), [nanochat](https://github.com/karpathy/nanochat) | Assignments als Rückgrat und ein durchgängiges Artefakt, die Vorbilder dieses Repos |
| Pretraining-Entscheidungen und Ablationen | 08, 10 | [Smol Training Playbook](https://huggingface.co/spaces/HuggingFaceTB/smol-training-playbook) | Ehrliche Ablationen eines kleinen Labs, inklusive gescheiterter Läufe |
| Post-Training, RLHF, DPO, PPO | 12 | [RLHF Book](https://rlhfbook.com/) | Herleitungen, die im Video keinen Platz haben |
| Interpretability, Safety-Übungen | 13 | [Transformer Circuits](https://transformer-circuits.pub/), [ARENA](https://www.arena.education/) | Primärquelle plus Übungen zum Nachbauen |
| GPU-Programmierung | 14 | [GPU MODE Lectures](https://github.com/gpu-mode/lectures) | Kernels von Leuten, die sie produktiv schreiben |
| Parallelismus und Skalierung | 15, 16 | [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook), [How to Scale Your Model](https://jax-ml.github.io/scaling-book/) | Speicher- und Kommunikationsrechnung für jede Parallelisierung |
| Hintergrund zu Architekturen und RL | 12, 16 | [Lil'Log](https://lilianweng.github.io/) | Dichte Übersichten mit vollständigen Referenzen |
| Klassisches System Design | 19 | [ByteByteGo](https://bytebytego.com/) | Die Grundmuster, auf denen die ML-Fälle aufsetzen |

Volatile Themen (Diffusion-LMs, Titans, Test-Time Training) stehen mit Prognose in [docs/state-of-the-art.md](docs/state-of-the-art.md), bis eines stabil genug für ein eigenes Video ist.
