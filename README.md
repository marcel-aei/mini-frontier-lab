# Frontier Lab in Miniatur

Ein Abenteuer in 20 Kapiteln: Du gründest ein Lab und baust es von der ersten API-Anfrage bis zum Frontier Lab im Kleinen. Dabei wächst ein einziges System mit. Die Chat-App aus Kapitel 02 bekommt Wissen, einen Agenten, Evals, dann ein eigenes Modell, läuft am Ende auf GKE und wird von einem Agenten des Labs selbst verbessert.

Jedes Kapitel hat 5 bis 7 **Shorts** à 5 Minuten (Notebook, Whiteboard oder Programm), eine **Build-Session** à 30 bis 60 Minuten als Git-Branch und eine **Boss-Quest** mit messbarem Ziel, das CI prüft.

## Quickstart

```bash
git clone https://github.com/marcel-aei/mini-frontier-lab && cd mini-frontier-lab
make setup          # uv sync, Pre-commit-Hooks
make test           # Rückgrat-Tests und Boss-Quests
make lessons        # alle Notebooks ausführen (CPU, unter 5 Minuten)
make quest KAPITEL=01
```

Ohne API-Key läuft alles im **Sample-Modus** gegen aufgezeichnete Antworten. Für echte Aufrufe `.env.example` nach `.env` kopieren, Keys eintragen und `EXTERNAL_MODE=live` setzen.

## Die Karte

| Akt | Kapitel | Was das Lab danach kann | Status |
|---|---|---|---|
| **I · Gemietete Intelligenz** | [01 Erster Kontakt](akt-1-gemietete-intelligenz/01-erster-kontakt/) | Jedes Frontier-Modell über einen Client, mit Kosten, Structured Output und Tool-Loop ohne SDK | **bereit** |
| | 02 Die Chat-App | Claude-artige App mit Konversationsbaum, Streaming, Cache-Layout, Kompaktierung und Memory | geplant |
| | 03 Wissen | Eigene Embeddings, hybride Suche, Reranking, Contextual Retrieval, agentische Suche als MCP-Server | geplant |
| | 04 Der Agent | Agent-Loop, Tool-Design, Context Engineering, Durable Execution, Subagents, Skills, Hooks | geplant |
| | 05 Evals und Sicherheit | Error Analysis, Golden Sets, kalibrierter Judge, Tracing, Injection-Abwehr, Sandboxing | geplant |
| | 06 Der erste Kunde | Ein FDE-Engagement von Discovery bis Deploy, in 8 Ladder-Schritten | geplant |
| **II · Das eigene Modell** | 07 Werkbank | Autograd, Backprop, Tensoren, FLOPs- und Speicherrechnung, Zahlenformate | geplant |
| | 08 Daten und Tokenizer | Crawl zu Text, Qualitätsfilter, MinHash-Dedup, Mixing, synthetisches Rephrasing, BPE | geplant |
| | 09 Der Transformer | GPT from scratch mit RoPE, RMSNorm, SwiGLU, KV-Cache und Sampling | geplant |
| | 10 Pretraining wie ein Lab | Muon, WSD, Stabilität, eigene Scaling Laws, Datenablationen, Mid-Training | geplant |
| | 11 Eval-Infrastruktur | Eval-Harness, Konfidenzintervalle, Contamination, eigene Capability-Eval | geplant |
| | 12 Post-Training | SFT, LoRA, Reward Model, DPO, GRPO mit Verifiern, kleines RL-System, Distillation | geplant |
| | 13 Alignment und Safety | Model Spec, Constitutional AI, Red Teaming, Refusal-Evals, Interpretability | geplant |
| **III · Skalieren und betreiben** | 14 GPUs und Kernels | GPU-Modell im Kopf, Roofline, Triton, FlashAttention, Profiling, TPUs | geplant |
| | 15 Verteiltes Training | Collectives, DDP, ZeRO/FSDP, Tensor- und Pipeline-Parallelismus, Checkpoints | geplant |
| | 16 Architektur-Upgrades | GQA, MLA, MoE, hybride Attention, Multi-Token-Prediction, Vision-Encoder | geplant |
| | 17 Inference und Serving | Prefill/Decode, Quantisierung bis FP4, Speculative Decoding, Batching, Prefix-Caching | geplant |
| | 18 Plattform auf GKE | Kind, GKE per Terraform, vLLM hinter Inference Gateway, Autoscaling, SLOs, Chaos | geplant |
| | 19 Lab-Betrieb und System Design | Back-of-the-Envelope, ChatGPT end-to-end, Trainings- und RL-Plattform, SRE | geplant |
| | 20 Finale: Self-Improvement | Verifier als Decke, GEPA, Harness-Evolution, Autoresearch, Reward-Hacking-Audit | geplant |

Staffel 1 ist Akt I. Ein Kapitel ist fertig, wenn seine Boss-Quest in CI grün ist und alle Shorts veröffentlicht sind; erst dann beginnt das nächste. Was kein eigenes Video bekommt, steht in [ATLAS.md](ATLAS.md).

## Aufbau des Repos

```text
src/lab/              das Rückgrat, wächst Kapitel für Kapitel (bisher: core, clients)
tests/                Tests für das Rückgrat
akt-N-.../NN-slug/    ein Kapitel: README.md, lessons/, quest/
data/fixtures/        aufgezeichnete API-Antworten (Kassetten) für den Sample-Modus
docs/                 Lektionsformat, Video-Workflow, State of the Art, GCP und Kosten
templates/            Vorlagen für neue Lektionen, Kapitel, Quests, Design-Docs
scripts/              Notebooks ausführen, Lektionen prüfen, Kassetten aufnehmen
.claude/              Repo-Harness für Claude Code: Skills new-lesson und check-lesson, ein Hook
```

**Medium an der Endung:** `.ipynb` ist eine Konzept-Short mit Formeln und Plots, `.excalidraw` ein Whiteboard, `.py` ein Programm oder eine Build-Session. Notebooks importieren aus `lab` und enthalten kaum Logik. Das Format steht in [docs/lesson-format.md](docs/lesson-format.md).

**Branches:** `main` hält den Endstand. Jede Build-Session hat einen Branch `stage/NN-slug`, der vom Stand des vorigen Kapitels startet; ein Commit pro Schritt im Video.

**Größen:** Jedes Experiment hat drei Konfigurationen: `tiny` (CPU, unter 2 Minuten, CI), `small` (eine L4) und `full` (Multi-GPU auf GCP), gewählt über `LAB_SIZE`.

## Weitere Routen

Das Abenteuer ist die erste Route. Weitere Routen (Probabilistic ML, Probabilistic Numerics, Deep Learning) kommen als eigene Ordner `route-<name>/` an die Wurzel, mit demselben Lektionsformat. Gemeinsamer Code landet in `src/lab`, routenspezifischer in einem eigenen Unterpaket `src/lab/<route>/`.

## Lizenz

Code unter [MIT](LICENSE), Lehrinhalte unter [CC BY 4.0](LICENSE-CONTENT).
