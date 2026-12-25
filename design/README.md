# Design docs

One design doc per chapter, written from the template [`templates/design-doc.md`](../templates/design-doc.md). Each one answers the customer's problem of its chapter as an engineering design doc: requirements, back-of-the-envelope numbers, options, a decision, and the measurement in the chapter that checks it. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so.

| Chapter | Design doc | Decision |
|---|---|---|
| 01 | [First Contact](01-first-contact.md) | Model choice and cost per request for the customer's first assistant |
| 02 | [The Chat App](02-the-chat-app.md) | Prompt layout for caching, and compaction for the token budget |
| 03 | [Search](03-search.md) | Embeddings over chunks with context, BM25 for identifiers, served as a tool over MCP |
| 04 | [The Agent](04-the-agent.md) | Designed tools, skills, a journal with idempotency keys; the agent proposes until the eval meets the customer's requirement |
| 05 | [Evals, Verifiers, Environments](05-evals-verifiers-environments.md) | A generated environment with a verifier on state and scope, a judge measured against it, and a sandbox as the boundary against prompt injection |
| 06 | [The First Customer](06-the-first-customer.md) | Signed workflows, a model chosen on the suite, a sequential test per workflow on fresh tickets, assist mode for the rest, a shadow pilot, a gateway that keeps personal data in the customer's systems and checks every write, and a deployment that starts in shadow |
| 07 | [Transformer and Arithmetic](07-transformer-and-arithmetic.md) | One L4 per replica in the EU with bf16 weights for serving, LoRA on an L4 or a full fine-tune on one 80 GB accelerator, with the memory forecasts the lab's own model confirmed |
| 08 | [Data](08-data.md) | FineWeb-Edu as delivered, the customer's documents deduplicated and its tickets redacted as a small domain share, installer batches never in pretraining, a tokenizer equal to rustbpe, and a contamination check before every run |
| 09 | [Pretraining](09-pretraining.md) | Muon, QK-norm and a warmup-stable-decay schedule, a dense main run sized by a GPU sweep, the mixture of experts as the first change to try at scale, and no pretraining for the customer: an open-weight model is post-trained instead |
| 10 | [Post-Training and RL](10-post-training-and-rl.md) | Distillation from verified frontier episodes with LoRA, then GRPO against the verifier with dynamic sampling, the reward audited against the verifier, and the reports checked against the state |
| 11 | [Preferences, Alignment and Interpretability](11-preferences-alignment-and-interpretability.md) | DPO with an NLL term from the customer's spec but no refusal run shipped yet, forbidden requests stopped at the gateway, and a calibrated router and judge with sensitive requests kept on the customer's systems |
| 12 | [Hardware and Parallelism](12-hardware-and-parallelism.md) | One H100 per run, the code brought to the roofline before more hardware, fp8 with a scale per tensor for the lab's own training, data parallelism with sharded states instead of splitting a model that fits, and checkpoints at the interval the preemption rate sets |
| 13 | [Serving from Scratch](13-serving-from-scratch.md) | The chat and the tickets stay on the API, the installer batches run at night on a GPU the customer controls: with every class priced one H100 pays only from 19 times the load, and it keeps the tickets' objective at no load; the own engine (continuous batching, paged and prefix cache, width buckets) and its simulator, checked against each other, are the reference for chapter 14 |
| 14 | [Inference Efficiency](14-inference-efficiency.md) | A production engine meets the tickets' objective with the same weights; the installer batches run at night on one L40S with bf16 once the model solves enough of them, FP8 allowed and INT4 not; chat and tickets stay on the API, now for the price alone, up to 93 times the load; no chunking, no separate GPUs for prompts and tokens |

The design docs of chapters 15 and 16 are written with their chapters.
