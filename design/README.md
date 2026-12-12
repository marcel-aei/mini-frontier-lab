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

The design docs of chapters 09 to 14 are written with their chapters.
