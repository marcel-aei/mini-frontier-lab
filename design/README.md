# Design docs

One design doc per chapter, written from the template [`templates/design-doc.md`](../templates/design-doc.md). Each one answers the customer's problem of its chapter in the format of a system design round: requirements, back-of-the-envelope numbers, options, a decision, and the measurement in the chapter that checks it. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so.

| Chapter | Design doc | Decision |
|---|---|---|
| 01 | [First Contact](01-first-contact.md) | Model choice and cost per request for the customer's first assistant |
| 02 | [The Chat App](02-the-chat-app.md) | Prompt layout for caching, and compaction for the token budget |
| 03 | [Search](03-search.md) | Embeddings over chunks with context, BM25 for identifiers, served as a tool over MCP |

The design docs of chapters 04 to 14 are written with their chapters.

System design cases that have no chapter of their own live in [`cases/`](cases/).
