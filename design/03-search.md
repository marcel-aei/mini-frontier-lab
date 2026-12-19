# Design Doc 03 · Search over the Customer's Documents

**Chapter:** [03 Search](../act-1-rented-intelligence/03-search/) · **As of:** 2026-12-18 · **Customer:** the assistant does not know the company's manuals, bulletins, policies and tickets; which search makes them usable, and how do we know it finds the right section?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. Prices are those of `lab.core.cost` (`AS_OF` 2026-12-09).

Measurements from the cassettes recorded on 2026-12-09, the answers without an index on 2026-12-18 (OpenAI `text-embedding-3-small`, Gemini `gemini-embedding-001`; both were asked for 256 dimensions, OpenAI returned 256 and Gemini all 3,072, and cut to 256 Gemini finds 130 instead of 135 of 220 on plain chunks, inside the interval, exercise 03.3; contexts and reranking by `claude-haiku-5-5`). BM25 and the two-tower model run locally.

## 1. Problem and requirements

- **Functional:** find the section that answers a support question among 107 documents (446 sections): error codes, symptoms in the user's words, questions about one product's section, policy questions in any wording, service bulletins. Answer questions that need two lookups ("the unit that reports E-417"). Serve the search to any assistant, not only the lab's own.
- **Non-functional:** recall@10 of at least 85 percent on a test set with ground truth; indexing cost paid once per document change, not per question; a search that runs without a model call when needed.
- **Out of scope:** millions of chunks and approximate nearest-neighbour indexes (interview exercise and atlas), access control per document, other languages.

## 2. Back of the envelope

All rows are calculations.

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Index size, this customer | 446 chunks, 256 dimensions, float32 | 446 x 256 x 4 bytes | 0.46 MB: brute force is enough |
| Index size, a large customer | 10 million chunks, 1,536 dimensions, float32 | 10^7 x 1,536 x 4 bytes | 61 GB; 2.6 GB at 256 dimensions in int8 |
| Embedding the corpus, large customer | 300 tokens per chunk, 0.02 USD per million tokens | 3 x 10^9 tokens | 60 USD, once |
| Contexts for long manuals | 30 manuals of 20,000 tokens, 60 sections, claude-haiku-5-5 | exercise 03.4 | 3.72 USD without caching, 0.55 USD with the manual as cached prefix |
| The whole corpus in the prompt | 107 documents, 76,000 characters, about 4 characters per token | 76,000 / 4 | about 19,000 tokens: fits in the context windows of the three default models; lesson 04.3 measures the cost of everything in the prompt |
| Rerank per question | 20 candidates of about 80 tokens | about 1,700 input tokens per call | about 1,000 times the cost of embedding the question |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| BM25 | rare shared words | none | misses users' own words |
| Embeddings (API) | cosine of question and chunk vectors | cents per corpus | misses identifiers; misses sections that do not name their subject |
| Own two-tower model | trained on the customer's question templates | CPU minutes | learns what it saw, not language |
| Hybrid (RRF) | fuse lexical and dense rankings by rank | none beyond both | a chunk in both lists in the middle beats one that one list ranks first |
| Title in every chunk | document title in front of the section | none | useless when the title is a number |
| Model-written context | a model situates each section in its document | one call per chunk at indexing | cost grows with document length; caching fixes most of it |
| Reranker | a model reorders the top 20 | one call per question | latency, cost; cannot find what retrieval missed |
| Search as a tool | the model searches as often as it needs | a request per search | loops; more tokens per question |
| No index: grep and read | the model greps the documents and reads whole ones, like a coding agent on a repository | a request per call, whole documents in the context | finds only what the model spells the way the documents do |

## 4. Decision

Embeddings over chunks with a model-written context, with Gemini's model and without fusion; served as a tool over MCP, so that the assistant can search more than once. A reranker only where the reader needs the answer in the first places. BM25 stays as the search that runs without a model call, for the offline server and as a fallback when the embedding API is down. The deciding arguments, from the measurement below: context is the only step that fixes sections that do not name their product (and symptoms turned out to be such sections); Gemini's embeddings with context found all 220 answering chunks; fusing BM25 into them found fewer, 209 (95 percent, 91 to 97, intervals separated), because Gemini already finds every error code; and search as a tool is the only way to answer questions that need two lookups.

The hybrid of BM25 and OpenAI's embeddings was the planned design. Measured against its own parts it never lost (202 against 194 and 172 with contexts); it lost to a better embedding model, and fusion did not help that model. The decision changed, and the measured pipeline stays in the chapter as it is. Gemini was not chosen in advance on these questions; before the customer's own questions confirm it, it is a hypothesis with strong support, not a proven choice. Without a model call at query time, the MCP server uses BM25 and the two-tower model over the recorded contexts; that search returns the answering chunk among its five results for 64% (140/220, 57-70%) of the questions, against 75% (164/220, 68-80%) for BM25 alone and 98% (215/220, 95-99%) for Gemini with contexts (calculated locally from the rankings of lesson 03.5), a difference to BM25 alone that the overlapping intervals do not show, so the server keeps its search and its recordings; the accuracies of lesson 03.7 are those of the weaker search, except for its arm `best`, which gives the same tool the chosen pipeline.

```mermaid
flowchart LR
    docs[("documents")] --> ctx["context per chunk<br/>(indexing, once)"]
    ctx --> dense["Gemini embeddings"]
    ctx --> bm25["BM25<br/>fallback without a model call"]
    q["question"] --> dense
    q -.-> bm25
    dense --> tool["search_documents<br/>MCP server"]
    bm25 -.-> tool
    tool --> rerank["reranker (optional)"]
    rerank --> model["assistant"]
```

## 5. Measurement

Recall@10 on 220 test questions of the customer with seed 0 (lesson 03.5, checkpoint 03). Per kind: found of n. Dense means OpenAI's embeddings in the hybrid rows.

| Technique | recall@10 | code | symptom | scoped | paraphrase | bulletin |
|---|---|---|---|---|---|---|
| BM25 | 42% (92/220, 35-48%) | 50/50 | 0/50 | 11/50 | 26/50 | 5/20 |
| two-tower (trained) | 28% (61/220, 22-34%) | 27/50 | 0/50 | 21/50 | 2/50 | 11/20 |
| OpenAI embeddings | 50% (111/220, 44-57%) | 36/50 | 12/50 | 14/50 | 46/50 | 3/20 |
| Gemini embeddings | 61% (135/220, 55-68%) | 50/50 | 20/50 | 15/50 | 50/50 | 0/20 |
| hybrid | 53% (116/220, 46-59%) | 48/50 | 4/50 | 14/50 | 45/50 | 5/20 |
| hybrid + title | 80% (175/220, 74-84%) | 33/50 | 44/50 | 50/50 | 44/50 | 4/20 |
| hybrid + context | 92% (202/220, 87-95%) | 48/50 | 42/50 | 50/50 | 42/50 | 20/20 |
| hybrid + context + rerank | 94% (207/220, 90-97%) | 50/50 | 42/50 | 50/50 | 45/50 | 20/20 |
| BM25 + Gemini (RRF) | 53% (117/220, 47-60%) | 50/50 | 5/50 | 14/50 | 43/50 | 5/20 |
| BM25 + Gemini (RRF) + title | 89% (196/220, 84-93%) | 50/50 | 50/50 | 50/50 | 44/50 | 2/20 |
| BM25 + Gemini (RRF) + context | 95% (209/220, 91-97%) | 50/50 | 45/50 | 50/50 | 44/50 | 20/20 |
| Gemini embeddings + context | 100% (220/220, 98-100%) | | | | | |
| OpenAI embeddings + context | 88% (194/220, 83-92%) | | | | | |
| BM25 + context | 78% (172/220, 72-83%) | | | | | |

| Measurement | n | Result | Source |
|---|---|---|---|
| Two-tower on titled chunks, untrained against trained | 220 | 30% (66/220, 24-36%) against 55% (121/220, 48-61%) | lesson 03.2 |
| Two-tower, random batches against hard negatives | 220 x 5 seeds | no measurable effect on the total (mean 115 against 110 found, the winner changes with the seed); codes 110 against 63 of 250, symptoms 136 against 171 of 250 | exercise 03.2 |
| RRF constant on titled chunks, k = 10 against k = 60 | 220 | 88% (194/220, 83-92%) against 80% (175/220, 74-84%); codes 50 against 33 of 50 | exercise 03.5 |
| Reranking, recall@1 before and after | 220 | 62% (136/220, 55-68%) against 83% (183/220, 78-88%) | lesson 03.6 |
| Two-hop questions, one search against search as a tool | 20 per provider | 0% (0/20, 0-16%) for all three against 95%, 90%, 90% (19 or 18 of 20) | lesson 03.7 |
| Single-hop questions, one search against search as a tool | 20 per provider | 60 to 65% against 75% (15/20, 53-89%), inside the intervals | lesson 03.7 |
| Search as a tool against grep and read without an index, single-hop | 20 per provider, pooled 60 | 75% (45/60, 63-84%) against 85% (51/60, 74-92%), inside the intervals; error codes 7/12 (32-81%) against 12/12 (76-100%), inside the intervals | lesson 03.8 |
| Search as a tool against grep and read without an index, two-hop | 20 per provider, pooled 60 | 92% (55/60, 82-96%) against 90% (54/60, 80-95%); Gemini's six misses with grep all hit the step limit | lesson 03.8 |
| Search as a tool over the chosen pipeline (Gemini with context) against grep and read | 20 + 20 per provider, pooled 60 + 60 | single-hop 88% (53/60, 78-94%) against 85% (51/60, 74-92%); two-hop 100% (60/60, 94-100%) against 90% (54/60, 80-95%); intervals overlap; answering section returned for 40/40 per provider; 1.6 to 2.0 against 2.6 to 3.8 lookups | lesson 03.8 |

What would change the decision: Gemini with context below a hybrid on the customer's own questions, or identifiers that it misses and BM25 finds, for example error codes typed as `E417` or `error 417`, which the test set does not contain (interview question of lesson 03.1).

## 6. Cost and operations

Indexing, once per document change: contexts for 446 chunks 4.4 ct with claude-haiku-5-5 (0.01 ct per chunk, 0.9 s per call); chunk embeddings 0.03 ct (OpenAI) and 0.27 ct (Gemini). Per question: embedding the question about 0.00003 ct (OpenAI) and 0.0001 ct (Gemini); a rerank call 0.045 ct and 2.2 s; an answer with one search 0.007 to 0.021 ct, with the tool 0.028 to 0.10 ct, because every search resends the conversation, with the tool over the chosen pipeline 0.02 to 0.07 ct, with grep and reading 0.03 to 0.17 ct, because whole documents enter the conversation (lesson 03.8, providers' default models).

Failure modes: a document changes and its contexts and vectors are stale (re-index the document, keep the old version searchable until the new one is ready); the embedding model is replaced (every vector must be recomputed, vectors of two models are not comparable); a tool loop that never answers (step limit, results that say what was searched).

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| One dense retriever, BM25 as fallback | RRF of both | fused with Gemini, RRF with k = 60 found fewer chunks than Gemini alone in every version of the chunks; fused with OpenAI it helped; exercise 03.5 shows how k moves the kinds |
| Contexts written at indexing time | query rewriting (HyDE, multi-query) | paid once per chunk, not per question |
| 256 dimensions | the full size of each model | brute force over 446 chunks is instant either way; at scale, size decides |
| An index behind a search tool | no index, grep and read | on these 107 documents grep matched both search tools within the intervals, so it is a defensible start for a customer of this size; the chosen index needed fewer lookups and cost less per question (0.02 to 0.07 ct against 0.03 to 0.17 ct), and it is the one that scales and bridges users' own words |
| Own MCP server | the provider's hosted file search | the customer's documents stay where the customer runs the server |

Open: identifiers in the users' own spellings, which the test set does not cover; an eval of whole answers rather than retrieval, for which chapter 05 builds the judge but does not yet apply it to search.
