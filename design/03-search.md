# Design Doc 03 · Search over the Customer's Documents

**Chapter:** [03 Search](../act-1-rented-intelligence/03-search/) · **As of:** 2026-12-09 · **Customer:** the assistant does not know the company's manuals, bulletins, policies and tickets; which search makes them usable, and how do we know it finds the right section?

Written in the format of a system design round: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. Prices are those of `lab.core.cost` (`AS_OF` 2026-12-09).

> **Status:** the rows marked *synthetic* come from synthetic cassettes and are replaced by the recorded ones. BM25 and the two-tower model run locally; their numbers are final.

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
| Contexts for long manuals | 30 manuals of 20,000 tokens, 60 sections, claude-haiku-5-5 | exercise 03.3 | 3.72 USD without caching, 0.55 USD with the manual as cached prefix |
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

## 4. Decision

Hybrid search (BM25 and embeddings, fused with RRF) over chunks with a model-written context, reranked when the reader needs the answer in the first places; served as a tool over MCP, so that the assistant can search more than once. The deciding argument: no single retriever covers all five kinds of question, and context is the only step that fixes sections that do not name their product. Without a model call at query time, the MCP server uses BM25 and the two-tower model over the recorded contexts.

```mermaid
flowchart LR
    docs[("documents")] --> ctx["context per chunk<br/>(indexing, once)"]
    ctx --> bm25["BM25"]
    ctx --> dense["embeddings"]
    q["question"] --> bm25
    q --> dense
    bm25 --> fuse["RRF"] 
    dense --> fuse
    fuse --> rerank["reranker (optional)"]
    rerank --> tool["search_documents<br/>MCP server"]
    tool --> model["assistant"]
```

## 5. Measurement

Recall@10 on 220 test questions of the customer with seed 0 (lesson 03.4, checkpoint 03). Per kind: found of n.

| Technique | recall@10 | code | symptom | scoped | paraphrase | bulletin | Source |
|---|---|---|---|---|---|---|---|
| BM25 | 42% (92/220, 35-48%) | 50/50 | 0/50 | 11/50 | 26/50 | 5/20 | measured |
| two-tower (trained) | 28% (61/220, 22-34%) | 27/50 | 0/50 | 21/50 | 2/50 | 11/20 | measured |
| OpenAI embeddings | 70% (153/220, 63-75%) | 34/50 | 42/50 | 14/50 | 50/50 | 13/20 | synthetic |
| Gemini embeddings | 67% (147/220, 60-73%) | 40/50 | 42/50 | 10/50 | 50/50 | 5/20 | synthetic |
| hybrid | 54% (118/220, 47-60%) | 41/50 | 12/50 | 16/50 | 41/50 | 8/20 | synthetic |
| hybrid + title | 87% (192/220, 82-91%) | 40/50 | 50/50 | 50/50 | 43/50 | 9/20 | synthetic |
| hybrid + context | 96% (211/220, 92-98%) | 49/50 | 50/50 | 50/50 | 42/50 | 20/20 | synthetic |
| hybrid + context + rerank | 99% (217/220, 96-100%) | 48/50 | 50/50 | 50/50 | 49/50 | 20/20 | synthetic |

| Measurement | n | Result | Source |
|---|---|---|---|
| Two-tower on titled chunks, untrained against trained | 220 | 30% (66/220, 24-36%) against 55% (121/220, 48-61%) | lesson 03.2, measured |
| Two-tower, random batches against hard negatives | 220 x 5 seeds | no measurable effect on the total (mean 115 against 110 found, the winner changes with the seed); codes 110 against 63 of 250, symptoms 136 against 171 of 250 | exercise 03.2, measured |
| Reranking, recall@1 before and after | 220 | 76% (168/220, 70-81%) against 84% (185/220, 79-88%) | lesson 03.4, synthetic |
| Two-hop questions, one search against search as a tool | 20 per provider | 15% (3/20, 5-36%) against 70% (14/20, 48-85%), each provider | lesson 03.5, synthetic |
| Single-hop questions, one search against search as a tool | 20 per provider | 65% (13/20, 43-82%) for both | lesson 03.5, synthetic |

What would change the decision: a hybrid with context not clearly above the best single retriever with context, or a tool that does not beat one search on two-hop questions beyond the intervals.

## 6. Cost and operations

Indexing, once per document change (synthetic until recorded): contexts for 446 chunks 2.7 ct with claude-haiku-5-5; chunk embeddings 0.06 ct (OpenAI) and 0.44 ct (Gemini). Per question: embedding the question costs nothing measurable; a rerank call about 0.015 ct; an answer with one search about 0.005 ct (claude-haiku-5-5), with the tool about four times as much, because every search resends the conversation.

Failure modes: a document changes and its contexts and vectors are stale (re-index the document, keep the old version searchable until the new one is ready); the embedding model is replaced (every vector must be recomputed, vectors of two models are not comparable); a tool loop that never answers (step limit, results that say what was searched).

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| RRF with k = 60 | a learned or weighted fusion | needs no calibration; exercise 03.4 shows how k moves the kinds |
| Contexts written at indexing time | query rewriting (HyDE, multi-query) | paid once per chunk, not per question |
| 256 dimensions | the full size of each model | brute force over 446 chunks is instant either way; at scale, size decides |
| Own MCP server | the provider's hosted file search | the customer's documents stay where the customer runs the server |

Open: the customer's own embedding model (chapter 10 trains on the environment of chapter 05); an eval of whole answers rather than retrieval (chapter 05).
