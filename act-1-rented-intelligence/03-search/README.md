# Chapter 03 · Search

**Act I · Rented Intelligence** · 9 lessons, 1 build session, 10 exercises, 1 checkpoint · branch `stage/03-search`

## The customer's problem

The assistant does not know the documents. The customer, a manufacturer of heat pumps and boilers, has installation manuals for thirty products, service bulletins, policies, written workflows and years of resolved support tickets. Its support staff ask the assistant what an error code means, why a unit switches off, how long the warranty of a given model runs. A model that has never read these documents answers from its general knowledge, or guesses. The customer's question is which search makes the documents usable, and how to know that it finds the right section before the assistant is put in front of its own customers.

From this chapter on the customer exists as a program: `lab.customer.make_customer(seed)` writes a company with products, documents, support chats, workflows and the ground truth for every question. Chapter 02's conversation generator supplies the chats.

## The problem

A search system is judged by one number that the customer never sees: whether the section that answers a question is among the results the model reads. Lexical search finds identifiers and fails on users' own words. Embeddings find meaning and fail on identifiers. Both fail on a section that does not say what it is about, such as the "Warranty" section of one of thirty manuals. And some questions cannot be answered with one search at all: "the unit that reports E-417" names no product. Each fix costs something, at indexing time or per question, and each has to be measured against ground truth rather than judged by looking at a few results.

## What the lab can do afterwards

Search the customer's documents with BM25, a two-tower model trained in NumPy, and the embedding models of OpenAI and Gemini; add document context to every chunk; fuse and rerank; give the search to a model as a tool, over the lab's search and over the chosen pipeline, and measure both against an agent that has no index at all, only grep and reading; and serve it as an MCP server that any MCP host can use. Every technique is measured as recall@10 with its interval on 220 questions with ground truth.

```mermaid
flowchart LR
    gen["make_customer(seed)"] --> docs[("documents<br/>+ ground truth")]
    docs --> chunks["chunks"]
    chunks -- "title or model-written context" --> ctx["contextual chunks"]
    ctx --> bm25["BM25"]
    ctx --> dense["embeddings<br/>two-tower · OpenAI · Gemini"]
    bm25 --> fuse["RRF"]
    dense --> fuse
    fuse --> rerank["listwise reranker"]
    rerank --> eval["recall@10 with interval"]
    fuse --> tool["search_documents tool"]
    dense -- "chosen: Gemini + context" --> tool
    docs -- "no index" --> files["grep_documents, read_document"]
    files --> loop
    tool --> mcp["MCP server<br/>stdio, 2026-07-28"]
    tool --> loop["tool loop<br/>Claude · GPT · Gemini"]
```

## Lessons

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 03.1 | [Lexical Search and Its Blind Spots](lessons/01-lexical-search-bm25.ipynb) | Where does search by words fail on the customer's documents? | BM25 finds 42 percent in the top ten: every error code (50 of 50), no symptom (0 of 50) |
| 03.2 | [Contrastive Training](lessons/02-contrastive-training.ipynb) | What does a two-tower model trained on 2,108 pairs learn? | The customer's templates and entities (recall from 30 to 55 percent), not language: 3 of 50 reworded questions |
| 03.3 | [Embedding Models](lessons/03-embedding-models.ipynb) | Do the providers' embedding models find what BM25 cannot? | Reworded questions, yes (46 and 50 of 50 against 26); most symptoms, no, because the chunk does not name its product |
| 03.4 | [Contextual Retrieval](lessons/04-contextual-retrieval.ipynb) | What does the document's context in every chunk buy? | The title lifts scoped questions from 21-46 to 71-86 percent; a context written by a model finds 69 or 70 of 70 for every retriever |
| 03.5 | [Hybrid Search](lessons/05-hybrid-search.ipynb) | When does fusing BM25 with embeddings beat its better part? | It depends on the partner: with OpenAI's embeddings it never loses, with Gemini's it always does |
| 03.6 | [Reranking](lessons/06-reranking.ipynb) | What does a reranker move to the first place, and at what cost? | recall@1 from 62 to 83 percent, recall@10 hardly; 0.045 ct and 2.2 seconds per search |
| 03.7 | [Search as a Tool](lessons/07-search-as-a-tool.ipynb) | Does a model that searches as often as it needs answer questions that take two lookups? | 18 or 19 of 20 against 0 of 20 with one search, at three to five times the cost |
| 03.8 | [Search Without an Index](lessons/08-search-without-an-index.ipynb) | Does an agent with grep and reading need an index? | Not at this size: as many answers within the intervals, every error code found, at about twice the cost per question |
| 03.9 | [The Search as an MCP Server](lessons/09-mcp-search-server.py) (program) | How does the search become a tool for any MCP host? | JSON-RPC over stdio from scratch, stateless, used by the tool loop and by Claude Code |
| 03.10 | [Build: Search](lessons/10-build-search.py) | How are the customer and the search built? | `lab.customer` and `lab.search` in seven commits, accepted against the recorded scenarios |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 03.1 | Sweep the BM25 parameters on plain and titled chunks | [`ex01_bm25_parameters.py`](solutions/ex01_bm25_parameters.py) |
| 03.2 | Train the two-tower model with hard negatives | [`ex02_hard_negatives.py`](solutions/ex02_hard_negatives.py) |
| 03.3 | How many dimensions each embedding model needs | [`ex03_dimensions.py`](solutions/ex03_dimensions.py) |
| 03.4 | The cost of model-written contexts for long manuals, with and without prompt caching | [`ex04_context_cost.py`](solutions/ex04_context_cost.py) |
| 03.5 | The constant of reciprocal rank fusion and a weighted fusion | [`ex05_fusion_weights.py`](solutions/ex05_fusion_weights.py) |
| 03.6 | Mean reciprocal rank before and after reranking, per kind of question | [`ex06_rerank_mrr.py`](solutions/ex06_rerank_mrr.py) |
| 03.7 | A router: one search first, the tool only when the answer is unknown | [`ex07_fallback_router.py`](solutions/ex07_fallback_router.py) |
| 03.8 | Where grep spends its lookups, and runs that hit the limit | [`ex08_grep_lookups.py`](solutions/ex08_grep_lookups.py) |
| 03.9 | A second tool on the MCP server: fetch a whole document | [`ex09_second_tool.py`](solutions/ex09_second_tool.py) |
| 03.10 | Index a new kind of document, a page of frequently asked questions | [`ex10_new_document.py`](solutions/ex10_new_document.py) |

```bash
make exercises CHAPTER=03
```

## Interview exercise (without AI)

A customer has 10 million chunks of about 300 tokens. How much memory does the vector index take with 1,536 dimensions in float32 and with 256 dimensions in int8, and how long does a brute-force query take at a memory bandwidth of 50 GB/s? What does embedding the corpus cost at 0.02 USD per million tokens? BM25 returns A, B, C, D and the embedding search C, A, E, B: which three come first after reciprocal rank fusion with k = 60? And on 50 test questions the answering chunk is found 46 times: what is the 95 percent interval, and can the team claim a recall above 85 percent? Reference solution for comparing afterwards: [`interview_retrieval_sizing.py`](solutions/interview_retrieval_sizing.py).

## The next question

With the search the assistant can tell the support team what the return policy says. The team still does the work: it looks up the ticket, checks the delivery date against the return window, issues the return authorization or refuses it, books the technician, escalates the ticket that has been open too long. Can an agent do this work in the customer's systems, and how does the lab know before it is let loose that it does the right thing on every ticket, not on most of them? Chapter 04 builds the agent and the first verifier on the state it leaves behind.

## Design doc

[design/03-search.md](../../design/03-search.md): the search behind the customer's assistant, which techniques it uses and which it leaves out, with the numbers measured in this chapter.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): an ablation on 220 questions with ground truth, recall@10 per technique with its interval; the pipeline chosen in the design doc finds at least 85 percent and beats BM25 beyond the intervals, fusing BM25 into it finds no more, and search as a tool answers two-hop questions that one search cannot.

```bash
make checkpoint CHAPTER=03
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/customer/company.py` | `make_customer`: products, manuals, bulletins, policies, workflows, tickets, chats, questions with ground truth |
| `src/lab/customer/texts.py` | the text material of the generator: faults, policies, question templates (train and test wording) |
| `src/lab/clients/embeddings.py` | OpenAI and Gemini embeddings over raw HTTP, 256 dimensions requested |
| `src/lab/clients/recorder.py` | long float lists packed as float32 base64 in cassettes |
| `src/lab/search/bm25.py`, `text.py` | tokenizer that keeps codes whole, BM25 |
| `src/lab/search/twotower.py` | two-tower model with InfoNCE, gradients by hand, Adam |
| `src/lab/search/dense.py`, `fusion.py`, `metrics.py` | cosine search, reciprocal rank fusion, recall@k by kind |
| `src/lab/search/contextual.py`, `rerank.py` | model-written chunk contexts, listwise reranker |
| `src/lab/search/tool.py` | `Searcher` and `EmbeddingSearcher`, the `search_documents` tool, answers with one search and with the tool |
| `src/lab/search/files.py` | no index: `grep_documents` and `read_document` over the documents |
| `src/lab/search/mcp.py`, `server.py` | MCP server and client over stdio; `python -m lab.search.server` |
| `src/lab/search/examples.py` | the recorded scenarios of the chapter and the ablation |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Anthropic: Contextual Retrieval (2024)](https://www.anthropic.com/news/contextual-retrieval): the idea of lesson 03.4, with contextual BM25 and reranking
- [Robertson and Zaragoza: The Probabilistic Relevance Framework: BM25 and Beyond (2009)](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
- [Cormack, Clarke and Büttcher: Reciprocal Rank Fusion (2009)](https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf)
- [van den Oord et al.: InfoNCE (2018)](https://arxiv.org/abs/1807.03748) and [Karpukhin et al.: Dense Passage Retrieval (2020)](https://arxiv.org/abs/2004.04906): the contrastive objective and the two-tower retriever
- [Kusupati et al.: Matryoshka Representation Learning (2022)](https://arxiv.org/abs/2205.13147): why an embedding can be cut to 256 dimensions
- [Khattab and Zaharia: ColBERT (2020)](https://arxiv.org/abs/2004.12832): late interaction, between a two-tower model and a cross-encoder
- [Sun et al.: RankGPT (2023)](https://arxiv.org/abs/2304.09542): listwise reranking with a language model
- Approximate nearest neighbours, needed from millions of chunks on: [HNSW (Malkov and Yashunin, 2016)](https://arxiv.org/abs/1603.09320), [The Faiss library (2024)](https://arxiv.org/abs/2401.08281); quantization of vectors to int8 or binary
- Variants of retrieval-augmented generation, not measured here: [HyDE (Gao et al., 2022)](https://arxiv.org/abs/2212.10496), [RAPTOR (Sarthi et al., 2024)](https://arxiv.org/abs/2401.18059), [Corrective RAG (Yan et al., 2024)](https://arxiv.org/abs/2401.15884), multi-query retrieval and [RAG-Fusion (Rackauckas, 2024)](https://arxiv.org/abs/2402.03367)
- [MTEB leaderboard](https://huggingface.co/spaces/mteb/leaderboard): embedding models compared on public tasks, not on your customer's
- [Model Context Protocol, revision 2026-07-28](https://modelcontextprotocol.io/specification/2026-07-28): the protocol of lesson 03.9
- [OpenAI: Embeddings](https://developers.openai.com/api/docs/guides/embeddings) and [Gemini API: Embeddings](https://ai.google.dev/api/embeddings)

## A note on the cassettes

The cassettes in `data/fixtures/03` store a SHA-256 digest of each request body, and embedding vectors as float32 in base64 instead of long lists of numbers. The chunk contexts and chunk embeddings are part of the index: they are recorded once and always replayed, also with `EXTERNAL_MODE=live`, so that a live run only pays for the questions. Every cassette says in its `meta` whether it is synthetic or recorded, and the plot captions follow it. Real responses are recorded with the workflow *Record fixtures* (chapter 03), see [docs/api-keys.md](../../docs/api-keys.md); with `only` set to `synthetic` it records just the cassettes that are still synthetic.
