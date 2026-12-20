# Checkpoint 03 · Search

**Goal:** on 220 questions with ground truth, the pipeline of the design doc (Gemini embeddings over chunks with context) finds the answering chunk in the top 10 for at least 85 percent of the questions, more than BM25 beyond both intervals, and fusing BM25 into it does not find more; every technique earns its place on the kind of question it is for; and search as a tool answers questions that need two lookups.

| Check | Measurement | Ground truth |
|---|---|---|
| Chosen pipeline | recall@10 of Gemini embeddings over chunks with context, at least 85 percent, lower end of its interval above the upper end of BM25's | the seeded customer in `lab.customer` |
| Fusion | BM25 fused into the chosen pipeline with RRF finds no more answering chunks than the pipeline alone | the same customer |
| Lexical search | BM25 finds at least 90 percent of the error-code questions | the same customer |
| Embeddings | OpenAI and Gemini embeddings each beat BM25 by at least 15 points on paraphrased policy questions | the same customer |
| Context | context lifts the hybrid search by at least 30 points on scoped and bulletin questions | the same customer |
| Training | the trained two-tower model beats the untrained one by at least 15 points on titled chunks | the same customer, other companies for training |
| Reranking | the reranker only reorders its 20 candidates | the hybrid ranking |
| Search as a tool | on two-hop questions, three providers pooled, the tool beats one search by at least 15 points | the product behind each error code |
| MCP | the server answers `server/discover`, lists its tool and finds an error code over stdio | the protocol revision 2026-07-28 |
| Hygiene | ground truth consistent and seeded, every scenario recorded, no keys in cassettes | regex scan |

```bash
make checkpoint CHAPTER=03
```

## What is really being checked

The questions come in five kinds, 50 each and 20 about service bulletins, because each technique fails on a different kind: error codes (one rare token), symptoms in the user's words, questions about one product's section that does not name the product, policy questions in a wording that the two-tower model never saw in training, and bulletins whose title is only a number. The average over all questions hides these differences, so the checkpoint checks each technique on the kind it is meant for.

The two-tower model trains on four other companies of the same generator, with a different wording of every question. It cannot memorize the test questions, and it cannot learn the test company's products.

The thresholds are below the recorded values with room for the intervals, and the checks of a single technique compare shares, not exact counts. A new recording with other model versions should pass; if it does not, the result is the finding, not the threshold.

## Reference solution

The checkpoint tests the code in `src/lab/customer` and `src/lab/search`, which is the reference solution. In the build session (`stage/03-search`) the same code is written step by step; at the end of it the checkpoint turns green.

## With your own API keys

These tasks cost cents and have no automated solution, because the result depends on what the real models return.

1. Record the chapter again with the workflow *Record fixtures* (chapter 03) and run `make checkpoint CHAPTER=03`. Do the gaps between the techniques stay where they were?
2. Replace the 256 dimensions of `lab.clients.embeddings.DIMENSIONS` with the full size of OpenAI's model (Gemini's vectors already came back at full size) and record only the `embed-*` cassettes. Does recall@10 change beyond the intervals?
