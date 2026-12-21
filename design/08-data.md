# Design Doc 08 · The Data of the Lab's Own Model

**Chapter:** [08 Data](../act-2-a-model-of-our-own/08-data/) · **As of:** 2026-12-11 · **Customer:** what does the lab's model learn from, which of the customer's text may go into it, and how does the lab know its tests are not in the training data?

Written as an engineering design doc for the customer: requirements first, numbers before boxes, and a decision that a measurement can prove wrong. Every measured share carries its n and a 95 percent interval; every number that is a calculation says so. The measurements are the chapter's own: a recorded sample of 10,000 FineWeb pages with the scores of the FineWeb-Edu annotations (real web text), the customer's documents and installer batches from the generator (synthetic), and four training runs on a CPU (recorded 2026-12-11).

## 1. Problem and requirements

- **Functional:** a tokenizer for the model of chapter 09, trained on its data; a pipeline that turns web text and the customer's domain text into training data, with a quality filter, deduplication, redaction of personal data and a contamination check against every test of the course; a mixture of web and domain text; an answer to the data protection officer which of the customer's text may go in and whether it can come out again.
- **Non-functional:** every filter measured against a ground truth with an interval, not assumed; the tokenizer equal to a reference implementation; no test item of the course in the training data, with the check shown to find planted items; the installer batches' personal data never in pretraining.
- **Out of scope:** the size of the model and the number of tokens (chapter 09 fits a scaling law), post-training data (chapter 10), the tokenizer of the open-weight candidates (fixed: Qwen's, counted here).

## 2. Back of the envelope

| Quantity | Assumption | Calculation | Result |
|---|---|---|---|
| Tokens for a model of nanochat's size | 560 million parameters, 20 tokens per parameter | 560e6 x 20 | 11.2 billion tokens (calculation) |
| Kept text | 4.4 bytes per token (the lab's tokenizer at 16,384 tokens, measured on held-out web pages) | 11.2e9 x 4.4 | 49 GB (calculation) |
| Raw web text needed | the judge keeps 9 percent of FineWeb's pages (measured, 912 of 10,000, 9-10 percent); assume deduplication across crawls removes 30 percent of the rest | 11.2e9 / (0.09 x 0.7) | 178 billion raw tokens, about 0.8 TB of text (calculation) |
| FineWeb-Edu as delivered | already filtered and deduplicated per crawl, 1.3 trillion tokens | | a hundred times what the run needs: the pipeline of this chapter runs on the customer's text and as a check, not to rebuild FineWeb-Edu |
| Vocabulary cost at chapter 09's size | d 1,280, 20 layers, untied | 2 V d / (2 V d + 12 d^2 L) | 3 percent of parameters at 4,096 tokens, 30 percent at 65,536, 62 percent at 248,070 (calculation) |
| Evidence for a redaction claim | zero misses in n names | ln 0.05 / ln R | 299 names for 99 percent, 2,995 for 99.9 percent (calculation) |

## 3. Options

| Option | How it works | Expected cost | Risk |
|---|---|---|---|
| FineWeb-Edu as delivered, no domain text | the pretraining data of nanochat | none beyond download | the model never sees the customer's vocabulary; codes and product names cost many tokens |
| FineWeb-Edu plus the customer's documents, mixed | manuals, bulletins, policies, redacted tickets; a share of the batches | the domain text is small and repeats | memorization of repeated text; the customer's held-out documents overlap with the domain text by template |
| Our own filter over raw FineWeb | the distilled classifier of lesson 08.4 | a pass over 15 trillion tokens | the classifier keeps half wrong pages (F1 0.50); the reference is better (0.68) |
| Installer batches in pretraining, redacted | the gateway's detector of chapter 06, rules and named-entity model | none | names caught at 98 percent on the generator's names, 406 left in 3,000 batches; personal data in the weights |
| A tokenizer of 248,070 tokens like Qwen's | more merges | 62 percent of chapter 09's parameters in the vocabulary | 7 percent fewer tokens on web text for that price |

## 4. Decision

Web text: FineWeb-Edu as delivered, deduplicated and quality-filtered by its authors; the lab's distilled classifier is the check of what such a filter does, not a replacement. Domain text: manuals, bulletins, policies, workflow descriptions and support tickets, deduplicated with every MinHash candidate checked at a Jaccard similarity of 0.75 and digits kept as they are (the policies and workflows are the same text in every company; the tickets and manuals differ in their numbers, which are the facts), the tickets redacted, and every document containing an agent request or a question of the course's tests dropped (`lab.data.pipeline`); mixed at a small share (lesson 08.10 measures what shares from 5 to 50 percent do, on exactly this text; lesson 08.12 what repetition does to records in it). Installer batches: not in pretraining, at any recall. Tokenizer: byte-level BPE with the GPT-4 split pattern, trained by rustbpe on the run's data (equal to the lab's own trainer merge for merge), at the size chapter 09 chooses from the trade-off of lesson 08.2. The runs of this chapter use the lab's 4,096-token tokenizer of the web sample, the same for every share, so that only the mixture changes between them. Every test of the course is indexed before training; a run starts only with a clean check.

```mermaid
flowchart LR
    fwe["FineWeb-Edu<br/>filtered, deduplicated"] --> mix["mixture<br/>small domain share"]
    docs["manuals, bulletins, policies,<br/>workflows, tickets"] --> dd["MinHash<br/>candidates checked at 0.75"]
    dd --> red["redaction<br/>tickets"]
    red --> cc["contamination check<br/>agent requests, questions"]
    cc --> mix
    batches["installer batches"] -. "never" .-> x[" "]
    mix --> check["contamination check<br/>every test, 13-grams"]
    check --> tok["BPE tokenizer<br/>rustbpe"]
    tok --> run["chapter 09 run"]
```

The web text arrives filtered; the lab's own classifier and MinHash have shown on a sample what those steps do and that the sample has no copies left. The domain text goes through MinHash first, because its policies and workflows are the same text in every company. Tickets go through the detector, whose recall on formats is complete and on names is not, so tickets enter only the domain share and are the first thing to drop if the memorization measurement says so. The contamination check runs on the final mixture, against the documents, the agent suite and the questions of the customer.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Tokenizer against the reference | 3,840 merges | the lab's BPE and rustbpe produce the same merges on the 8,000 training pages; all 200 held-out pages decode to their text | lesson 08.1 |
| Bytes per token, lab 4,096 / lab 16,384 / Qwen 248,070 | 200 web pages, 107 documents, 64 agent requests, 20 batches | web 3.55 / 4.44 / 4.75; documents 2.92 / 3.74 / 3.91; agent requests 3.27 / 3.92 / 3.58; batches 1.84 / 2.22 / 2.24 | lessons 08.2, 08.3 |
| Quality: pages the judge keeps | 10,000 pages | 9 percent (912, 9-10) | lesson 08.4 |
| Quality: distilled classifier, kept class | 2,000 test pages, 196 kept by the judge | F1 0.50 (0.44-0.55), precision 47 percent (103/219, 41-54), recall 53 percent (103/196, 46-59); the reference 0.68 on 46,867 pages (0.83 averaged over both classes; the model card reports 82 percent without naming the classes, most likely this average) | lessons 08.4, 08.5 |
| Quality: the same predictions, F1 averaged over both classes | 2,000 test pages | lab 0.72 (kept class 0.50, rejected class 0.94); reference 0.83 against 0.68 on the kept class | exercise 08.4 |
| MinHash S-curve, predicted against measured | 14 similarities x 200 near copies | every point on the formula within its interval; at Jaccard 0.69: 108 of 200 flagged, formula 54 percent | lesson 08.6 |
| Copies in the web sample | 10,000 pages | no exact copies, no candidate pairs | lesson 08.6 |
| Copies in the domain text | 4,280 documents of 40 companies | candidates checked at Jaccard 0.75: 3,801 kept (89 percent, 88-90); policies 42 of 360, workflows 4 of 160, all manuals and tickets. Unchecked clusters as in FineWeb: 2,873 kept, but 54 percent of the 1,407 removed have a similarity below 0.5 to the kept one (manuals: median 0.36). With FineWeb's digits-to-0 normalization: 40 kept unchecked, 981 checked (tickets 338 of 1,600) | lesson 08.7 |
| Personal data per piece, the gateway's detector | 3,000 batches, 22,411 names, 18,000 of each other kind | email, phone, postcode, street, serial: 18,000 of 18,000 each with rules alone and with the model (by construction, for the generator's formats; 1 of 12 other formats caught, lesson 06.12); names 76% with rules (17,115/22,411, 76-77%), 98% with rules and model at threshold 0.3 (22,005/22,411, 98.0-98.4%), 406 names left | lesson 08.8 |
| Contamination check, 13-grams with the short-item rule | 391 test items planted in each of four forms; 10,000 clean pages | verbatim and fragments 391 of 391; numbers changed: documents and agent requests all, questions 111 of 220; reworded: documents 88/107, agent 20/64, questions 9/220; clean pages flagged 0 | lesson 08.9 |
| Held-out documents in the domain text | 107 documents | all share 13-grams with the domain text of 40 companies; mean coverage 0.53; policies and workflows completely | lesson 08.9 |
| Mixture: loss in bits per byte | 4 runs, 2,000 steps of 16 x 256 tokens, 3.34 M parameters, domain text after the pipeline (3,801 documents, 0.98 M tokens) | customer's documents 2.20 / 0.28 / 0.22 / 0.18 at domain share 0 / 5 / 20 / 50 percent; of which facts (tokens with a digit) 4.43 / 2.40 / 1.93 / 1.78 and the rest 2.11 / 0.19 / 0.15 / 0.11; facts' share of the loss 8 / 35 / 36 / 40 percent; held-out web 1.799 / 1.801 / 1.810 / 1.880. Passes over the domain text 0.4 / 1.7 / 4.2. One run per share: differences below 0.02 bits are not interpreted | lessons 08.10, 08.11 |
| Memorization of canaries | 32 canaries per run, 8 per repetition level | mean exposure (ceiling 9.97 bits with 1,000 candidates, chance about 1.4) by insertions 1 / 4 / 16 / 64: 1.2-2.4 / 2.0-4.4 / 5.9-9.8 / 9.97 in every run (all 32 ranked first); written out by greedy decoding: 0 of 96 inserted up to 16 times, 9 of 32 inserted 64 times (28 percent, 16-45) | lesson 08.12 |

What would have changed the decision: a tokenizer that differed from the reference (then chapter 09 could not use rustbpe for scale), copies or contamination in the delivered web text (then the pipeline would have to run on all of it), or a detector with a recall on names that could be shown above 99.9 percent (then redacted batches could be considered; it is not close).

## 6. Cost and operations

The pipeline of this chapter costs CPU time, not money: the sample, the filters and the check run in minutes; the four recorded runs took about 39 minutes each, one per core. At chapter 09's scale the tokenizer is trained by rustbpe in minutes on a few billion characters, the contamination check is one pass over the mixture with an index of 11,232 distinct n-grams (the course's tests, measured), and MinHash runs only on the domain text. The web sample, the tokenizer and the runs are recordings in `data/fixtures/08`, so every number above is reproducible without the network.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| FineWeb-Edu as delivered | filter raw FineWeb with the lab's classifier | the reference classifier is better (F1 0.68 against 0.50) and the data exist; the lab's classifier is the measurement of what a filter keeps |
| Batches never in pretraining | redact and include | a model needs no records of people to learn language; even with the named-entity model 406 names stay in 3,000 batches; a canary inserted 64 times ranks first among 1,000 candidates in every run and is written out in 9 of 32 cases; one sighting is not learned, dozens are |
| A small domain share | half domain text | 5 percent cut the loss on the customer's documents eightfold at no measurable cost on the web, 95 percent of the gain of 50 percent; 50 percent cost the web 4.5 percent and gained on the facts 1.78 against 2.40 bits per byte |
| Domain text deduplicated, candidates checked, digits kept | FineWeb's unchecked clusters and digit normalization | unchecked clusters chain unlike manuals together; normalized digits merge tickets that differ only in their facts (1,600 to 338). Checked, only policies and workflows go, which the model would otherwise read forty times as often as any manual |
| Report the loss on digit tokens | only the loss on the held-out documents | the held-out documents share half their 13-grams with the domain text: the overall loss measures the template, the digits measure the facts |
| The gateway's detector for the tickets, rules and named-entity model | a second detector for training | one detector, measured once, for what leaves to a provider and what goes into a corpus; a claim on real text still needs 299 names without a miss for 99 percent |

Open: synthetic rephrasing of the domain text (WRAP), which would give the model more varied domain text without repeating the same documents, needs a model to rephrase and is left to the atlas; how much domain text chapter 09's model gets is decided there, from the curve of lesson 08.10 at that model size.
