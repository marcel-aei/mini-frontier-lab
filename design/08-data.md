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
| Our own filter over raw FineWeb | the distilled classifier of lesson 08.3 | a pass over 15 trillion tokens | the classifier keeps half wrong pages (F1 0.50); the reference is better (0.68) |
| Installer batches in pretraining, redacted | the redactor of lesson 08.5 | none | names caught at 70 percent; personal data in the weights |
| A tokenizer of 248,070 tokens like Qwen's | more merges | 62 percent of chapter 09's parameters in the vocabulary | 7 percent fewer tokens on web text for that price |

## 4. Decision

Web text: FineWeb-Edu as delivered, deduplicated and quality-filtered by its authors; the lab's distilled classifier is the check of what such a filter does, not a replacement. Domain text: the customer's manuals, bulletins and policies, deduplicated (a third of the domain text is copies), with the support tickets only after redaction; mixed at a small share (lesson 08.7 measures what shares from 5 to 50 percent do). Installer batches: not in pretraining, at any recall. Tokenizer: byte-level BPE with the GPT-4 split pattern, trained by rustbpe on the run's data (equal to the lab's own trainer merge for merge), at the size chapter 09 chooses from the trade-off of lesson 08.2. Every test of the course is indexed before training; a run starts only with a clean check.

```mermaid
flowchart LR
    fwe["FineWeb-Edu<br/>filtered, deduplicated"] --> tok["BPE tokenizer<br/>rustbpe"]
    docs["manuals, bulletins, policies"] --> dd["MinHash<br/>one per cluster"]
    tickets["support tickets"] --> red["redaction"] --> dd
    batches["installer batches"] -. "never" .-> x[" "]
    dd --> mix["mixture<br/>small domain share"]
    fwe --> mix
    mix --> check["contamination check<br/>every test, 13-grams"]
    check --> tok
    tok --> run["chapter 09 run"]
```

The web text arrives filtered; the lab's own classifier and MinHash have shown on a sample what those steps do and that the sample has no copies left. The domain text goes through MinHash first, because its policies and workflows are the same text in every company. Tickets go through the redactor, whose recall on formats is complete and on names is not, so tickets enter only the domain share and are the first thing to drop if the memorization measurement says so. The contamination check runs on the final mixture, against the documents, the agent suite and the questions of the customer.

## 5. Measurement

| Measurement | n | Result | Source |
|---|---|---|---|
| Tokenizer against the reference | 3,840 merges | the lab's BPE and rustbpe produce the same merges on the 8,000 training pages; all 200 held-out pages decode to their text | lesson 08.1 |
| Bytes per token, lab 4,096 / lab 16,384 / Qwen 248,070 | 200 web pages, 107 documents, 64 agent requests, 20 batches | web 3.55 / 4.44 / 4.75; documents 2.92 / 3.74 / 3.91; agent requests 3.27 / 3.92 / 3.58; batches 1.84 / 2.22 / 2.24 | lesson 08.2 |
| Quality: pages the judge keeps | 10,000 pages | 9 percent (912, 9-10) | lesson 08.3 |
| Quality: distilled classifier, kept class | 2,000 test pages, 196 kept by the judge | F1 0.50 (0.44-0.55), precision 47 percent (103/219, 41-54), recall 53 percent (103/196, 46-59); the reference 0.68 on 46,867 pages (0.83 averaged over both classes, the number on its model card) | lesson 08.3 |
| MinHash S-curve, predicted against measured | 14 similarities x 200 near copies | every point on the formula within its interval; at Jaccard 0.69: 108 of 200 flagged, formula 54 percent | lesson 08.4 |
| Copies in the web sample | 10,000 pages | no exact copies, no candidate pairs | lesson 08.4 |
| Copies in the domain text | 4,280 documents of 40 companies | 2,873 kept (67 percent, 66-69); policies 11 of 360, workflows 4 of 160 | lesson 08.4 |
| Redaction of personal data | 100 batches, 754 names, 600 of each other kind | email, phone, postcode, street, serial: 600 of 600 each (99-100 percent); names 70 percent (531/754, 67-74); no false redaction in 4,146 | lesson 08.5 |
| Contamination check, 13-grams with the short-item rule | 391 test items planted in each of four forms; 10,000 clean pages | verbatim and fragments 391 of 391; numbers changed: documents and agent requests all, questions 111 of 220; reworded: documents 88/107, agent 20/64, questions 9/220; clean pages flagged 0 | lesson 08.6 |
| Held-out documents in the domain text | 107 documents | all share 13-grams with the domain text of 40 companies; mean coverage 0.53; policies and workflows completely | lesson 08.6 |
| Mixture: loss in bits per byte | 4 runs, 2,000 steps of 16 x 256 tokens | customer's documents 2.20 / 0.21 / 0.11 / 0.09 at domain share 0 / 5 / 20 / 50 percent; of which facts (tokens with a digit) 4.43 / 2.35 / 1.80 / 1.68 and the rest 2.11 / 0.12 / 0.035 / 0.025; facts' share of the loss 8 to 74 percent; held-out web 1.799 / 1.800 / 1.811 / 1.877. One run per share: differences below 0.02 bits are not interpreted | lesson 08.7 |
| Memorization of canaries | 32 canaries per run, 8 per repetition level | mean exposure (ceiling 9.97 bits, chance about 1.4) by insertions 1 / 4 / 16 / 64: 1.2-3.0 / 2.0-4.6 / 5.9-9.3 / 9.97 in every run (all 32 ranked first among 1,000); written out by greedy decoding: 0 of 96 inserted up to 16 times, 5 of 32 inserted 64 times (16 percent, 7-32). Exercise 08.7: with another name, all 8 still rank first; the other canaries' numbers are also far likelier than random ones (-22 against -53 bits), so the model learned the numbers more than their records | lesson 08.7 |

What would have changed the decision: a tokenizer that differed from the reference (then chapter 09 could not use rustbpe for scale), copies or contamination in the delivered web text (then the pipeline would have to run on all of it), or a redactor with a recall on names that could be shown above 99.9 percent (then redacted batches could be considered; it is not close).

## 6. Cost and operations

The pipeline of this chapter costs CPU time, not money: the sample, the filters and the check run in minutes; the four recorded runs took 42 minutes each, one per core. At chapter 09's scale the tokenizer is trained by rustbpe in minutes on a few billion characters, the contamination check is one pass over the mixture with an index of about 100,000 n-grams, and MinHash runs only on the domain text. The web sample, the tokenizer and the runs are recordings in `data/fixtures/08`, so every number above is reproducible without the network.

## 7. Trade-offs and open questions

| Decision | Alternative | Why this way |
|---|---|---|
| FineWeb-Edu as delivered | filter raw FineWeb with the lab's classifier | the reference classifier is better (F1 0.68 against 0.50) and the data exist; the lab's classifier is the measurement of what a filter keeps |
| Batches never in pretraining | redact and include | a model needs no records of people to learn language; names are caught at 70 percent; a canary inserted 64 times ranks first among 1,000 candidates in every run and is written out in 5 of 32 cases; one sighting is not learned, dozens are |
| A small domain share | half domain text | 5 percent cut the loss on the customer's documents tenfold at no measurable cost on the web; 50 percent cost the web 4 percent and gained on the facts 1.68 against 2.35 bits per byte |
| Domain text deduplicated | as generated | a third of it is copies, which the model would read forty times more often than any manual |
| Report the loss on digit tokens | only the loss on the held-out documents | the held-out documents share half their 13-grams with the domain text: the overall loss measures the template, the digits measure the facts |
| Rules plus measurement for redaction | a learned recognizer of names | a recognizer would do better; it would need the same evidence, 299 names without a miss for 99 percent |

Open: synthetic rephrasing of the domain text (WRAP), which would give the model more varied domain text without repeating the same documents, needs a model to rephrase and is left to the atlas; how much domain text chapter 09's model gets is decided there, from the curve of lesson 08.7 at that model size.
