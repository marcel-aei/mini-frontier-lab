# Chapter 08 · Data

**Act II · A Model of Our Own** · 12 lessons, 1 build session, 12 exercises, 1 checkpoint · branch `stage/08-data`

## The customer's problem

Chapter 07 answered what a model computes. The customer's data protection officer asks the next question: what does the model learn from, may the customer's own text be part of it, and could it come out again? The installer batches carry the names, addresses and phone numbers of end customers; the support tickets name customers and their units; the manuals and policies name no one. At the same time the customer's IT asks how it will know that the numbers of chapters 09 and 10 are real: a model that has read the tests in its training data scores well on them and nowhere else. The model the lab trains in chapter 09 needs a tokenizer and data, and the lab has to be able to say what is in them.

## The problem

Data decides more about a model than most choices of architecture, and it is the part of training that is hardest to inspect afterwards. A tokenizer learned on one kind of text counts another kind differently, and every cost of chapter 07 is a cost per token. Web text has to be filtered for quality at a scale no judge can read, and the filter has to be measured. Copies have to be found without comparing every pair. Personal data has to be removed with a recall that can be shown, not promised. The tests have to be absent from the training text, and the check has to be shown to find them. And how much of the customer's domain text goes into the mixture changes both what the model knows and what it remembers verbatim.

In the course's loop (eval, verifier, environment, training, eval again), this chapter supplies what training reads, and its contamination check keeps the evals of the left half from measuring what the model has already seen.

## What the lab can do afterwards

Train a byte-level BPE tokenizer that equals nanochat's trainer merge for merge, and choose its size and split rule by measurement; distill an LLM judge of quality into a classifier and measure it against held-out verdicts; deduplicate with MinHash at a predicted threshold; measure a detector of personal data per kind against a ground truth; check training data against every test of the course; and measure, on small recorded runs, what a share of domain text buys in loss and what repetition costs in memorized records.

```mermaid
flowchart LR
    web["web sample<br/>FineWeb, judge's scores"] --> quality["quality classifier<br/>distilled from the judge"]
    quality --> dedup["MinHash<br/>near copies"]
    domain["customer's domain text<br/>manuals, policies, tickets"] --> pii["redaction<br/>measured per kind"]
    pii --> dedup
    dedup --> contamination["contamination check<br/>every test of the course"]
    contamination --> bpe["BPE tokenizer<br/>= rustbpe"]
    bpe --> mixture["mixture runs<br/>loss and canaries"]
    batches["installer batches"] -. "not used for training" .-> pii
```

## Prerequisites

Chapter 07 (the GPT and its costs per token), the statistics of chapters 05 and 06 (intervals, the zero-failure bound), and Python at the level of the chapters before. No GPU and no API key.

## Lessons

### Tokens

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 08.1 | [BPE from Scratch](lessons/01-bpe-from-scratch.ipynb) | What is byte-pair encoding, written out? | Twenty lines, equal to nanochat's trainer merge for merge on all 3,840 merges |
| 08.2 | [Bytes per Token on the Customer's Text](lessons/02-bytes-per-token-on-the-customers-text.ipynb) | How many tokens is the customer's text, and what does a larger vocabulary save? | The kind of text matters more than the vocabulary: installer batches take about twice as many tokens per byte as the web |
| 08.3 | [What the Vocabulary Costs the Model](lessons/03-what-the-vocabulary-costs-the-model.ipynb) | What does a vocabulary cost the model, and a rule that splits every digit? | 3 percent of the parameters at 4,096 tokens, 62 percent at Qwen's size (calculation); splitting digits costs little on the web |

### Quality and copies

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 08.4 | [Distilling the Judge](lessons/04-distilling-the-judge.ipynb) | Can a cheap classifier replace an LLM judge as a filter? | Partly: F1 0.50 on the kept pages after 8,000 pages, against 0.68 for FineWeb-Edu's classifier |
| 08.5 | [What the Filter Keeps](lessons/05-what-the-filter-keeps.ipynb) | Which pages does the filter keep, by the judge's score? | About half of what it keeps the judge would drop, almost all one point below the boundary |
| 08.6 | [MinHash and the S-Curve](lessons/06-minhash-and-the-s-curve.ipynb) | Can near copies be found without comparing every pair? | Yes: the predicted S-curve matches the near copies at every similarity; the web sample has none |
| 08.7 | [What to Do with Candidates](lessons/07-what-to-do-with-candidates.ipynb) | Which candidate copies should go? | Only checked ones: unchecked clusters chain unlike manuals together, checked candidates remove the shared policies and workflows |

### The customer's text

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 08.8 | [Personal Data: What May Go In](lessons/08-personal-data.ipynb) | Which of the customer's text may enter training? | Every formatted piece is caught, 98 percent of the names with the model, 406 left: the batches stay out, the tickets go in through the detector |
| 08.9 | [Contamination](lessons/09-contamination.ipynb) | Does the training text contain any test of the course? | The index finds all 391 planted items and flags no clean page; rewording is the gap it cannot close |
| 08.10 | [The Domain Share](lessons/10-the-domain-share.ipynb) | What does a share of domain text buy on the customer's documents, and cost on the web? | Five percent cuts the loss on the customer's documents eightfold and costs the web nothing measurable |
| 08.11 | [Template or Facts](lessons/11-template-or-facts.ipynb) | Did the domain text teach the template or the facts? | The template: the rest falls from 2.11 to 0.19 bits per byte, the digits only from 4.43 to 2.40 |
| 08.12 | [Memorization](lessons/12-memorization.ipynb) | How often must a record be seen before the model gives it away? | Once is nothing; seen 40 to 80 times, every planted phone number ranks first |

### Build

| No. | Lesson | Question | Answer |
|---|---|---|---|
| 08.13 | [Build: The Data Pipeline](lessons/13-build-the-data-pipeline.py) | How is the data pipeline built? | `lab.data` in six commits, accepted against the recorded sample and runs |

## Exercises and solutions

Every lesson ends with an exercise. The reference solutions in [`solutions/`](solutions/) run on a CPU without an API key, check their own result, and are executed in CI (`tests/test_solutions.py`).

| No. | Exercise | Solution |
|---|---|---|
| 08.1 | Four merges by hand on five words, predicted, then trained | [`ex01_four_merges.py`](solutions/ex01_four_merges.py) |
| 08.2 | From which vocabulary size the lab's tokenizer takes fewer tokens than Qwen's, per kind of text, predicted, then measured | [`ex02_vocabulary_against_qwen.py`](solutions/ex02_vocabulary_against_qwen.py) |
| 08.3 | How many tokens two four-digit numbers take with and without single-digit splitting, predicted, then counted | [`ex03_digits.py`](solutions/ex03_digits.py) |
| 08.4 | The classifier's F1 averaged over both classes against the F1 of the kept class, predicted, then computed | [`ex04_macro_f1.py`](solutions/ex04_macro_f1.py) |
| 08.5 | What a stricter threshold does to precision, recall and F1, predicted, then measured | [`ex05_threshold.py`](solutions/ex05_threshold.py) |
| 08.6 | Where the S-curve of 20 bands of 5 rows has its middle, predicted, then measured on near copies | [`ex06_bands.py`](solutions/ex06_bands.py) |
| 08.7 | What setting every digit to 0 does to the domain text, with clusters and with checked candidates, predicted, then measured | [`ex07_digits_as_zero.py`](solutions/ex07_digits_as_zero.py) |
| 08.8 | The recall on names with a list that knows every name of the generator, on its names and on others, predicted, then measured | [`ex08_gazetteer.py`](solutions/ex08_gazetteer.py) |
| 08.9 | What 8-grams find and flag compared with 13-grams, predicted, then measured | [`ex09_ngram_size.py`](solutions/ex09_ngram_size.py) |
| 08.10 | How many steps and domain tokens each run needs before the customer's documents cost less than half a bit per byte | [`ex10_domain_tokens_to_half_a_bit.py`](solutions/ex10_domain_tokens_to_half_a_bit.py) |
| 08.11 | Which kind of the customer's documents the run with 20 percent domain text predicts best and worst, for the facts and the rest, predicted, then measured | [`ex11_by_kind.py`](solutions/ex11_by_kind.py) |
| 08.12 | Whether the model still ranks a memorized phone number first when the name in the record is changed, and what another record's number scores, predicted, then measured | [`ex12_changed_record.py`](solutions/ex12_changed_record.py) |

```bash
make exercises CHAPTER=08
```

## Interview exercise (without AI)

Learn three BPE merges by hand on "aaabdaaabac" and write the string in the resulting tokens. With MinHash of 14 bands of 8 rows, how likely do pages of Jaccard similarity 0.8 and 0.5 become candidates, and which split of 112 hash functions puts the middle of the curve closest to 0.8? A model of 1.1 billion parameters trains on 20 tokens per parameter; the quality filter keeps 9 percent of the pages, deduplication removes 40 percent of the rest, the tokenizer reads 3.9 bytes per token: how many raw tokens and how many bytes of kept text? A detector misses no name in 500: what recall can be claimed with 95 percent confidence, and how many names would 99.5 percent need? A ten-word test question, which the check matches as a whole, appears on a web page with one word changed: what does the check report, and which change to the check finds it? Reference solution for comparing afterwards: [`interview_data_pipeline.py`](solutions/interview_data_pipeline.py).

## The next question

The lab now has a tokenizer, a pipeline and a measured answer to what may go in. The model of lesson 08.10 has 3.34 million parameters and read 8.2 million tokens. Chapter 09 asks the question the customer will ask of any training run: how much model for how much money? It fits its own scaling law, trains a model at the scale of nanochat's runs on GPUs, sized by that law, and compares architectures at equal compute, with the data of this chapter and the contamination check run against every item of the eval it reports.

## Design doc

[design/08-data.md](../../design/08-data.md): the data of the lab's own model, what of the customer's text may go into it, and the evidence for each decision.

## Checkpoint

[checkpoint/README.md](checkpoint/README.md): the tokenizer equals the reference, the pipeline runs on the FineWeb sample with measured filters, the contamination check finds every planted test item without a false alarm, and the recorded runs show what domain text and repetition do.

```bash
make checkpoint CHAPTER=08
```

## Code in this chapter

| File | Content |
|---|---|
| `src/lab/data/web.py` | the recorded web sample with the judge's scores, the split, the customer's text |
| `src/lab/data/bpe.py` | byte-level BPE: split pattern, training (naive and incremental), encoding, the reference's vocabulary |
| `src/lab/data/quality.py` | hashed n-gram features, the distilled classifier, F1 with an interval, the reference's numbers |
| `src/lab/data/dedup.py` | exact keys, shingles, MinHash, banding, clusters, near copies of a given similarity |
| `src/lab/data/pii.py` | installer batches with a ground truth, the detector, recall per kind and per form of name |
| `src/lab/data/contamination.py` | the course's test items, the n-gram index, planted items in four forms |
| `src/lab/data/pipeline.py` | the domain text through deduplication, redaction and the contamination check, as the runs train on it |
| `src/lab/data/mix.py` | the lab's tokenizer, canaries, mixed batches, bits per byte, exposure, the recorded runs |
| `src/lab/data/examples.py` | the measurements of the chapter |
| `scripts/sample_chapter08.py` | draws the web sample again |
| `scripts/record_chapter08.py` | records the counts of Qwen's tokenizer |
| `scripts/train_chapter08.py` | trains the tokenizer and the recorded runs again |

## Atlas

Everything that does not get its own lesson. The links are starting points, check them before publishing.

- [Sennrich et al.: Neural machine translation of rare words with subword units (2016)](https://arxiv.org/abs/1508.07909): BPE for language models
- [karpathy/nanochat](https://github.com/karpathy/nanochat) and its trainer [rustbpe](https://pypi.org/project/rustbpe/): the reference of lesson 08.1
- [Petrov et al.: Language model tokenizers introduce unfairness between languages (2023)](https://arxiv.org/abs/2305.15425): the same text costs different numbers of tokens
- [Penedo et al.: The FineWeb datasets (2024)](https://arxiv.org/abs/2406.17557): the filters, the deduplication and FineWeb-Edu's classifier
- [FineWeb-Edu classifier](https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier) and its [annotations](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu-llama3-annotations): the reference and the data of lesson 08.4
- [Rae et al.: Scaling language models, Gopher (2021)](https://arxiv.org/abs/2112.11446): the heuristic quality rules FineWeb applies before the classifier
- [Lee et al.: Deduplicating training data makes language models better (2021)](https://arxiv.org/abs/2107.06499): what copies do to training
- [Kandpal et al.: Deduplicating training data mitigates privacy risks in language models (2022)](https://arxiv.org/abs/2202.06539): repetition and memorization, the argument of lesson 08.12
- [Carlini et al.: The secret sharer (2019)](https://arxiv.org/abs/1802.08232): canaries and exposure
- [Carlini et al.: Extracting training data from large language models (2021)](https://arxiv.org/abs/2012.07805) and [Quantifying memorization across neural language models (2022)](https://arxiv.org/abs/2202.07646): memorization grows with repetition and model size
- [Lukas et al.: Analyzing leakage of personally identifiable information in language models (2023)](https://arxiv.org/abs/2302.00539): redaction and what it leaves
- [Brown et al.: Language models are few-shot learners (2020)](https://arxiv.org/abs/2005.14165): the 13-gram contamination study
- [Yang et al.: Rethinking benchmark and contamination for language models with rephrased samples (2023)](https://arxiv.org/abs/2311.04850): why n-gram checks miss paraphrases
- [Muennighoff et al.: Scaling data-constrained language models (2023)](https://arxiv.org/abs/2305.16264): how many epochs of the same data still help
- [Gururangan et al.: Don't stop pretraining (2020)](https://arxiv.org/abs/2004.10964): domain-adaptive pretraining
- [Xie et al.: DoReMi (2023)](https://arxiv.org/abs/2305.10429): choosing mixture weights by optimization instead of by hand
- [Maini et al.: Rephrasing the web (2024)](https://arxiv.org/abs/2401.16380): synthetic rephrasing, a way to more diverse domain text without repeating it

## A note on the recordings

This chapter makes no API calls. Its recordings are the web sample (`data/fixtures/08/web-sample.jsonl.gz`: 10,000 real pages of FineWeb with the scores of the FineWeb-Edu annotations, ODC-By), the counts of Qwen's tokenizer (`qwen-tokens.json`), the lab's tokenizer (`tokenizer-4096.json`) and four training runs on a CPU (`mix-*.json`, weights for two of them). The customer's text, the installer batches and the canaries are synthetic and marked so. `tests/test_data.py` and the checkpoint check that the code still reproduces the first steps of a run; the scripts in `scripts/` draw, record and train everything again.
