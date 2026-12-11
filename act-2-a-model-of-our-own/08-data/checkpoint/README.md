# Checkpoint 08 · Data

**Goal:** the tokenizer equals the reference, every filter of the pipeline is measured against a ground truth, the contamination check finds what was planted, and the recorded runs show what domain text and repetition do.

| Check | Measurement | Ground truth |
|---|---|---|
| Tokenizer | the recorded 4,096-token tokenizer has exactly the merges rustbpe learns from the same 8,000 pages; 2,000 held-out pages decode to their text | rustbpe, the reference implementation |
| Quality | the lower end of the interval of the classifier's precision lies above twice the upper end of the judge's base rate | the judge's scores on 2,000 held-out pages |
| Deduplication | at each of 14 similarities, the share of near copies MinHash flags has the formula's probability inside its 99 percent interval | copies mutated to a known Jaccard similarity |
| Personal data | all 600 streets, postcodes, phone numbers, e-mail addresses and serial numbers of 100 batches are redacted, and no other word | the generator's record of every span it wrote |
| Contamination | every planted test item of the three suites is found, verbatim and as a fragment; none of 10,000 clean web pages is flagged | items planted into web pages on purpose |
| Mixture | the loss on the customer's documents falls with every step of the domain share, five percent alone cuts it below a quarter; in every run a canary seen 64 times has an exposure more than 3 bits above one seen once | the customer's held-out documents and the canaries' known secrets |
| Replay | the first steps of a recorded run reproduce its log | the training code |

```bash
make checkpoint CHAPTER=08
```

## What is really being checked

No check asks for a particular score of a filter, because the score depends on the sample: it asks that the filter does what its lesson claims, against data whose truth is known. The redactor is held to every format and to no false redaction, not to the names, which a rule cannot find completely; the lesson measures that gap and the design doc says what it means for the tickets. The contamination check is held to the forms an n-gram index can find; reworded items are measured in the lesson and are not a goal.

Nothing in this chapter needs an API key or a GPU. Drawing the web sample again needs the network (`uv run --with pyarrow python scripts/sample_chapter08.py`); training the recorded runs again (`uv run python scripts/train_chapter08.py`) needs four CPU cores, one run per core.
