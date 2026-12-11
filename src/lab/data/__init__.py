"""Data for the lab's own model: tokenizer, quality, deduplication, personal data, contamination.

>>> from lab.data import bpe
>>> tok = bpe.train(["the heat pump and the heat"] * 5, vocab_size=262)
>>> tok.decode(tok.encode("the heat"))
'the heat'

Modules: ``web`` (the recorded web sample and the customer's text), ``bpe`` (the tokenizer),
``quality`` (a classifier distilled from an LLM judge), ``dedup`` (exact and MinHash),
``pii`` (installer batches with ground truth and a redactor), ``contamination`` (an n-gram
index of the course's tests), ``mix`` (the recorded mixture runs with canaries) and
``examples`` (the measurements of the lessons).
"""
