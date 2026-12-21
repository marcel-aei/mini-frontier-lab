"""Byte-level BPE: the tokenizer of the lab's own model, trained on its own data.

Text is first cut into chunks by a regular expression (words with their leading space, runs of
digits, punctuation, whitespace), so that no token crosses a chunk boundary. Each chunk starts
as its UTF-8 bytes, 256 symbols. Training then repeats one step: count every adjacent pair of
symbols over all chunks, weighted by how often the chunk occurs, and replace the most frequent
pair by a new symbol. The order of the merges is the tokenizer. Encoding applies the merges to
a new text in the order they were learned.

Ties between pairs of equal count go to the smaller pair, as in ``rustbpe``, the trainer of
nanochat; with the same split pattern both produce the same merges (lesson 08.1 checks it).

>>> tok = train(["low lower lowest"] * 10, vocab_size=260)
>>> tok.decode(tok.encode("lowest"))
'lowest'
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import regex

# The split pattern of GPT-4's tokenizer (cl100k), also rustbpe's default: contractions, letters
# with an optional leading non-letter, one to three digits, punctuation, newlines, spaces.
SPLIT_PATTERN = (
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*"
    r"|\s*[\r\n]|\s+(?!\S)|\s+"
)
# The same with single digits: every number is spelled out digit by digit (as in Llama and
# DeepSeek), so that 4,821 and 4,812 share their tokens.
SPLIT_DIGITS = SPLIT_PATTERN.replace(r"\p{N}{1,3}", r"\p{N}")

Pair = tuple[int, int]


def chunks(text: str, pattern: str = SPLIT_PATTERN) -> list[str]:
    """The pieces the split pattern cuts a text into; no token crosses their boundaries."""
    raise NotImplementedError


def chunk_counts(texts: Iterable[str], pattern: str = SPLIT_PATTERN) -> Counter[bytes]:
    """How often each chunk occurs, as UTF-8 bytes: the only statistic training needs."""
    raise NotImplementedError


def merge_ids(ids: list[int], pair: Pair, new: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair``, left to right, by ``new``."""
    raise NotImplementedError


@dataclass
class Tokenizer:
    """The merges in the order they were learned; token ``256 + i`` is merge ``i``."""

    merges: list[Pair]
    pattern: str = SPLIT_PATTERN
    counts: list[int] = field(default_factory=list, repr=False)  # each merge's pair count
    _ranks: dict[Pair, int] = field(default_factory=dict, init=False, repr=False)
    _cache: dict[str, list[int]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        raise NotImplementedError

    @property
    def vocab_size(self) -> int:
        raise NotImplementedError

    @property
    def vocab(self) -> list[bytes]:
        """The bytes each token stands for."""
        raise NotImplementedError

    def _encode_chunk(self, piece: str) -> list[int]:
        raise NotImplementedError

    def encode(self, text: str) -> list[int]:
        raise NotImplementedError

    def decode(self, ids: Iterable[int]) -> str:
        raise NotImplementedError

    def pieces(self, text: str) -> list[str]:
        """The text as the strings of its tokens, for showing how it was cut."""
        raise NotImplementedError

    def bytes_per_token(self, texts: Iterable[str]) -> float:
        """Compression: UTF-8 bytes per token over all texts."""
        raise NotImplementedError

    # --- storage and the reference -------------------------------------------------------------

    def to_dict(self) -> dict:
        raise NotImplementedError

    @classmethod
    def from_dict(cls, d: dict) -> Tokenizer:
        raise NotImplementedError

    def save(self, path: Path) -> None:
        raise NotImplementedError

    @classmethod
    def load(cls, path: Path) -> Tokenizer:
        raise NotImplementedError

    @classmethod
    def from_ranks(cls, ranks: list[tuple[bytes, int]], pattern: str) -> Tokenizer:
        """Rebuild the merges from a vocabulary given as (bytes, id), the form of tiktoken and
        rustbpe. A token's pair is what BPE with the earlier merges makes of its bytes."""
        raise NotImplementedError


def train(
    texts: Iterable[str] | Counter[bytes], vocab_size: int, pattern: str = SPLIT_PATTERN
) -> Tokenizer:
    """Learn ``vocab_size - 256`` merges. Pair counts are updated only for the chunks a merge
    touches, and a heap with lazy refresh finds the most frequent pair, as in rustbpe."""
    raise NotImplementedError


def train_naive(text: str, vocab_size: int, pattern: str = SPLIT_PATTERN) -> Tokenizer:
    """The same algorithm without bookkeeping: recount every pair after every merge. Slow, but
    short enough to read; equal to ``train`` on every input."""
    raise NotImplementedError
