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
    return regex.findall(pattern, text)


def chunk_counts(texts: Iterable[str], pattern: str = SPLIT_PATTERN) -> Counter[bytes]:
    """How often each chunk occurs, as UTF-8 bytes: the only statistic training needs."""
    compiled = regex.compile(pattern)
    counts: Counter[bytes] = Counter()
    for text in texts:
        counts.update(m.encode("utf-8") for m in compiled.findall(text))
    return counts


def merge_ids(ids: list[int], pair: Pair, new: int) -> list[int]:
    """Replace every non-overlapping occurrence of ``pair``, left to right, by ``new``."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


@dataclass
class Tokenizer:
    """The merges in the order they were learned; token ``256 + i`` is merge ``i``."""

    merges: list[Pair]
    pattern: str = SPLIT_PATTERN
    counts: list[int] = field(default_factory=list, repr=False)  # each merge's pair count
    _ranks: dict[Pair, int] = field(default_factory=dict, init=False, repr=False)
    _cache: dict[str, list[int]] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._ranks = {p: 256 + i for i, p in enumerate(self.merges)}
        self._compiled = regex.compile(self.pattern)

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    @property
    def vocab(self) -> list[bytes]:
        """The bytes each token stands for."""
        out = [bytes([i]) for i in range(256)]
        for a, b in self.merges:
            out.append(out[a] + out[b])
        return out

    def _encode_chunk(self, piece: str) -> list[int]:
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        ids = list(piece.encode("utf-8"))
        while len(ids) > 1:
            # the pair present in the chunk that was learned first
            pair = min(zip(ids, ids[1:]), key=lambda p: self._ranks.get(p, 1 << 30))
            if pair not in self._ranks:
                break
            ids = merge_ids(ids, pair, self._ranks[pair])
        if len(self._cache) < 1_000_000:
            self._cache[piece] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for piece in self._compiled.findall(text):
            out.extend(self._encode_chunk(piece))
        return out

    def decode(self, ids: Iterable[int]) -> str:
        vocab = self.vocab
        return b"".join(vocab[i] for i in ids).decode("utf-8", errors="replace")

    def pieces(self, text: str) -> list[str]:
        """The text as the strings of its tokens, for showing how it was cut."""
        vocab = self.vocab
        return [vocab[i].decode("utf-8", errors="replace") for i in self.encode(text)]

    def bytes_per_token(self, texts: Iterable[str]) -> float:
        """Compression: UTF-8 bytes per token over all texts."""
        n_bytes = n_tokens = 0
        for t in texts:
            n_bytes += len(t.encode("utf-8"))
            n_tokens += len(self.encode(t))
        return n_bytes / max(1, n_tokens)

    # --- storage and the reference -------------------------------------------------------------

    def to_dict(self) -> dict:
        return {"pattern": self.pattern, "merges": [list(p) for p in self.merges]}

    @classmethod
    def from_dict(cls, d: dict) -> Tokenizer:
        return cls([tuple(p) for p in d["merges"]], d["pattern"])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.to_dict()) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Tokenizer:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    @classmethod
    def from_ranks(cls, ranks: list[tuple[bytes, int]], pattern: str) -> Tokenizer:
        """Rebuild the merges from a vocabulary given as (bytes, id), the form of tiktoken and
        rustbpe. A token's pair is what BPE with the earlier merges makes of its bytes."""
        merges: list[Pair] = []
        tok = cls(merges, pattern)
        for token, rank in sorted(ranks, key=lambda r: r[1]):
            if rank < 256:
                continue
            ids = list(token)
            while len(ids) > 2:
                pair = min(zip(ids, ids[1:]), key=lambda p: tok._ranks.get(p, 1 << 30))
                ids = merge_ids(ids, pair, tok._ranks[pair])
            merges.append((ids[0], ids[1]))
            tok._ranks[(ids[0], ids[1])] = rank
        return cls(merges, pattern)


def train(
    texts: Iterable[str] | Counter[bytes], vocab_size: int, pattern: str = SPLIT_PATTERN
) -> Tokenizer:
    """Learn ``vocab_size - 256`` merges. Pair counts are updated only for the chunks a merge
    touches, and a heap with lazy refresh finds the most frequent pair, as in rustbpe."""
    counts = texts if isinstance(texts, Counter) else chunk_counts(texts, pattern)
    words = [list(w) for w in counts]
    weights = list(counts.values())
    pair_counts: Counter[Pair] = Counter()
    where: dict[Pair, set[int]] = defaultdict(set)
    for i, w in enumerate(words):
        for p in zip(w, w[1:]):
            pair_counts[p] += weights[i]
            where[p].add(i)
    # max-heap on (count, then the smaller pair first): push (-count, pair)
    heap = [(-c, p) for p, c in pair_counts.items()]
    heapq.heapify(heap)
    merges: list[Pair] = []
    merge_counts: list[int] = []
    while len(merges) < vocab_size - 256 and heap:
        neg, pair = heapq.heappop(heap)
        current = pair_counts.get(pair, 0)
        if current <= 0:
            continue
        if -neg != current:  # stale entry: requeue with the current count
            heapq.heappush(heap, (-current, pair))
            continue
        new = 256 + len(merges)
        merges.append(pair)
        merge_counts.append(current)
        touched: set[Pair] = set()
        for i in where.pop(pair):
            w = words[i]
            if len(w) < 2:
                continue
            for p in zip(w, w[1:]):
                pair_counts[p] -= weights[i]
            w = merge_ids(w, pair, new)
            words[i] = w
            for p in zip(w, w[1:]):
                pair_counts[p] += weights[i]
                where[p].add(i)
                touched.add(p)
        pair_counts.pop(pair, None)
        for p in touched:
            if pair_counts[p] > 0:
                heapq.heappush(heap, (-pair_counts[p], p))
    return Tokenizer(merges, pattern, merge_counts)


def train_naive(text: str, vocab_size: int, pattern: str = SPLIT_PATTERN) -> Tokenizer:
    """The same algorithm without bookkeeping: recount every pair after every merge. Slow, but
    short enough to read; equal to ``train`` on every input."""
    counts = chunk_counts([text], pattern)
    words = {tuple(w): c for w, c in counts.items()}
    merges: list[Pair] = []
    while len(merges) < vocab_size - 256:
        pairs: Counter[Pair] = Counter()
        for w, c in words.items():
            for p in zip(w, w[1:]):
                pairs[p] += c
        if not pairs:
            break
        best = max(pairs.items(), key=lambda kv: (kv[1], (-kv[0][0], -kv[0][1])))[0]
        new = 256 + len(merges)
        merges.append(best)
        words = {tuple(merge_ids(list(w), best, new)): c for w, c in words.items()}
    return Tokenizer(merges, pattern)
