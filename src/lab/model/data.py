"""Data for the two models of chapter 07: the customer's documents as bytes, and modular addition.

Text is split into bytes, 256 symbols, so that the tokenizer is not yet a question; chapter 08
builds one. The documents of the customer (seed 0) are held out: the model learns from the
manuals of other companies of the same generator and is measured on the customer's own.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from lab.customer import make_customer

VOCAB_BYTES = 256
CUSTOMER_SEED = 0


def encode(text: str) -> list[int]:
    return list(text.encode("utf-8"))


def decode(ids: list[int] | torch.Tensor) -> str:
    return bytes(int(i) for i in ids).decode("utf-8", errors="replace")


def documents(seeds: range | list[int]) -> str:
    """All documents of the customers with these seeds, one after the other."""
    return "\n\n".join(d.text for s in seeds for d in make_customer(s).documents)


@dataclass(frozen=True)
class Corpus:
    train: torch.Tensor  # bytes of the training documents, one long sequence
    held_out: torch.Tensor  # bytes of the customer's own documents

    @classmethod
    def make(cls, train_seeds: int) -> Corpus:
        """Documents of ``train_seeds`` other companies for training, the customer's for
        measuring."""
        train = documents(range(CUSTOMER_SEED + 1, CUSTOMER_SEED + 1 + train_seeds))
        held = documents([CUSTOMER_SEED])
        return cls(torch.tensor(encode(train)), torch.tensor(encode(held)))


def windows(data: torch.Tensor, batch: int, seq: int, gen: torch.Generator):
    """A random batch of windows: inputs and the same bytes shifted by one as targets."""
    starts = torch.randint(0, len(data) - seq - 1, (batch,), generator=gen)
    x = torch.stack([data[s : s + seq] for s in starts])
    y = torch.stack([data[s + 1 : s + seq + 1] for s in starts])
    return x, y


def tiles(data: torch.Tensor, seq: int, limit: int | None = None):
    """Non-overlapping windows over the whole sequence, for a held-out loss without sampling."""
    n = (len(data) - 1) // seq
    if limit is not None:
        n = min(n, limit)
    x = data[: n * seq].view(n, seq)
    y = data[1 : n * seq + 1].view(n, seq)
    return x, y


@dataclass(frozen=True)
class ModularAddition:
    """All pairs (a, b) with the answer (a + b) mod p, as sequences ``a b =``.

    The token ``p`` is the equals sign. A fixed share of the pairs, drawn with ``seed``, is the
    training set; the rest is the test set the model never sees.
    """

    p: int = 113
    train_frac: float = 0.3
    seed: int = 0

    @property
    def vocab(self) -> int:
        return self.p + 1

    def all_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        a = torch.arange(self.p).repeat_interleave(self.p)
        b = torch.arange(self.p).repeat(self.p)
        eq = torch.full_like(a, self.p)
        return torch.stack([a, b, eq], dim=1), (a + b) % self.p

    def split(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Indices into ``all_pairs`` of the training and the test pairs."""
        gen = torch.Generator().manual_seed(self.seed)
        order = torch.randperm(self.p * self.p, generator=gen)
        n = int(self.train_frac * self.p * self.p)
        return order[:n].sort().values, order[n:].sort().values
