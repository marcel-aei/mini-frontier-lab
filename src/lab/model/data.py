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
    raise NotImplementedError


def decode(ids: list[int] | torch.Tensor) -> str:
    raise NotImplementedError


def documents(seeds: range | list[int]) -> str:
    """All documents of the customers with these seeds, one after the other."""
    raise NotImplementedError


@dataclass(frozen=True)
class Corpus:
    train: torch.Tensor  # bytes of the training documents, one long sequence
    held_out: torch.Tensor  # bytes of the customer's own documents

    @classmethod
    def make(cls, train_seeds: int) -> Corpus:
        """Documents of ``train_seeds`` other companies for training, the customer's for
        measuring."""
        raise NotImplementedError


def windows(data: torch.Tensor, batch: int, seq: int, gen: torch.Generator):
    """A random batch of windows: inputs and the same bytes shifted by one as targets."""
    raise NotImplementedError


def tiles(data: torch.Tensor, seq: int, limit: int | None = None):
    """Non-overlapping windows over the whole sequence, for a held-out loss without sampling."""
    raise NotImplementedError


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
        raise NotImplementedError

    def all_pairs(self) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def split(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Indices into ``all_pairs`` of the training and the test pairs."""
        raise NotImplementedError
