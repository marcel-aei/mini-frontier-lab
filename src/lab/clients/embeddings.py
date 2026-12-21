"""Embedding endpoints of OpenAI and Gemini, straight over HTTP.

An embedding model maps a text to a vector so that texts with similar meaning get vectors with
a high cosine similarity. Both providers train their models contrastively, like the two-tower
model of lesson 03.2, only much larger. Anthropic offers no embedding endpoint of its own.

Docs: https://developers.openai.com/api/reference/resources/embeddings and
https://ai.google.dev/api/embeddings

Quirks:

- Both models are trained so that a prefix of the vector is itself a usable embedding
  (Matryoshka representation learning). ``dimensions`` (OpenAI) and ``outputDimensionality``
  (Gemini) cut the vector; a cut vector has to be normalized again, which ``embed`` does.
- Gemini distinguishes the side of the search: ``RETRIEVAL_QUERY`` for questions and
  ``RETRIEVAL_DOCUMENT`` for the indexed texts. OpenAI embeds both the same way.
- ``batchEmbedContents`` takes at most 100 texts per request.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from lab.clients.base import HttpRequest, Transport
from lab.clients.fake import approx_tokens
from lab.core.cost import price_for

Side = Literal["query", "document"]

EMBEDDING_MODELS = {"openai": "text-embedding-3-small", "gemini": "gemini-embedding-001"}
DIMENSIONS = 256
BATCH = 100


@dataclass
class Embeddings:
    vectors: np.ndarray  # (n, dimensions), rows of length 1
    tokens: int
    model: str

    @property
    def cost_usd(self) -> float:
        raise NotImplementedError("cost_usd: not written yet")


class Embedder:
    provider = ""

    def __init__(
        self, model: str, transport: Transport, api_key: str = "", dimensions: int = DIMENSIONS
    ) -> None:
        raise NotImplementedError("__init__: not written yet")

    def build_request(self, texts: Sequence[str], side: Side) -> HttpRequest:
        raise NotImplementedError("build_request: not written yet")

    def parse_response(self, data: dict[str, Any]) -> tuple[list[list[float]], int]:
        raise NotImplementedError("parse_response: not written yet")

    def embed(self, texts: Sequence[str], side: Side = "document") -> Embeddings:
        """Embed ``texts`` in batches of 100. Vectors come back normalized to length 1."""
        raise NotImplementedError("embed: Embed ``texts`` in batches of 100. Vectors come back normalized to length 1")


class OpenAIEmbedder(Embedder):
    provider = "openai"
    api_url = "https://api.openai.com/v1/embeddings"

    def build_request(self, texts, side):
        raise NotImplementedError("build_request: not written yet")

    def parse_response(self, data):
        raise NotImplementedError("parse_response: not written yet")


class GeminiEmbedder(Embedder):
    provider = "gemini"
    api_base = "https://generativelanguage.googleapis.com/v1beta/models"

    def build_request(self, texts, side):
        raise NotImplementedError("build_request: not written yet")

    def parse_response(self, data):
        raise NotImplementedError("parse_response: not written yet")


EMBEDDERS: dict[str, type[Embedder]] = {"openai": OpenAIEmbedder, "gemini": GeminiEmbedder}


def make_embedder(provider: str, *, cassette: str | None = None, mode=None) -> Embedder:
    """An embedder with the transport the mode asks for, like ``lab.clients.make_client``.

    Cassettes store a digest of each request instead of the texts, and the returned vectors as
    packed float32 (``lab.clients.recorder.pack_floats``).
    """
    raise NotImplementedError("make_embedder: An embedder with the transport the mode asks for, like ``lab.clients.make_client``")
