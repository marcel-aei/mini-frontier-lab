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
        return self.tokens * price_for(self.model).input / 1e6


class Embedder:
    provider = ""

    def __init__(
        self, model: str, transport: Transport, api_key: str = "", dimensions: int = DIMENSIONS
    ) -> None:
        self.model, self.transport, self.api_key, self.dimensions = (
            model,
            transport,
            api_key,
            dimensions,
        )

    def build_request(self, texts: Sequence[str], side: Side) -> HttpRequest:
        raise NotImplementedError

    def parse_response(self, data: dict[str, Any]) -> tuple[list[list[float]], int]:
        raise NotImplementedError

    def embed(self, texts: Sequence[str], side: Side = "document") -> Embeddings:
        """Embed ``texts`` in batches of 100. Vectors come back normalized to length 1."""
        rows: list[list[float]] = []
        tokens = 0
        for start in range(0, len(texts), BATCH):
            batch = list(texts[start : start + BATCH])
            data, _ = self.transport(self.build_request(batch, side))
            vectors, used = self.parse_response(data)
            rows += vectors
            tokens += used or sum(approx_tokens(t) for t in batch)
        matrix = np.asarray(rows, dtype=np.float32)
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
        return Embeddings(matrix, tokens, self.model)


class OpenAIEmbedder(Embedder):
    provider = "openai"
    api_url = "https://api.openai.com/v1/embeddings"

    def build_request(self, texts, side):
        body = {
            "model": self.model,
            "input": list(texts),
            "dimensions": self.dimensions,
            "encoding_format": "float",
        }
        headers = {"authorization": f"Bearer {self.api_key}", "content-type": "application/json"}
        return HttpRequest(self.api_url, headers, body)

    def parse_response(self, data):
        items = sorted(data["data"], key=lambda d: d["index"])
        return [d["embedding"] for d in items], data.get("usage", {}).get("prompt_tokens", 0)


class GeminiEmbedder(Embedder):
    provider = "gemini"
    api_base = "https://generativelanguage.googleapis.com/v1beta/models"

    def build_request(self, texts, side):
        task = "RETRIEVAL_QUERY" if side == "query" else "RETRIEVAL_DOCUMENT"
        config = {"taskType": task, "outputDimensionality": self.dimensions}
        body = {
            "requests": [
                {
                    "model": f"models/{self.model}",
                    "content": {"parts": [{"text": t}]},
                    "embedContentConfig": config,
                }
                for t in texts
            ]
        }
        url = f"{self.api_base}/{self.model}:batchEmbedContents"
        headers = {"x-goog-api-key": self.api_key, "content-type": "application/json"}
        return HttpRequest(url, headers, body)

    def parse_response(self, data):
        tokens = data.get("usageMetadata", {}).get("promptTokenCount", 0)
        return [e["values"] for e in data["embeddings"]], tokens


EMBEDDERS: dict[str, type[Embedder]] = {"openai": OpenAIEmbedder, "gemini": GeminiEmbedder}


def make_embedder(provider: str, *, cassette: str | None = None, mode=None) -> Embedder:
    """An embedder with the transport the mode asks for, like ``lab.clients.make_client``.

    Cassettes store a digest of each request instead of the texts, and the returned vectors as
    packed float32 (``lab.clients.recorder.pack_floats``).
    """
    import datetime as dt

    from lab.clients.base import httpx_transport
    from lab.clients.recorder import RecordingTransport, ReplayTransport
    from lab.core.config import get_settings
    from lab.core.mode import Mode

    settings = get_settings()
    mode = mode or settings.mode
    path = settings.fixtures_dir / cassette if cassette else None
    if mode is Mode.SAMPLE:
        if path is None:
            raise ValueError("In sample mode make_embedder needs a cassette.")
        transport, api_key = ReplayTransport(path), ""
    else:
        api_key = settings.key(provider)
        transport = httpx_transport()
        if mode is Mode.RECORD:
            if path is None:
                raise ValueError("In record mode make_embedder needs a cassette.")
            meta = {"synthetic": False, "recorded_at": dt.date.today().isoformat()}
            transport = RecordingTransport(transport, path, meta=meta, digest=True)
    return EMBEDDERS[provider](EMBEDDING_MODELS[provider], transport, api_key=api_key)
