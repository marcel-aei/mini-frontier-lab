"""Search over the customer's documents, chapter 03.

BM25, a two-tower embedding model trained in NumPy, API embeddings, reciprocal rank fusion,
contextual retrieval, reranking, search as a tool, and an MCP server.

>>> from lab.search import examples as ex
>>> from lab.search.metrics import recall_at_k
>>> recall_at_k(ex.questions(), ex.TECHNIQUES["BM25"]())
"""

from lab.search.bm25 import BM25
from lab.search.dense import DenseIndex
from lab.search.fusion import rrf
from lab.search.mcp import McpClient, McpServer
from lab.search.metrics import by_kind, recall_at_k
from lab.search.tool import Searcher, search_tool
from lab.search.twotower import TwoTower

__all__ = [
    "BM25",
    "DenseIndex",
    "McpClient",
    "McpServer",
    "Searcher",
    "TwoTower",
    "by_kind",
    "recall_at_k",
    "rrf",
    "search_tool",
]
