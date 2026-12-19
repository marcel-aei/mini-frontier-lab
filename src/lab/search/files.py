"""Search without an index: the documents as files, and the two tools a coding agent uses.

A coding agent often searches a repository without any index: it greps for a name, reads the
file that matches, and greps again. Nothing is built ahead of time and nothing goes stale, but
the model has to spell what it looks for the way the documents spell it. ``file_tools`` gives a
model the customer's documents in the same way: ``grep_documents`` returns every line that
matches a regular expression, with its document and line number, and ``read_document`` returns
a whole document. Lesson 03.5 measures this agent on the questions of the search agent.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from lab.clients.tools import FunctionTool, function_tool
from lab.customer import Document

GREP_LIMIT = 20  # matching lines per call; the rest is counted, not shown

GREP_DESCRIPTION = (
    "Search the company's documents (manuals, service bulletins, policies, workflow "
    "descriptions, resolved support tickets) for lines that match a regular expression, "
    "case-insensitive, like grep. Returns each matching line with its document id and line "
    f"number, at most {GREP_LIMIT}. The first line of every document is its title."
)
READ_DESCRIPTION = "Return the whole text of one document, by the id that grep_documents prints."


def grep(documents: Sequence[Document], pattern: str, limit: int = GREP_LIMIT) -> str:
    """Every line that matches ``pattern``; an invalid expression is searched as plain text."""
    raise NotImplementedError("grep: Every line that matches ``pattern``; an invalid expression is searched as plain text")


def file_tools(documents: Sequence[Document]) -> list[FunctionTool]:
    raise NotImplementedError("file_tools: not written yet")
