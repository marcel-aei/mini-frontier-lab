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
    try:
        regex = re.compile(pattern, re.I)
    except re.error:
        regex = re.compile(re.escape(pattern), re.I)
    hits = [
        f"[{d.id}, line {n}] {line}"
        for d in documents
        for n, line in enumerate(d.text.splitlines(), 1)
        if line and regex.search(line)
    ]
    if not hits:
        return "No matching lines."
    more = len(hits) - limit
    return "\n".join(hits[:limit]) + (f"\n... {more} more matching lines" if more > 0 else "")


def file_tools(documents: Sequence[Document]) -> list[FunctionTool]:
    by_id = {d.id: d for d in documents}

    @function_tool(
        "grep_documents",
        GREP_DESCRIPTION,
        {"pattern": {"type": "string", "description": "A regular expression, e.g. E-417"}},
    )
    def grep_documents(pattern: str) -> str:
        return grep(documents, pattern)

    @function_tool(
        "read_document",
        READ_DESCRIPTION,
        {"document_id": {"type": "string", "description": "The id, e.g. manual-HP6-AUR"}},
    )
    def read_document(document_id: str) -> str:
        if document_id not in by_id:
            return f"No document {document_id!r}. Use an id that grep_documents prints."
        return by_id[document_id].text

    return [grep_documents, read_document]
