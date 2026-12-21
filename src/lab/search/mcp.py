"""An MCP server and client from scratch: JSON-RPC 2.0, one message per line, over stdio.

The Model Context Protocol standardizes how a host (Claude, an IDE, the lab's own tool loop)
finds and calls tools that live in another process. Lesson 01.5 drew the architecture; this
module implements the two ends for tools, without an SDK, in about two hundred lines.

The current revision of the protocol is ``2026-07-28`` and stateless: there is no handshake, every
request carries its protocol version in ``params._meta``, and a client may ask the server what it
supports with ``server/discover``. Hosts that still speak the previous revision, ``2025-11-25``,
open with ``initialize``; the server answers that too, so it works with both.

Spec: https://modelcontextprotocol.io/specification/2026-07-28
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import IO, Any

from lab.clients.base import Tool
from lab.clients.tools import FunctionTool

PROTOCOL = "2026-07-28"
LEGACY = "2025-11-25"
META = "io.modelcontextprotocol/"

# JSON-RPC error codes: standard ones, and the range reserved for MCP.
PARSE_ERROR, METHOD_NOT_FOUND, INVALID_PARAMS = -32700, -32601, -32602
UNSUPPORTED_PROTOCOL_VERSION = -32022


class McpError(Exception):
    def __init__(self, code: int, message: str, data: Any = None):
        raise NotImplementedError("__init__: not written yet")


@dataclass
class McpServer:
    """Serves ``FunctionTool``s. ``handle`` is a pure function of one message, easy to test."""

    tools: Sequence[FunctionTool]
    name: str = "lab-search"
    version: str = "0.3.0"
    instructions: str = ""
    calls: list[tuple[str, dict]] = field(default_factory=list)

    @property
    def info(self) -> dict[str, str]:
        raise NotImplementedError("info: not written yet")

    def _tool(self, name: str) -> FunctionTool:
        raise NotImplementedError("_tool: not written yet")

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """The response to one JSON-RPC message, or None for a notification."""
        raise NotImplementedError("handle: The response to one JSON-RPC message, or None for a notification")

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError("_dispatch: not written yet")


def serve_stdio(server: McpServer, stdin: IO[str] = sys.stdin, stdout: IO[str] = sys.stdout):
    """Read one JSON-RPC message per line until stdin closes; write each response as one line.

    Nothing else may go to stdout, so logs go to stderr."""
    raise NotImplementedError("serve_stdio: Read one JSON-RPC message per line until stdin closes; write each response as one line")


class McpClient:
    """Starts an MCP server as a subprocess and talks to it over its stdin and stdout."""

    def __init__(self, command: Sequence[str], client_name: str = "lab", cwd: str | None = None):
        raise NotImplementedError("__init__: not written yet")

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        raise NotImplementedError("request: not written yet")

    def discover(self) -> dict[str, Any]:
        raise NotImplementedError("discover: not written yet")

    def list_tools(self) -> list[Tool]:
        raise NotImplementedError("list_tools: not written yet")

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        raise NotImplementedError("call_tool: not written yet")

    def function_tools(self) -> list[FunctionTool]:
        """The server's tools as ``FunctionTool``s: ``run_tool_loop`` cannot tell the difference."""
        raise NotImplementedError("function_tools: The server's tools as ``FunctionTool``s: ``run_tool_loop`` cannot tell the difference")

    def close(self) -> None:
        """Close stdin, which tells the server to exit, and wait for it."""
        raise NotImplementedError("close: Close stdin, which tells the server to exit, and wait for it")

    def __enter__(self) -> McpClient:
        raise NotImplementedError("__enter__: not written yet")

    def __exit__(self, *exc) -> None:
        raise NotImplementedError("__exit__: not written yet")
