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
        super().__init__(message)
        self.code, self.message, self.data = code, message, data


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
        return {"name": self.name, "version": self.version}

    def _tool(self, name: str) -> FunctionTool:
        for t in self.tools:
            if t.name == name:
                return t
        raise McpError(INVALID_PARAMS, f"Unknown tool: {name}")

    def handle(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """The response to one JSON-RPC message, or None for a notification."""
        if "id" not in message:
            return None  # notifications such as notifications/initialized need no answer
        try:
            result = self._dispatch(message.get("method", ""), message.get("params") or {})
            return {"jsonrpc": "2.0", "id": message["id"], "result": result}
        except McpError as e:
            error: dict[str, Any] = {"code": e.code, "message": e.message}
            if e.data is not None:
                error["data"] = e.data
            return {"jsonrpc": "2.0", "id": message["id"], "error": error}

    def _dispatch(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "initialize":  # previous revision: a handshake, then plain requests
            return {
                "protocolVersion": LEGACY,
                "capabilities": {"tools": {}},
                "serverInfo": self.info,
                "instructions": self.instructions,
            }
        if method == "ping":
            return {}
        version = params.get("_meta", {}).get(META + "protocolVersion")
        modern = version is not None
        if modern and version != PROTOCOL:
            raise McpError(
                UNSUPPORTED_PROTOCOL_VERSION,
                f"Unsupported protocol version {version}",
                {"supported": [PROTOCOL], "requested": version},
            )
        stamp = {"resultType": "complete", "_meta": {META + "serverInfo": self.info}}
        cache = {"ttlMs": 3_600_000, "cacheScope": "public"}
        if method == "server/discover":
            return {
                **stamp,
                "supportedVersions": [PROTOCOL],
                "capabilities": {"tools": {}},
                "instructions": self.instructions,
                **cache,
            }
        if method == "tools/list":
            tools = [
                {
                    "name": t.tool.name,
                    "description": t.tool.description,
                    "inputSchema": t.tool.input_schema,
                }
                for t in self.tools
            ]
            return {**stamp, "tools": tools, **cache} if modern else {"tools": tools}
        if method == "tools/call":
            tool = self._tool(params.get("name", ""))
            arguments = params.get("arguments") or {}
            self.calls.append((tool.name, arguments))
            try:
                value = tool.fn(**arguments)
                text, is_error = (value if isinstance(value, str) else json.dumps(value)), False
            except Exception as exc:  # noqa: BLE001 - a tool error is a result the model can read
                text, is_error = f"{type(exc).__name__}: {exc}", True
            result = {"content": [{"type": "text", "text": text}], "isError": is_error}
            return {**stamp, **result} if modern else result
        raise McpError(METHOD_NOT_FOUND, f"Method not found: {method}")


def serve_stdio(server: McpServer, stdin: IO[str] = sys.stdin, stdout: IO[str] = sys.stdout):
    """Read one JSON-RPC message per line until stdin closes; write each response as one line.

    Nothing else may go to stdout, so logs go to stderr."""
    for line in stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except json.JSONDecodeError as e:
            response = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": PARSE_ERROR, "message": str(e)},
            }
        else:
            response = server.handle(message)
        if response is not None:
            stdout.write(json.dumps(response, ensure_ascii=False) + "\n")
            stdout.flush()


class McpClient:
    """Starts an MCP server as a subprocess and talks to it over its stdin and stdout."""

    def __init__(self, command: Sequence[str], client_name: str = "lab", cwd: str | None = None):
        self.process = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            encoding="utf-8",
            cwd=cwd,
        )
        self.client_name = client_name
        self.next_id = 0
        self.log: list[tuple[dict, dict]] = []  # every request with its response

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.next_id += 1
        meta = {
            META + "protocolVersion": PROTOCOL,
            META + "clientInfo": {"name": self.client_name, "version": "0.3.0"},
            META + "clientCapabilities": {},
        }
        message = {
            "jsonrpc": "2.0",
            "id": self.next_id,
            "method": method,
            "params": {**(params or {}), "_meta": meta},
        }
        assert self.process.stdin and self.process.stdout
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise ConnectionError("The MCP server closed its output")
        response = json.loads(line)
        self.log.append((message, response))
        if "error" in response:
            e = response["error"]
            raise McpError(e["code"], e["message"], e.get("data"))
        return response["result"]

    def discover(self) -> dict[str, Any]:
        return self.request("server/discover")

    def list_tools(self) -> list[Tool]:
        return [
            Tool(t["name"], t.get("description", ""), t["inputSchema"])
            for t in self.request("tools/list")["tools"]
        ]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        text = "\n".join(c["text"] for c in result["content"] if c.get("type") == "text")
        if result.get("isError"):
            raise RuntimeError(text)  # run_tool_loop turns it into an error result again
        return text

    def function_tools(self) -> list[FunctionTool]:
        """The server's tools as ``FunctionTool``s: ``run_tool_loop`` cannot tell the difference."""
        return [
            FunctionTool(tool, lambda _name=tool.name, **args: self.call_tool(_name, args))
            for tool in self.list_tools()
        ]

    def close(self) -> None:
        """Close stdin, which tells the server to exit, and wait for it."""
        if self.process.stdin:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.process.kill()

    def __enter__(self) -> McpClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
