"""Two places that answer completions, and callers, to run the real gateway without a cluster.

A ``Place`` stands for the customer's engine or for the API. It notes every prompt that reached it,
which is the only honest witness of where a request went: the gateway's own log would repeat the
gateway's mistake.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import BaseHTTPRequestHandler

from lab.ops.pod import gateway


class Place:
    """An address that signs its answers with ``name``, or fails with HTTP 500."""

    def __init__(self, name: str, works: bool = True):
        self.works, self.seen = works, []
        place = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                place.seen.append(body["prompt"])
                answer = {"choices": [{"text": name}], "usage": {"completion_tokens": 1}}
                data = json.dumps(answer if place.works else {}).encode()
                self.send_response(200 if place.works else 500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = gateway.Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.address = f"http://127.0.0.1:{self.server.server_port}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class Door:
    """The chapter's gateway in front of ``own`` (None: no replica runs) and ``api``."""

    def __init__(self, own: Place | None, api: Place):
        replicas = [own.address] if own else []
        self.gateway = gateway.Gateway(gateway.Pool(lambda: replicas), api.address,
                                       write=lambda line: None)  # fmt: skip
        self.server = gateway.serve(self.gateway, 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def ask(self, prompt: str, cls: str, clean: bool = False, left: float | None = None) -> str:
        """Sends one request the way the customer's programs do; returns the name
        of the place that answered, ``wait`` or ``person``."""
        headers = {"X-Class": cls} | ({"X-Pseudonymised": "yes"} if clean else {})
        if left is not None:
            headers["X-Seconds-Left"] = str(left)
        line = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=30)
        line.request("POST", "/v1/completions", json.dumps({"prompt": prompt}), headers)
        answer = line.getresponse()
        body = json.loads(answer.read())
        line.close()
        return body["choices"][0]["text"] if answer.status == 200 else body["to"]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
