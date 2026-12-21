"""A stand-in for the engine: the same HTTP interface, no model and no GPU.

It answers ``/health``, ``/v1/models`` and ``/v1/completions`` (streamed or not) and writes tokens
at the pace of its environment: ``START_SECONDS`` until it is healthy, ``FIRST_SECONDS`` to the
first token, ``STEP_SECONDS`` per further one. The cluster's manifests are rehearsed with it on a
local cluster before a GPU is rented.
"""

import json
import os
import signal
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BORN = time.time()


def setting(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        pass

    def reply(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        ready = time.time() - BORN >= setting("START_SECONDS", 0)
        if self.path == "/health":
            self.reply(200 if ready else 503, {})
        elif self.path == "/v1/models":
            self.reply(200, {"data": [{"id": "customer"}]})
        else:
            self.reply(404, {})

    def do_POST(self) -> None:
        asked = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path != "/v1/completions":
            return self.reply(404, {})
        n, prompt = int(asked.get("max_tokens", 16)), asked["prompt"]
        size = len(prompt) if isinstance(prompt, list) else max(1, len(prompt) // 4)
        usage = {"prompt_tokens": size, "completion_tokens": n}
        time.sleep(setting("FIRST_SECONDS", 0.05))
        step = setting("STEP_SECONDS", 0.005)
        if not asked.get("stream"):
            time.sleep(step * (n - 1))
            return self.reply(200, {"choices": [{"text": " token" * n}], "usage": usage})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "close")
        self.end_headers()
        for i in range(n):
            if i:
                time.sleep(step)
            self.event({"choices": [{"text": " token"}]})
        self.event({"choices": [], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.close_connection = True

    def event(self, body: dict) -> None:
        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
        self.wfile.flush()


if __name__ == "__main__":
    # told to stop it ends at once and drops what is open: the harder case for those around it
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    port = int(os.environ.get("PORT", "8000"))
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()  # noqa: S104
