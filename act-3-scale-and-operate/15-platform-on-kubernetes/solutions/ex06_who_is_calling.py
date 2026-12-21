"""Exercise 15.6: the class comes from who is calling, not from what the caller writes.

Every program of the customer gets a key of its own, and the gateway knows which class each key
stands for. A program can still send a wrong label; it no longer matters.
"""

from __future__ import annotations

import http.client
import json
import threading

from lab.ops.fakes import Door, Place
from lab.ops.pod import gateway

CLASSES = {"key-of-the-shop": "chat", "key-of-the-desk": "agent", "key-of-the-importer": "batch"}


class ByCaller(gateway.Handler):
    """Replaces the label before the gateway reads it. An unknown key gets a class without a rule."""

    def answer_one(self) -> None:
        cls = CLASSES.get(self.headers.get("X-Key", ""), "unknown")
        del self.headers["X-Class"]
        self.headers["X-Class"] = cls
        if cls == "batch":  # nobody pseudonymises batches, so a claim that they are is wrong
            del self.headers["X-Pseudonymised"]
        super().answer_one()


def ask(port: int, key: str, label: str) -> str:
    headers = {"X-Key": key, "X-Class": label, "X-Pseudonymised": "yes", "X-Seconds-Left": "3600"}
    line = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    line.request("POST", "/v1/completions", json.dumps({"prompt": "text"}), headers)
    answer = line.getresponse()
    body = json.loads(answer.read())
    line.close()
    return body["choices"][0]["text"] if answer.status == 200 else body["to"]


if __name__ == "__main__":
    api = Place("api")
    before = Door(None, api)  # no GPU runs
    after = gateway.Server(
        ("127.0.0.1", 0), type("Bound", (ByCaller,), {"gateway": before.gateway})
    )
    threading.Thread(target=after.serve_forever, daemon=True).start()
    ports = {"label": before.server.server_port, "caller": after.server_port}
    ends = {}
    for name, port in ports.items():
        for key in (*CLASSES, "stolen"):
            for label in ("chat", "agent", "batch"):
                ends[name, key, label] = ask(port, key, label)
        moved = [k for (n, k, _), to in ends.items() if n == name and to == "api"]
        print(f"class from the {name}: at the API {moved}")
    assert ends["label", "key-of-the-importer", "chat"] == "api"
    assert all(ends["caller", "key-of-the-importer", x] == "wait" for x in ("chat", "batch"))
    assert all(ends["caller", "stolen", x] == "person" for x in ("chat", "agent", "batch"))
    # and the callers that may use the API still do, whatever they write
    assert all(ends["caller", "key-of-the-shop", x] == "api" for x in ("chat", "batch"))
    after.shutdown()
    before.close(), api.close()
