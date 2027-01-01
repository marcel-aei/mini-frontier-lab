"""The switch inside the cluster: at ``DEADLINE`` it takes every GPU workload away.

A session deletes its cluster itself. This is for the session that died: without pods that ask
for a GPU the autoscaler removes the GPU nodes, and only the small nodes wait for the watchdog. The
pod may do two things in its namespace, scale deployments and delete jobs (``deadman.yaml``).
"""

import json
import os
import ssl
import time
import urllib.request
from pathlib import Path

ACCOUNT = Path("/var/run/secrets/kubernetes.io/serviceaccount")


def call(method: str, path: str, body: dict | None = None) -> dict:
    host, port = os.environ["KUBERNETES_SERVICE_HOST"], os.environ["KUBERNETES_SERVICE_PORT"]
    request = urllib.request.Request(
        f"https://{host}:{port}{path}", method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {(ACCOUNT / 'token').read_text()}",
                 "Content-Type": "application/merge-patch+json"},
    )  # fmt: skip
    context = ssl.create_default_context(cafile=str(ACCOUNT / "ca.crt"))
    with urllib.request.urlopen(request, context=context, timeout=30) as r:
        return json.load(r)


def clear(namespace: str) -> list[str]:
    """Every deployment labelled ``lab/gpu`` to zero replicas, every such job deleted."""
    apps, batch = f"/apis/apps/v1/namespaces/{namespace}", f"/apis/batch/v1/namespaces/{namespace}"
    done = []
    for d in call("GET", f"{apps}/deployments?labelSelector=lab%2Fgpu%3Dyes")["items"]:
        name = d["metadata"]["name"]
        call("PATCH", f"{apps}/deployments/{name}", {"spec": {"replicas": 0}})
        done.append(name)
    for j in call("GET", f"{batch}/jobs?labelSelector=lab%2Fgpu%3Dyes")["items"]:
        name = j["metadata"]["name"]
        call("DELETE", f"{batch}/jobs/{name}?propagationPolicy=Background")
        done.append(name)
    return done


if __name__ == "__main__":
    deadline = float(os.environ["DEADLINE"])
    while True:
        if time.time() >= deadline:
            try:
                print("deadline passed, cleared:", clear(os.environ["NAMESPACE"]), flush=True)
            except Exception as e:  # noqa: BLE001  (try again in a minute)
                print("could not clear:", e, flush=True)
        time.sleep(min(60.0, max(1.0, deadline - time.time())))
