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
    raise NotImplementedError


def clear(namespace: str) -> list[str]:
    """Every deployment labelled ``lab/gpu`` to zero replicas, every such job deleted."""
    raise NotImplementedError


if __name__ == "__main__":
    deadline = float(os.environ["DEADLINE"])
    while True:
        if time.time() >= deadline:
            try:
                print("deadline passed, cleared:", clear(os.environ["NAMESPACE"]), flush=True)
            except Exception as e:  # noqa: BLE001  (try again in a minute)
                print("could not clear:", e, flush=True)
        time.sleep(min(60.0, max(1.0, deadline - time.time())))
