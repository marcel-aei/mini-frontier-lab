"""One measurement on a rented cluster (chapter 15): create it, measure, delete it.

Called by the workflow *Train on GPU* with the action ``cluster``. ``session`` creates the
cluster of ``lab.ops.cluster``, adds the GPU group only when everything that needs no GPU stands,
runs the plan and deletes the cluster whatever happened. ``down`` is the workflow's last step: it
deletes what a session that was cancelled or crashed left behind.

    python scripts/gpu/cluster.py session --plan k8s-bringup --max-usd 4 --dry-run
    python scripts/gpu/cluster.py down

Settings from the environment, as for ``ctl.py``: NEBIUS_PROJECT_ID, NEBIUS_SUBNET_ID (optional) and
NEBIUS_TOKEN; STORE_BUCKET and the store's variables for the results.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from lab.core import compute, store
from lab.ops import cluster as C
from lab.ops import coldstart, load

ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT / "act-3-scale-and-operate" / "15-platform-on-kubernetes"
QUEUE = ROOT / "act-1-rented-intelligence" / "06-the-first-customer" / "deploy" / "base"
PLANS = {"k8s-bringup": C.ClusterSpec()}
MOST_SECONDS = 5 * 3600  # the workflow's job ends after six hours
SMALLEST = 2400.0  # seconds: a shorter session could not even finish one cold start
RESERVE = 900.0  # seconds kept for taking the cluster down


class Kube:
    """``kubectl`` for one cluster."""

    def __init__(self, config: Path | None = None):
        self.base = ["kubectl"] + ([f"--kubeconfig={config}"] if config else [])

    def __call__(self, *args: str, text: str | None = None, check: bool = True) -> str:
        done = subprocess.run([*self.base, *args], input=text, capture_output=True, text=True)
        if check and done.returncode:
            raise RuntimeError(f"kubectl {' '.join(args)}: {done.stderr.strip()[:800]}")
        return done.stdout

    def get(self, *args: str) -> dict:
        return json.loads(self("get", *args, "-o", "json"))

    def apply(self, folder: Path, replace: dict[str, str] | None = None) -> None:
        text = self("kustomize", "--load-restrictor", "LoadRestrictionsNone", str(folder))
        for old, new in (replace or {}).items():
            if old not in text:
                raise ValueError(f"{old!r} is not in the manifests of {folder}")
            text = text.replace(old, new)
        self("apply", "-f", "-", text=text)


def wait(what: str, ready, end: float, every: float = 2.0):
    """The first true value of ``ready()``, or TimeoutError at ``end``."""
    while time.time() < end:
        with contextlib.suppress(RuntimeError, KeyError, IndexError):
            if got := ready():
                return got
        time.sleep(every)
    raise TimeoutError(what)


def nodes(kube: Kube) -> list[dict]:
    return kube.get("nodes")["items"]


def is_ready(node: dict) -> bool:
    return any(c["type"] == "Ready" and c["status"] == "True" for c in node["status"]["conditions"])


# --- the parts of a session --------------------------------------------------------------------


def install(kube: Kube, folder: Path, deadline: float) -> None:
    """The namespace with the engine at zero replicas and the switch set to ``deadline``."""
    kube.apply(folder, {'DEADLINE: "0"': f'DEADLINE: "{int(deadline)}"'})
    for name in ("deadman", "gateway"):
        kube("-n", "model", "rollout", "status", f"deployment/{name}", "--timeout=180s")


def queue(kube: Kube) -> dict:
    """Chapter 06's manifests on a real cluster for the first time: the ticket queue with an
    account made up here. The agent stays at zero replicas, it has no image yet."""
    begin = time.time()
    kube("apply", "-f", str(QUEUE / "namespace.yaml"))
    kube("-n", "support-agent", "create", "secret", "generic", "ticket-queue-account",
         "--from-literal=username=lab", f"--from-literal=password={secrets.token_urlsafe(24)}")  # fmt: skip
    kube.apply(QUEUE, {"replicas: 2": "replicas: 0"})
    kube("-n", "support-agent", "rollout", "status", "statefulset/ticket-queue", "--timeout=300s")
    listed = kube("-n", "support-agent", "exec", "ticket-queue-0", "--",
                  "rabbitmqctl", "-q", "list_queues", "name", "type", "--formatter", "json")  # fmt: skip
    return {"seconds": round(time.time() - begin, 1), "queues": json.loads(listed)}


def first_token(kube: Kube, end: float) -> float:
    """Unix time at which the engine's first token arrives here, through a forwarded port."""
    port = 18000
    forward = subprocess.Popen([*kube.base, "-n", "model", "port-forward", "service/engine",
                                f"{port}:8000"], stdout=subprocess.DEVNULL)  # fmt: skip
    try:
        body = {"model": "customer", "prompt": "A pump lost pressure.", "max_tokens": 8,
                "stream": True}  # fmt: skip
        while time.time() < end:
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/completions", json.dumps(body).encode(),
                {"Content-Type": "application/json"})  # fmt: skip
            try:
                with urllib.request.urlopen(request, timeout=60) as r:
                    for line in r:
                        if line.startswith(b"data: {"):
                            return time.time()
            except OSError:
                time.sleep(0.2)
        raise TimeoutError("no first token")
    finally:
        forward.terminate()


def one_start(kube: Kube, end: float, watch=lambda: None) -> dict:
    """One replica from nothing to its first token, with what Kubernetes noted on the way.
    ``watch`` raises what makes waiting pointless."""
    before = {n["metadata"]["name"] for n in nodes(kube)}
    asked = time.time()
    kube("-n", "model", "scale", "deployment/engine", "--replicas=1")

    def ready() -> dict | None:
        watch()
        pods = kube.get("-n", "model", "pods", "-l", "app=engine")["items"]
        pod = next(p for p in pods if "deletionTimestamp" not in p["metadata"])
        for c in pod["status"].get("containerStatuses", []):
            if c.get("restartCount", 0) >= 2:
                log = kube(
                    "-n", "model", "logs", pod["metadata"]["name"], "--previous", check=False
                )
                raise SystemExit(f"the engine keeps crashing:\n{log[-3000:]}")
        ok = any(
            c["type"] == "Ready" and c["status"] == "True" for c in pod["status"]["conditions"]
        )
        return pod if ok else None

    try:
        pod = wait("the engine is not ready", ready, end)
    except (TimeoutError, SystemExit) as e:
        print(kube("-n", "model", "describe", "pods", "-l", "app=engine", check=False)[-4000:])
        return {"error": str(e), "seconds": round(time.time() - asked, 1)}
    first = first_token(kube, min(end, time.time() + 120))
    name = pod["metadata"]["name"]
    node = kube.get("node", pod["spec"]["nodeName"])
    events = [
        {
            "at": e.get("lastTimestamp") or e.get("eventTime"),
            "reason": e["reason"],
            "text": e["message"],
        }
        for e in kube.get("-n", "model", "events")["items"]
        if e["involvedObject"].get("name") == name
    ]
    return {
        "seconds": round(first - asked, 1),
        "stages": coldstart.stages(pod, node, asked, first),
        "new_node": node["metadata"]["name"] not in before,
        "node": {"labels": node["metadata"]["labels"], "info": node["status"]["nodeInfo"],
                 "gpus": node["status"]["allocatable"].get("nvidia.com/gpu", "0")},
        "events": events,
        "weights_log": kube("-n", "model", "logs", name, "-c", "weights", check=False)[-2000:],
        "engine_log": kube("-n", "model", "logs", name, "-c", "engine", check=False)[-20000:],
    }  # fmt: skip


def one_stop(kube: Kube, end: float) -> dict:
    """The replica goes; the seconds until its pod and its node are gone as well."""
    begin = time.time()
    kube("-n", "model", "scale", "deployment/engine", "--replicas=0")
    wait("the engine's pod stays",
         lambda: not kube.get("-n", "model", "pods", "-l", "app=engine")["items"], end)  # fmt: skip
    pod = round(time.time() - begin, 1)
    wait(
        "the GPU node stays", lambda: not kube.get("nodes", "-l", "lab/group=gpu")["items"], end, 5
    )
    return {"pod_seconds": pod, "node_seconds": round(time.time() - begin, 1)}


def play(kube: Kube, requests: list, origin: float) -> list[dict]:
    """The load generator's result for every request of ``requests`` (``lab.serve.traffic``)."""
    kube("-n", "model", "scale", "deployment/load", "--replicas=1")
    kube("-n", "model", "rollout", "status", "deployment/load", "--timeout=180s")
    out = kube("-n", "model", "exec", "-i", "deployment/load", "--", "python", "/programs/load.py",
               "http://gateway:8080", text=load.lines(requests, origin))  # fmt: skip
    return [json.loads(x) for x in out.splitlines()]


def bringup(kube: Kube, result: dict, save, end: float, starts: int, watch) -> None:
    """Cold starts from zero GPU nodes, and how long an unused node stays."""
    result["starts"], result["stops"] = [], []
    for _ in range(starts):
        if end - time.time() < 1200:
            result["stopped_early"] = "less than 20 minutes left"
            break
        result["starts"].append(one_start(kube, end, watch))
        save()
        if "error" in result["starts"][-1]:
            break
        result["stops"].append(one_stop(kube, end))
        save()


# --- the session -------------------------------------------------------------------------------


def provider() -> C.Nebius:
    p = compute.from_env("nebius")
    return C.Nebius(p.project, p.call, p.subnet)


def session(a) -> None:
    spec = PLANS[a.plan]
    if wrong := C.check(spec):
        sys.exit("; ".join(wrong))
    room = min(spec.seconds_for(a.max_usd, RESERVE), MOST_SECONDS)
    if room < SMALLEST:
        sys.exit(f"{a.max_usd} USD are too little for {a.plan}: not started")
    run_id = f"{a.plan}-{time.strftime('%Y%m%d-%H%M%S')}"
    end = time.time() + room
    name = compute.instance_name(run_id, end + RESERVE)
    most = spec.usd_per_hour() * (room + RESERVE) / 3600
    summary = (f"run id: {run_id}\ncluster {name} in {spec.region}: measures for at most "
               f"{room / 3600:.2f} h, at most {most:.2f} USD with every node on demand")  # fmt: skip
    print(summary, flush=True)
    if a.dry_run:
        print(json.dumps(C.cluster_body(spec, "PROJECT", name), indent=1))
        for g in spec.groups:
            print(json.dumps(C.group_body(g, "CLUSTER", spec.region), indent=1))
        return
    bucket, out = os.environ.get("STORE_BUCKET", ""), Path(a.out)
    if not bucket:
        sys.exit("STORE_BUCKET is not set: the results would be lost")
    out.mkdir(parents=True, exist_ok=True)
    result: dict = {"run": run_id, "plan": a.plan, "commit": os.environ.get("GITHUB_SHA", ""),
                    "usd_per_hour_at_most": spec.usd_per_hour(), "began": time.time()}  # fmt: skip

    def save() -> None:
        file = out / f"{a.plan}.json"
        file.write_text(json.dumps(result, indent=1) + "\n")
        store.upload(file, f"{bucket}/runs/{run_id}/")

    api, cluster_id = provider(), None
    try:
        cluster_id = api.create(spec, name)
        plane = api.wait_cluster(cluster_id)
        result["control_plane_seconds"] = round(time.time() - result["began"], 1)
        config = out.parent / f"{run_id}.kubeconfig"  # outside of what is uploaded
        C.write_kubeconfig(config, plane, os.environ["NEBIUS_TOKEN"])
        kube = Kube(config)
        kube("version")  # a refused token ends the session before a node is rented
        for g in (g for g in spec.groups if not g.gpu):
            api.add_group(g, cluster_id, spec.region)

        def watch() -> None:
            api.refuse_quota(cluster_id)

        def small_nodes_ready() -> bool:
            watch()
            return sum(map(is_ready, nodes(kube))) >= need

        need = sum(g.least for g in spec.groups if not g.gpu)
        wait("the small nodes are not ready", small_nodes_ready, min(end, time.time() + 1200), 5)
        result["small_nodes_seconds"] = round(time.time() - result["began"], 1)
        result["regions"] = [n["metadata"]["labels"].get("topology.kubernetes.io/region")
                             for n in nodes(kube)]  # fmt: skip
        save()
        if set(result["regions"]) != {spec.region}:
            raise RuntimeError(f"nodes in {result['regions']} instead of {spec.region}")
        install(kube, CHAPTER / "deploy" / "base", end)
        try:  # chapter 06's queue is a finding of its own, not a reason to stop
            result["queue"] = queue(kube)
        except (RuntimeError, ValueError) as e:
            result["queue"] = {"error": str(e)}
        save()
        for g in (g for g in spec.groups if g.gpu):
            api.add_group(g, cluster_id, spec.region)
        bringup(kube, result, save, end, a.starts, watch)
    except BaseException as e:
        result["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        if cluster_id:
            t = time.time()
            api.delete(cluster_id)
            result["delete_seconds"] = round(time.time() - t, 1)
        result["ended"] = time.time()
        save()
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
                f.write(f"```\n{summary}\n{result.get('error', 'finished')}\n```\n")


def down(a) -> None:
    """Delete every cluster of the lab."""
    api = provider()
    for c in api.clusters():
        if c.name.startswith(compute.PREFIX):
            print(f"deleting {c.name} ({c.state})", flush=True)
            api.delete(c.id)
    print("no cluster of the lab is left")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    s = sub.add_parser("session")
    s.add_argument("--plan", required=True, choices=sorted(PLANS))
    s.add_argument("--max-usd", type=float, required=True)
    s.add_argument("--starts", type=int, default=2)
    s.add_argument("--out", default="out")
    s.add_argument("--dry-run", action="store_true")
    sub.add_parser("down")
    a = ap.parse_args()
    {"session": session, "down": down}[a.action](a)


if __name__ == "__main__":
    main()
