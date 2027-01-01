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
import base64
import contextlib
import json
import lzma
import os
import secrets
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from pathlib import Path

from lab.core import compute, store
from lab.core.cost import machine_price
from lab.ops import cluster as C
from lab.ops import coldstart, load
from lab.serve import traffic

ROOT = Path(__file__).resolve().parents[2]
CHAPTER = ROOT / "act-3-scale-and-operate" / "15-platform-on-kubernetes"
QUEUE = ROOT / "act-1-rented-intelligence" / "06-the-first-customer" / "deploy" / "base"
MOST_SECONDS = 4.5 * 3600
JOB_SECONDS = 330 * 60  # the workflow's job ends after 345 minutes
SMALLEST = 2400.0  # seconds: a shorter session could not even finish one cold start
START_AT_MOST = 3600.0  # seconds: an engine that is not ready by then will not be
RESERVE = 900.0  # seconds kept for taking the cluster down
WORK = "/work"  # where the load generator keeps its files in its pod
PLAYER = "python /programs/load.py http://gateway:8080"
BROKEN = ("connection reset", "connection refused", "error reading from error stream", "EOF",
          "TLS handshake timeout", "i/o timeout", "unable to connect to the server",
          "http2: client connection lost", "error dialing backend", "etcdserver")  # fmt: skip


class Kube:
    """``kubectl`` for one cluster."""

    def __init__(self, config: Path | None = None):
        self.base = ["kubectl"] + ([f"--kubeconfig={config}"] if config else [])

    def __call__(self, *args: str, text: str | None = None, check: bool = True,
                 seconds: float | None = 300) -> str:  # fmt: skip
        """A command that hangs would keep the rented nodes: after ``seconds`` it has failed.
        ``rollout status`` takes as long as it is told to. A connection that breaks is tried again,
        except where a second time would do something else than the first."""
        if "status" in args:
            seconds = None
        once = "create" in args or "delete" in args
        for pause in (0,) if once else (2, 10, 30, 0):
            try:
                done = subprocess.run([*self.base, *args], input=text, capture_output=True, text=True,
                                      timeout=seconds)  # fmt: skip
            except subprocess.TimeoutExpired as e:
                raise RuntimeError(f"kubectl {' '.join(args)}: no answer in {seconds:.0f} s") from e
            broke = done.returncode and any(b.lower() in done.stderr.lower() for b in BROKEN)
            if not (broke and check and pause):
                break
            say(
                f"the connection to the cluster broke, again in {pause} s: kubectl {' '.join(args)[:80]}"
            )
            time.sleep(pause)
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


def say(text: str) -> None:
    print(time.strftime("%H:%M:%S", time.gmtime()), text, flush=True)


@contextlib.contextmanager
def no_longer_than(seconds: float):
    """Raises TimeoutError in the block after ``seconds``, whatever it is waiting for: the last
    guard of the budget, behind the checks between the steps."""

    def ring(*_) -> None:
        raise TimeoutError("the session's time is over")

    before = signal.signal(signal.SIGALRM, ring)
    signal.alarm(max(1, int(seconds)))
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, before)


def nodes(kube: Kube) -> list[dict]:
    return kube.get("nodes")["items"]


def is_ready(node: dict) -> bool:
    return any(c["type"] == "Ready" and c["status"] == "True" for c in node["status"]["conditions"])


# --- the parts of a session --------------------------------------------------------------------


def install(kube: Kube, folder: Path, deadline: float) -> None:
    """The namespace with the engine at zero replicas and the switch set to ``deadline``."""
    kube.apply(folder, {'DEADLINE: "0"': f'DEADLINE: "{int(deadline)}"'})
    packed = base64.b64encode(load.pack()).decode()
    recorded = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "recorded", "namespace": "model"},
                "binaryData": {"conversations.xz": packed}}  # fmt: skip
    kube("apply", "-f", "-", text=json.dumps(recorded))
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


class Watch:
    """Looks at the provider's side while a session waits for GPU nodes: raises what makes waiting
    pointless. Without ``api`` (on the local cluster of the rehearsal) it does nothing."""

    REFUSALS = (
        4  # so often in one wait the provider may have no machine free; a try takes 5 to 10 min
    )
    EVERY = 20.0  # seconds between two looks

    def __init__(self, api=None, cluster_id: str = ""):
        self.api, self.cluster_id, self.told = api, cluster_id, set()
        self.begin()

    def begin(self) -> None:
        """A wait for GPU nodes starts now."""
        self.before, self.looked = None, 0.0

    def gpu_group(self) -> dict | None:
        groups = self.api.groups(self.cluster_id) if self.api else []
        return next((g for g in groups if g["metadata"]["name"] == "gpu"), None)

    def tell(self, group: dict) -> None:
        """Every new event of the group and every change of its node counts goes to the log: the
        provider's own words on why a node does not come."""
        status = group.get("status", {})
        lines = [f"GPU group: {status.get('state')}, wants {status.get('targetNodeCount', 0)}, "
                 f"has {status.get('nodeCount', 0)}, ready {status.get('readyNodeCount', 0)}"]  # fmt: skip
        for event in status.get("events", []):
            last = event.get("lastOccurrence", event)
            error = last.get("error", {})
            text = error.get("message") or last.get("message", "")
            if error.get("details"):
                text += f" {json.dumps(error['details'])}"
            lines.append(f"GPU group: {last.get('level')} {last.get('code', '')} {text}"[:800])
        for line in lines:
            if line not in self.told:
                say(line)
        self.told = self.told.difference(x for x in self.told if ", wants " in x) | set(lines)

    def __call__(self) -> None:
        if not self.api or time.time() - self.looked < self.EVERY:
            return
        self.looked = time.time()
        with contextlib.suppress(urllib.error.URLError):  # no answer: look again later
            self.api.refuse_quota(self.cluster_id)
            if group := self.gpu_group():
                self.tell(group)
            refused = self.api.refusals(self.cluster_id)
            if self.before is None:
                self.before = refused
            if refused - self.before >= self.REFUSALS:
                raise C.NoCapacity(f"no GPU node after {refused - self.before} attempts: "
                                   "the provider has no free machine of this kind")  # fmt: skip


def pod_state(pod: dict | None) -> str:
    """What a pod is waiting for, in one line."""
    if not pod:
        return "no pod"
    status, waits = pod.get("status", {}), []
    for c in status.get("conditions", []):
        if c["type"] == "PodScheduled" and c["status"] != "True":
            waits.append(f"{c.get('reason')}: {c.get('message', '')[:300]}")
    for c in status.get("initContainerStatuses", []) + status.get("containerStatuses", []):
        name, state = next(iter(c.get("state", {}).items()), ("unknown", {}))
        waits.append(f"{c['name']} {name} {state.get('reason', '')} x{c.get('restartCount', 0)}")
    return f"{status.get('phase')}; " + "; ".join(waits)


def snapshot(kube: Kube, watch: Watch) -> dict:
    """Everything that explains an engine that does not start. A part that cannot be read is
    recorded as such: the others may still tell."""

    def pods() -> list:
        found = kube.get("-n", "model", "pods", "-l", "app=engine")["items"]
        return [{"state": pod_state(p), "status": p["status"]} for p in found]

    def events() -> list:
        found = kube.get("-n", "model", "events")["items"]
        return [{"at": e.get("lastTimestamp") or e.get("eventTime"), "reason": e["reason"],
                 "object": e["involvedObject"].get("name"), "text": e["message"][:500]}
                for e in found][-60:]  # fmt: skip

    def seen() -> list:
        return [{"name": n["metadata"]["name"], "labels": n["metadata"]["labels"], "ready": is_ready(n),
                 "taints": n["spec"].get("taints", []), "allocatable": n["status"]["allocatable"]}
                for n in nodes(kube)]  # fmt: skip

    def logs(container: str) -> str:
        return kube("-n", "model", "logs", "deployment/engine", "-c", container)[-5000:]

    parts = {"pods": pods, "events": events, "nodes": seen, "group": watch.gpu_group,
             "autoscaler": lambda: kube.get("-n", "kube-system", "configmap", "cluster-autoscaler-status")["data"],
             "weights_log": lambda: logs("weights"), "engine_log": lambda: logs("engine")}  # fmt: skip
    out = {}
    for name, part in parts.items():
        try:
            out[name] = part()
        except (RuntimeError, KeyError, ValueError, urllib.error.URLError) as e:
            out[name] = f"not read: {e}"[:500]
    return out


def one_start(kube: Kube, end: float, watch: Watch | None = None, order=None,
              restarts: int = 0) -> dict:  # fmt: skip
    """One replica from ``order`` (default: one more replica) to its first token, with what
    Kubernetes noted on the way, or with a snapshot of the cluster if it does not come. After an
    order that restarts the engine in its pod, ``restarts`` is the count that proves it."""
    watch, told = watch or Watch(), ""
    watch.begin()
    before = {n["metadata"]["name"] for n in nodes(kube)}
    asked = time.time()
    if order:
        order()
    else:
        kube("-n", "model", "scale", "deployment/engine", "--replicas=1")

    def ready() -> dict | None:
        nonlocal told
        watch()
        pods = kube.get("-n", "model", "pods", "-l", "app=engine")["items"]
        pod = next((p for p in pods if "deletionTimestamp" not in p["metadata"]), None)
        if (state := pod_state(pod)) != told:
            say(f"engine: {state}")
            told = state
        if not pod:
            return None
        status = pod["status"]
        for c in status.get("initContainerStatuses", []) + status.get("containerStatuses", []):
            if c.get("restartCount", 0) >= 2:
                log = kube("-n", "model", "logs", pod["metadata"]["name"], "-c", c["name"],
                           "--previous", check=False)  # fmt: skip
                raise SystemExit(f"{c['name']} keeps crashing:\n{log[-3000:]}")
        ok = any(
            c["type"] == "Ready" and c["status"] == "True" for c in pod["status"]["conditions"]
        )
        done = [c.get("restartCount", 0) for c in status.get("containerStatuses", [])]
        return pod if ok and min(done, default=0) >= restarts else None

    try:
        pod = wait("the engine is not ready", ready, min(end, asked + START_AT_MOST))
    except (TimeoutError, SystemExit) as e:
        say(str(e))
        return {"error": str(e), "seconds": round(time.time() - asked, 1),
                "snapshot": snapshot(kube, watch)}  # fmt: skip
    first = first_token(kube, min(end, time.time() + 120))
    say(f"first token after {first - asked:.0f} s")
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
    say(f"the engine's pod is gone after {pod:.0f} s")
    wait(
        "the GPU node stays", lambda: not kube.get("nodes", "-l", "lab/group=gpu")["items"], end, 5
    )
    return {"pod_seconds": pod, "node_seconds": round(time.time() - begin, 1)}


def play(kube: Kube, requests: list, origin: float, shift: int = 0) -> list[dict]:
    """The load generator's result for every request of ``requests`` (``lab.serve.traffic``).

    The program runs by itself in its pod and writes to a file there; this side only looks whether it
    has ended. A session of half an hour once lost everything because one connection, held open for
    the whole load, carried the results (20261231-180027)."""
    kube("-n", "model", "scale", "deployment/load", "--replicas=1")
    kube("-n", "model", "rollout", "status", "deployment/load", "--timeout=180s")
    here = f"{WORK}/{time.time_ns()}"

    def sh(script: str, **more) -> str:
        return kube("-n", "model", "exec", *(["-i"] if "text" in more else []), "deployment/load",
                    "--", "sh", "-c", script, **more)  # fmt: skip

    sh(f"mkdir -p {here} && cat > {here}/in", text=load.lines(requests, origin, shift))
    # begun once, however often this command has to be repeated
    sh(f"cd {here} && mkdir begun 2>/dev/null || exit 0; "
       f"({PLAYER} < in > out 2> err; echo $? > code; mv code ended) < /dev/null > /dev/null 2>&1 &")  # fmt: skip

    def ended() -> str:
        return sh(f"[ -d {here} ] || echo lost; cat {here}/ended 2>/dev/null || true").strip()

    longest = max(r.arrival for r in requests) - origin + 1800
    code = wait("the load does not end", ended, time.time() + longest, 5)
    if code != "0":
        raise RuntimeError(
            f"the load generator failed ({code}): {sh(f'tail -c 800 {here}/err || true')}"
        )
    count = int(sh(f"wc -l < {here}/out"))
    for _ in range(3):  # a long file may arrive cut off without an error
        rows = sh(f"cat {here}/out").splitlines()
        if len(rows) == count:
            sh(f"rm -r {here}")
            return [json.loads(x) for x in rows]
    raise RuntimeError(f"{len(rows)} of {count} results arrived")


def night(kube: Kube, requests: list, name: str, end: float, watch,
          shift: int = 0) -> dict:  # fmt: skip
    """One run of the night's job over the batches among ``requests``: its own summary, and when the
    engine's pod and the GPU node were gone after it."""
    work = {"apiVersion": "v1", "kind": "ConfigMap", "metadata": {"name": "night-work", "namespace": "model"},
            "data": {"requests.jsonl": load.night_work(requests, shift)}}  # fmt: skip
    kube("apply", "-f", "-", text=json.dumps(work))
    begin = time.time()
    watch.begin()
    kube("-n", "model", "create", "job", name, "--from=cronjob/night")

    def ended() -> dict | None:
        watch()
        status = kube.get("-n", "model", "job", name)["status"]
        if status.get("failed"):
            raise SystemExit(kube("-n", "model", "logs", f"job/{name}", check=False)[-3000:])
        return status if status.get("succeeded") else None

    wait("the night's job does not end", ended, end)
    log = kube("-n", "model", "logs", f"job/{name}").strip().splitlines()[-1]
    out = {"summary": json.loads(log), "job_seconds": round(time.time() - begin, 1)}
    return out | {"stop": one_stop(kube, end), "seconds": round(time.time() - begin, 1)}


def engines(kube: Kube, count: int, end: float, watch) -> None:
    """``count`` replicas of the engine, ready and known to the gateway."""
    watch.begin()
    kube("-n", "model", "scale", "deployment/engine", f"--replicas={count}")

    def ready() -> bool:
        watch()
        return (
            kube.get("-n", "model", "deployment", "engine")["status"].get("readyReplicas") == count
        )

    wait(f"{count} engines are not ready", ready, min(end, time.time() + START_AT_MOST), 5)
    time.sleep(35)  # the cluster's names are cached for up to 30 seconds


@contextlib.contextmanager
def gateway_lines(kube: Kube):
    """The lines the gateway writes about requests while the block runs, in a list that is filled
    when it ends. They are followed as they come: a node keeps only the last ten megabytes."""
    pods = kube.get("-n", "model", "pods", "-l", "app=gateway,pod-template-hash")["items"]
    # one that is being replaced may still be there
    (name,) = [p["metadata"]["name"] for p in pods if "deletionTimestamp" not in p["metadata"]]
    lines: list[dict] = []
    with tempfile.TemporaryFile("w+") as f:
        follow, over = [], threading.Event()

        def keep_following() -> None:  # a connection that breaks must not end the record
            since = "--tail=0"
            while not over.is_set():
                began = time.time()
                follow[:] = [subprocess.Popen(
                    [*kube.base, "-n", "model", "logs", "-f", since, name], stdout=f)]  # fmt: skip
                follow[0].wait()
                if not over.wait(1):
                    # everything since the broken one began: lines that come twice are dropped below
                    since = f"--since={time.time() - began + 5:.0f}s"
                    say("the gateway's log broke off: following it again")

        side = threading.Thread(target=keep_following, daemon=True)
        side.start()
        time.sleep(2)
        try:
            yield lines
        finally:
            time.sleep(3)
            over.set()
            follow[0].terminate()
            side.join()
            f.seek(0)
            for x in dict.fromkeys(f):
                with contextlib.suppress(ValueError):  # half a line, where the connection broke
                    lines.append(json.loads(x))


def loaded(kube: Kube, scale: float, seconds: float = 300.0, shift: int = 0,
           classes=traffic.CLASSES, start: float | None = None) -> dict:  # fmt: skip
    """A window of the peak hour at ``scale`` times the customer's load, played in real time. The
    lessons draw the same requests again from ``scale`` and ``seconds``."""
    start = PEAK if start is None else start  # hour of the day
    asked = peak(scale, seconds, classes, start)
    with gateway_lines(kube) as lines:
        begin = time.time()
        rows = play(kube, asked, start * 3600, shift)
    return {"scale": scale, "window": seconds, "start": start, "classes": list(classes), "began": begin,
            "requests": rows, "gateway": lines}  # fmt: skip


def peak(scale: float, seconds: float, classes=traffic.CLASSES, start: float = 10.0) -> list:
    return traffic.day(LOAD_SEED, scale, (start, start + seconds / 3600), classes)


PEAK, LOAD_SEED = 10.0, 15


def nights(kube: Kube, result: dict, save, end: float, a, watch) -> None:
    """One working day's batches, ``--times`` nights in a row, each from zero GPUs back to zero."""
    result["nights"] = []
    day = traffic.day(LOAD_SEED, classes=("batch",))
    for i in range(a.times):
        if end - time.time() < 2400:
            result["stopped_early"] = "less than 40 minutes left"
            break
        with gateway_lines(kube) as lines:
            row = night(kube, day, f"night-{i + 1}", end, watch, shift=1000 * i)
        result["nights"].append(row | {"gateway": lines})
        save()


def loads(kube: Kube, result: dict, save, end: float, a, watch) -> None:
    """One replica at growing loads: the largest at which every class keeps its objective."""
    engines(kube, 1, end, watch)
    loaded(kube, 8, 60, shift=7)  # everything once, so that nothing is compiled while measuring
    result["loads"] = []
    for i, scale in enumerate(map(float, a.scales.split(","))):
        if end - time.time() < 600:
            result["stopped_early"] = f"before the load x{scale:g}"
            break
        result["loads"].append(loaded(kube, scale, shift=1000 * (i + 1)))
        save()


def routes(kube: Kube, result: dict, save, end: float, a, watch) -> None:
    """Two replicas and the same loads with several ways of choosing one, in the order A B B A."""
    engines(kube, 2, end, watch)
    loaded(kube, 8, 60, shift=7)
    result["loads"] = []
    order = [(p, s) for s in map(float, a.scales.split(",")) for p in a.picks.split(",")]
    for i, (pick, scale) in enumerate(order):
        if end - time.time() < 600:
            result["stopped_early"] = f"before {pick} at x{scale:g}"
            break
        kube("-n", "model", "set", "env", "deployment/gateway", f"PICK={pick}")
        kube("-n", "model", "rollout", "status", "deployment/gateway", "--timeout=180s")
        time.sleep(5)
        # the same requests with other tokens, so that no run finds the one before in the cache
        result["loads"].append({"pick": pick, **loaded(kube, scale, shift=1000 * (i + 1))})
        save()


def under_load(kube: Kube, scale: float, seconds: float, shift: int, events: list, start=None,
               classes=traffic.CLASSES) -> dict:  # fmt: skip
    """A load during which something happens: ``events`` are (second, name, function). The unix
    time at which each began and ended is part of the result."""
    marks, began = [], time.time()

    def happen() -> None:
        for at, name, do in events:
            time.sleep(max(0.0, began + at - time.time()))
            mark = {"name": name, "began": time.time()}
            marks.append(mark)
            try:
                do()
            except Exception as e:  # noqa: BLE001  (the load goes on, the result says it)
                mark["error"] = str(e)[:500]
            mark["ended"] = time.time()

    side = threading.Thread(target=happen)
    side.start()
    out = loaded(kube, scale, seconds, shift, classes, start)
    side.join()
    return {**out, "events": marks}


def scaling(kube: Kube, result: dict, save, end: float, a, watch) -> None:
    """The morning (08:51 to 09:24, the load more than doubles at nine) with the autoscaler and one,
    then two replicas at least; two are the most."""
    result["loads"] = []
    scale = float(a.scales.split(",")[-1])
    for i, least in enumerate((1, 2)):
        if end - time.time() < a.window + 900:
            result["stopped_early"] = f"before the run with at least {least}"
            break
        engines(kube, least, end, watch)
        loaded(kube, 8, 60, shift=7 + i)
        kube("-n", "model", "set", "env", "deployment/scaler", f"LEAST={least}", "MOST=2")
        kube("-n", "model", "scale", "deployment/scaler", "--replicas=1")
        got = loaded(kube, scale, a.window, shift=1000 * (i + 1), start=8.85)
        looks = kube("-n", "model", "logs", "deployment/scaler", "--tail=-1").splitlines()
        kube("-n", "model", "scale", "deployment/scaler", "--replicas=0")
        pods = kube.get("-n", "model", "pods", "-l", "app=engine")["items"]
        ready = [{"name": p["metadata"]["name"], "created": p["metadata"]["creationTimestamp"],
                  "conditions": p["status"].get("conditions", [])} for p in pods]  # fmt: skip
        result["loads"].append({"least": least, **got, "looks": [json.loads(x) for x in looks],
                                "engines": ready})  # fmt: skip
        save()


def rollouts(kube: Kube, result: dict, save, end: float, a, watch) -> None:
    """Two replicas get a new version and then the old one back while the load goes on: first with
    an engine that stops as soon as it is told to, then with the pause of the manifest."""
    engines(kube, 2, end, watch)
    loaded(kube, 8, 60, shift=7)
    result["loads"], scale = [], float(a.scales.split(",")[0])
    engine = kube.get("-n", "model", "deployment", "engine")["spec"]["template"]["spec"]
    lifecycle = engine["containers"][0]["lifecycle"]

    def pause(value: dict | None) -> None:
        at = {"path": "/spec/template/spec/containers/0/lifecycle"}
        change = {"op": "add", "value": value} if value else {"op": "remove"}
        patch = json.dumps([at | change])
        kube("-n", "model", "patch", "deployment/engine", "--type=json", "-p", patch)
        status()
        time.sleep(35)

    def status() -> None:
        kube("-n", "model", "rollout", "status", "deployment/engine", "--timeout=1500s")

    def new() -> None:
        kube(
            "-n",
            "model",
            "set",
            "env",
            "deployment/engine",
            "-c",
            "engine",
            f"VERSION={time.time():.0f}",
        )
        status()

    def back() -> None:
        kube("-n", "model", "rollout", "undo", "deployment/engine")
        status()

    for i, drained in enumerate((False, True)):
        if end - time.time() < a.window + 900:
            result["stopped_early"] = f"before drained={drained}"
            break
        pause(lifecycle if drained else None)
        got = under_load(
            kube, scale, a.window, 1000 * (i + 1), [(30, "new", new), (0, "back", back)]
        )
        result["loads"].append({"drained": drained, **got})
        save()


def drills(kube: Kube, result: dict, save, end: float, a, watch) -> None:
    """The API is gone for three minutes, then a replica is killed, and both again. The API is a
    stand-in. The first run (20261230-154244) had a gateway that waited for a connection as long as
    the system lets it, and compared two retry budgets instead."""
    kube.apply(CHAPTER / "deploy" / "drill")
    kube("-n", "model", "set", "env", "deployment/gateway", "API_BASE=http://api:8000")
    engines(kube, 2, end, watch)
    loaded(kube, 8, 60, shift=7)
    result["loads"], scale = [], float(a.scales.split(",")[0])

    def kill() -> None:
        pods = kube.get("-n", "model", "pods", "-l", "app=engine")["items"]
        kube(
            "-n",
            "model",
            "delete",
            "pod",
            pods[0]["metadata"]["name"],
            "--force",
            "--grace-period=0",
        )

        def ready() -> bool:
            status = kube.get("-n", "model", "deployment", "engine")["status"]
            return status.get("readyReplicas") == 2

        wait("the replica does not come back", ready, end)

    def api_off() -> None:
        kube("-n", "model", "scale", "deployment/api", "--replicas=0")
        time.sleep(a.window / 4)
        kube("-n", "model", "scale", "deployment/api", "--replicas=1")
        kube("-n", "model", "rollout", "status", "deployment/api", "--timeout=120s")

    kube("-n", "model", "set", "env", "deployment/gateway", f"CONNECT_SECONDS={a.connect}")
    kube("-n", "model", "rollout", "status", "deployment/gateway", "--timeout=180s")
    for i, (name, event) in enumerate([("api", api_off), ("replica", kill)] * 2):
        if end - time.time() < a.window + 600:
            result["stopped_early"] = f"before {name}"
            break
        time.sleep(5)
        got = under_load(kube, scale, a.window, 1000 * (i + 1), [(a.window / 4, name, event)])
        result["loads"].append({"drill": name, "connect_seconds": a.connect, **got})
        save()


def bringup(kube: Kube, result: dict, save, end: float, a, watch) -> None:
    """Cold starts from zero GPU nodes, and how long an unused node stays."""
    result["starts"], result["stops"] = [], []
    for _ in range(a.starts):
        if end - time.time() < 1200:
            result["stopped_early"] = "less than 20 minutes left"
            break
        result["starts"].append(one_start(kube, end, watch))
        save()
        if "error" in result["starts"][-1]:
            raise RuntimeError(result["starts"][-1]["error"])
        result["stops"].append(one_stop(kube, end))
        save()


def starts(kube: Kube, result: dict, save, end: float, a, watch) -> None:
    """What shortens a start. Each round: from no GPU node, with an image whose layers come in
    parallel; then a new pod on the same node, which finds the image there; then the engine
    restarted in its pod, which finds the weights and its own compiled kernels there as well."""

    def new_pod() -> None:
        kube("-n", "model", "delete", "pod", "-l", "app=engine", "--wait=false")

    def restart() -> None:
        kube("-n", "model", "exec", "deployment/engine", "-c", "engine", "--", "sh", "-c", "kill 1")

    result["starts"], result["stops"] = [], []
    for _ in range(a.starts):
        if end - time.time() < 2400:
            result["stopped_early"] = "less than 40 minutes left"
            break
        for found, order, restarts in (("nothing", None, 0), ("image", new_pod, 0),
                                       ("image, weights, kernels", restart, 1)):  # fmt: skip
            say(f"a start that finds {found}")
            row = one_start(kube, end, watch, order, restarts)
            result["starts"].append({"found": found, **row})
            save()
            if "error" in row:
                raise RuntimeError(row["error"])
        result["stops"].append(one_stop(kube, end))
        save()


def parallel_pull() -> C.ClusterSpec:
    small, gpu = C.ClusterSpec().groups
    return C.ClusterSpec(groups=(small, replace(gpu, pull="PARALLEL")))


def with_load(gpus: int) -> C.ClusterSpec:
    """The cluster of the measurements under load: the generator gets a node of its own."""
    small, gpu = parallel_pull().groups  # the quicker start of lesson 15.4
    generator = C.Group("load", "cpu-d3/8vcpu-32gb", 1, 1)
    return C.ClusterSpec(groups=(small, generator, replace(gpu, most=gpus)))


PLANS = {
    "k8s-bringup": (C.ClusterSpec(), bringup),
    "k8s-start": (parallel_pull(), starts),
    "k8s-night": (C.ClusterSpec(), nights),
    "k8s-load": (with_load(1), loads),
    "k8s-route": (with_load(2), routes),
    "k8s-scale": (with_load(2), scaling),  # a third node would need a fifth public address,
    # and two cards keep the objectives at 64 times the load (lesson 15.7)
    "k8s-rollout": (with_load(2), rollouts),
    "k8s-drill": (with_load(2), drills),
}


# the morning's step at nine and half an hour after it; a rollout there and back; an outage and after
WINDOWS = {"k8s-scale": 2000.0, "k8s-rollout": 1500.0, "k8s-drill": 720.0}


# --- the session -------------------------------------------------------------------------------


def provider() -> C.Nebius:
    p = compute.from_env("nebius")
    return C.Nebius(p.project, p.call, p.subnet)


def with_gpu(spec: C.ClusterSpec, machine: str, preemptible: bool) -> C.ClusterSpec:
    return replace(spec, groups=tuple(
        replace(g, machine=machine, preemptible=preemptible) if g.gpu else g for g in spec.groups))  # fmt: skip


def free_machine(api, region: str, hosts: list[str], need: int, preemptible: bool, until: float,
                 every: float = 120.0) -> str:  # fmt: skip
    """The first of ``hosts`` of which the provider has ``need`` machines free. Looks again until
    ``until``: nothing is rented yet, so this wait costs nothing. If the provider does not tell,
    the first one is tried."""
    kind, told = "preemptible" if preemptible else "on demand", ""
    while True:
        try:
            advice = api.advice(region)
        except (RuntimeError, KeyError, urllib.error.URLError) as e:
            say(f"the provider does not say what is free ({str(e)[:300]}): trying {hosts[0]}")
            return hosts[0]
        rows = {h: advice.get(h, {}) for h in hosts}
        if (line := "; ".join(f"{h}: {r}" for h, r in rows.items())) != told:
            say(f"free now: {line}; needed: {need} {kind}")
            told = line
        for h, row in rows.items():
            if row.get(kind, 0) >= need:
                return h
        if time.time() + every > until:
            raise SystemExit(f"no {need} machines free ({kind}): nothing was rented")
        time.sleep(every)


def session(a) -> None:
    spec, measure = PLANS[a.plan]
    # the dearest host sets the time that the money allows, whichever is free later
    hosts = sorted(C.L40S_HOSTS.values() if a.host == "any" else [C.L40S_HOSTS[a.host]],
                   key=machine_price, reverse=True)  # fmt: skip
    spec = with_gpu(spec, hosts[0], a.preemptible)
    a.window = a.window or WINDOWS.get(a.plan, 0.0)
    if wrong := C.check(spec):
        sys.exit("; ".join(wrong))
    room = min(spec.seconds_for(a.max_usd, RESERVE), MOST_SECONDS)
    if room < SMALLEST:
        sys.exit(f"{a.max_usd} USD are too little for {a.plan}: not started")
    if not a.dry_run:
        need = sum(g.most for g in spec.groups if g.gpu)
        wait_at_most = min(a.wait * 60, JOB_SECONDS - room - RESERVE)
        machine = free_machine(provider(), spec.region, hosts, need, a.preemptible,
                               time.time() + wait_at_most)  # fmt: skip
        spec = with_gpu(spec, machine, a.preemptible)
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
    result: dict = {"run": run_id, "plan": a.plan, "gpu_machine": machine, "preemptible": a.preemptible, "commit": os.environ.get("GITHUB_SHA", ""),
                    "usd_per_hour_at_most": spec.usd_per_hour(), "began": time.time()}  # fmt: skip

    def save() -> None:
        parts = {k: len(v) for k, v in result.items() if isinstance(v, list)}
        say(f"saved: {parts} {result.get('error', '')}")
        file = out / f"{a.plan}.json.xz"  # read again by lab.ops.examples.gpu
        file.write_bytes(lzma.compress(json.dumps(result, separators=(",", ":")).encode()))
        store.upload(file, f"{bucket}/runs/{run_id}/")

    api, cluster_id = provider(), None
    try:
        with no_longer_than(end - time.time() + 60):
            cluster_id = api.create(spec, name)
            say(f"cluster {cluster_id} ordered")
            plane = api.wait_cluster(cluster_id)
            result["control_plane_seconds"] = round(time.time() - result["began"], 1)
            config = out.parent / f"{run_id}.kubeconfig"  # outside of what is uploaded
            C.write_kubeconfig(config, plane, os.environ["NEBIUS_TOKEN"])
            kube = Kube(config)
            kube("version")  # a refused token ends the session before a node is rented
            for g in (g for g in spec.groups if not g.gpu):
                api.add_group(g, cluster_id, spec.region)

            watch = Watch(api, cluster_id)

            def small_nodes_ready() -> bool:
                watch()
                return sum(map(is_ready, nodes(kube))) >= need

            need = sum(g.least for g in spec.groups if not g.gpu)
            wait(
                "the small nodes are not ready", small_nodes_ready, min(end, time.time() + 1200), 5
            )
            say("the small nodes are ready")
            result["small_nodes_seconds"] = round(time.time() - result["began"], 1)
            result["regions"] = [n["metadata"]["labels"].get("topology.kubernetes.io/region")
                                 for n in nodes(kube)]  # fmt: skip
            save()
            if set(result["regions"]) != {spec.region}:
                raise RuntimeError(f"nodes in {result['regions']} instead of {spec.region}")
            install(kube, CHAPTER / "deploy" / "base", end + 300)  # after the session's own end
            try:  # chapter 06's queue is a finding of its own, not a reason to stop
                result["queue"] = queue(kube)
            except (RuntimeError, ValueError) as e:
                result["queue"] = {"error": str(e)}
            save()
            for g in (g for g in spec.groups if g.gpu):
                api.add_group(g, cluster_id, spec.region)
            measure(kube, result, save, end, a, watch)
    except BaseException as e:
        result["error"] = f"{type(e).__name__}: {e}"
        raise
    finally:
        if cluster_id:
            t = time.time()
            say("deleting the cluster")
            api.delete(cluster_id)
            say("the cluster is gone")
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
    s.add_argument(
        "--host",
        choices=["any", *sorted(C.L40S_HOSTS)],
        default="any",
        help="the CPU beside the L40S; any: the one that is free",
    )
    s.add_argument(
        "--preemptible",
        action="store_true",
        help="cheaper, but the provider may take the GPU away during a measurement",
    )
    s.add_argument(
        "--wait",
        type=float,
        default=180,
        help="minutes to wait for a free GPU before anything is rented",
    )
    s.add_argument("--starts", type=int, default=2)
    s.add_argument("--times", type=int, default=3, help="k8s-night: how many nights")
    s.add_argument(
        "--scales", default="16,32", help="k8s-load, k8s-route: times the customer's load"
    )
    s.add_argument("--picks", default="conversation,turn,turn,conversation",
                   help="k8s-route: ways of choosing a replica (PICK of the gateway), in order")  # fmt: skip
    s.add_argument("--connect", type=float, default=0.5,
                   help="k8s-drill: seconds in which a place must accept a connection")  # fmt: skip
    s.add_argument("--window", type=float, default=0,
                   help="k8s-scale, k8s-rollout, k8s-drill: seconds of each load; 0: the plan's own")  # fmt: skip
    s.add_argument("--out", default="out")
    s.add_argument("--dry-run", action="store_true")
    sub.add_parser("down")
    a = ap.parse_args()
    {"session": session, "down": down}[a.action](a)


if __name__ == "__main__":
    main()
