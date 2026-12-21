"""Rehearse chapter 15's manifests on a local cluster (kind) before a GPU is rented.

    kind create cluster && python scripts/rehearse_cluster.py

Everything is what a rented session runs (``scripts/gpu/cluster.py``), only the engine is a stand-in
without a model (``deploy/rehearsal``). Checked are: chapter 06's ticket queue starts; the engine
starts at zero replicas, comes up and answers; the stages of the start add up; a pod that is not
the gateway cannot reach the engine, the gateway can; a pod does not start on a node outside the
region; the night's job rents the engine, works through its list via the gateway and gives the engine
back; and at the deadline the switch takes the engine away.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gpu"))

import cluster as S  # noqa: E402

from lab.ops import load  # noqa: E402

REGION = "eu-north1"
PROBE = (
    "import urllib.request as u; print(u.urlopen('http://engine:8000/health', timeout=5).status)"
)


def probe(kube: S.Kube, app: str) -> bool:
    """Whether a pod with the label ``app`` reaches the engine."""
    locked = {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
    pod = {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": f"probe-{app}", "namespace": "model", "labels": {"app": app}},
        "spec": {"restartPolicy": "Never", "automountServiceAccountToken": False,
                 "securityContext": {"runAsNonRoot": True, "runAsUser": 10001,
                                     "seccompProfile": {"type": "RuntimeDefault"}},
                 "containers": [{"name": "probe", "image": "python:3.12-slim", "securityContext": locked,
                                 "command": ["python", "-c", PROBE]}]},
    }  # fmt: skip
    # the probes may ask for names and call the engine: what is tested is the engine's own rule
    rule = {
        "apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy",
        "metadata": {"name": f"probe-{app}", "namespace": "model"},
        "spec": {"podSelector": {"matchLabels": {"app": app}}, "policyTypes": ["Egress"],
                 "egress": [{}]},
    }  # fmt: skip
    kube("apply", "-f", "-", text=json.dumps(rule))
    kube("apply", "-f", "-", text=json.dumps(pod))
    phase = S.wait(f"probe {app}", lambda: _finished(kube, f"probe-{app}"), time.time() + 90)
    print(app, phase, kube("-n", "model", "logs", f"probe-{app}").strip()[-200:], flush=True)
    return phase == "Succeeded"


def _finished(kube: S.Kube, name: str) -> str:
    phase = kube.get("-n", "model", "pod", name)["status"]["phase"]
    return phase if phase in ("Succeeded", "Failed") else ""


def rehearse_changes(kube: S.Kube) -> None:
    """The plans in which something happens under load, shortened."""
    a = argparse.Namespace(scales="4", window=60.0, connect=0.5)
    end, watch = time.time() + 7200, S.Watch()
    for plan in (S.scaling, S.rollouts, S.drills):
        result: dict = {}
        plan(kube, result, lambda: None, end, a, watch)
        for x in result["loads"]:
            asked = S.peak(4, 60, start=x["start"])
            said = {k: x[k] for k in ("least", "drained", "drill", "connect_seconds") if k in x}
            where = Counter(line["to"] for line in x["gateway"])
            print(plan.__name__, said, len(x["requests"]), load.failures(x["requests"], asked), dict(where),
                  [(e["name"], round(e["ended"] - e["began"], 1), e.get("error", ""))
                   for e in x.get("events", [])], x.get("looks", [])[-1:], flush=True)  # fmt: skip
            assert len(x["requests"]) == len(asked)
            assert not any("error" in e for e in x.get("events", []))
            assert all(line["to"] != "api" for line in x["gateway"] if line["class"] == "batch")
    kube("-n", "model", "set", "env", "deployment/gateway", "API_BASE-", "CONNECT_SECONDS-")
    kube("-n", "model", "rollout", "status", "deployment/gateway", "--timeout=180s")


def main() -> None:
    kube, folder = S.Kube(), S.CHAPTER / "deploy" / "rehearsal"
    names = [n["metadata"]["name"] for n in S.nodes(kube)]

    def region(value: str) -> None:
        for n in names:
            kube("label", "node", n, f"lab/region={value}", f"topology.kubernetes.io/region={value}",
                 "--overwrite")  # fmt: skip

    region(REGION)
    S.install(kube, folder, time.time() + 3600)
    pods = kube.get("-n", "model", "pods", "-l", "app=engine")["items"]
    assert pods == [], "the engine must start with no replica"
    print("queue:", S.queue(kube), flush=True)

    start = S.one_start(kube, time.time() + 180)
    print("start:", start.get("seconds"), start.get("stages"), start.get("error", ""), flush=True)
    assert "error" not in start
    assert abs(sum(start["stages"].values()) - start["seconds"]) < 0.2
    assert probe(kube, "gateway"), "the gateway must reach the engine"
    assert not probe(kube, "stranger"), "nobody else may"

    again: dict = {}
    S.one_stop(kube, time.time() + 120)
    a = argparse.Namespace(starts=1)
    S.starts(kube, again, lambda: None, time.time() + 7200, a, S.Watch())
    print("starts:", [(s["found"], s["seconds"]) for s in again["starts"]], flush=True)
    assert len(again["starts"]) == 3
    kube("-n", "model", "scale", "deployment/engine", "--replicas=1")
    kube("-n", "model", "rollout", "status", "deployment/engine", "--timeout=180s")

    asked = S.peak(4, 30)
    for pick in ("turn", "prefix", "conversation"):
        kube("-n", "model", "set", "env", "deployment/gateway", f"PICK={pick}")
        kube("-n", "model", "rollout", "status", "deployment/gateway", "--timeout=180s")
        got = S.loaded(kube, 4, 30)
        first = sorted(x["first"] - x["due"] for x in got["requests"] if x.get("first"))
        print(pick, len(got["requests"]), "of", len(asked), load.failures(got["requests"], asked),
              "first token, median:", first[len(first) // 2], flush=True)  # fmt: skip
        assert len(got["requests"]) == len(got["gateway"]) == len(asked) > 20
        # chat and tickets came without the mark that their names are replaced: none left the cluster
        assert not load.failures(got["requests"], asked)
    rehearse_changes(kube)
    S.one_stop(kube, time.time() + 120)

    batches = [r for r in S.peak(32, 60) if r.cls == "batch"]
    with S.gateway_lines(kube) as lines:
        summary = S.night(kube, batches, "night-1", time.time() + 300, S.Watch())["summary"]
    print("night:", summary, flush=True)
    assert summary["done"] == len(load.tasks(batches)) > 20 and summary["for_a_person"] == 0
    served = [x for x in lines if x["status"] == 200]
    assert len(served) == len(batches) and {x["to"] for x in served} == {"own"}
    print("the gateway served", len(served), "and let wait", len(lines) - len(served), flush=True)

    kube("-n", "model", "scale", "deployment/engine", "--replicas=1")
    S.install(kube, folder, time.time() + 5)  # the deadline comes
    S.wait("the switch did not clear the engine",
           lambda: not kube.get("-n", "model", "pods", "-l", "app=engine")["items"],
           time.time() + 120)  # fmt: skip
    print("the switch took the engine away", flush=True)

    S.install(kube, folder, time.time() + 3600)
    region("eu-north2")  # Iceland: the name says eu, the country is not in the EU
    kube("-n", "model", "scale", "deployment/engine", "--replicas=1")
    time.sleep(15)
    (pod,) = kube.get("-n", "model", "pods", "-l", "app=engine")["items"]
    assert pod["status"]["phase"] == "Pending", "the engine started outside of the region"
    print("no start outside of the region:", pod["status"]["conditions"][0]["message"][:200])


if __name__ == "__main__":
    main()
