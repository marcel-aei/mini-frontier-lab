"""Rehearse chapter 15's manifests on a local cluster (kind) before a GPU is rented.

    kind create cluster && python scripts/rehearse_cluster.py

Everything is what a rented session runs (``scripts/gpu/cluster.py``), only the engine is a stand-in
without a model (``deploy/rehearsal``). Checked are: chapter 06's ticket queue starts; the engine
starts at zero replicas, comes up and answers; the stages of the start add up; a pod that is not
the gateway cannot reach the engine, the gateway can; a pod does not start on a node outside the
region; the night's job rents the engine, works through its list via the gateway and gives the engine
back; and at the deadline the switch takes the engine away.
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "gpu"))

import cluster as S  # noqa: E402

from lab.ops import load  # noqa: E402
from lab.serve import traffic  # noqa: E402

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


def night(kube: S.Kube, requests: int = 40) -> dict:
    """One run of the night's job, started by hand, with prompts made up here."""
    items = [{"id": f"b{i}", "body": {"prompt": f"batch {i}", "max_tokens": 20}}
             for i in range(requests)]  # fmt: skip
    work = {"apiVersion": "v1", "kind": "ConfigMap",
            "metadata": {"name": "night-work", "namespace": "model"},
            "data": {"requests.jsonl": "\n".join(map(json.dumps, items))}}  # fmt: skip
    kube("apply", "-f", "-", text=json.dumps(work))
    kube("-n", "model", "create", "job", "night-1", "--from=cronjob/night")
    S.wait("the night's job does not end",
           lambda: kube.get("-n", "model", "job", "night-1")["status"].get("succeeded"),
           time.time() + 180)  # fmt: skip
    return json.loads(kube("-n", "model", "logs", "job/night-1").strip().splitlines()[-1])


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

    at = 10 * 3600  # half a minute of the peak hour, four times the customer's load
    asked = traffic.day(seed=15, scale=4, hours=(10, 10 + 30 / 3600))
    rows = S.play(kube, asked, at)
    print("load:", len(rows), "of", len(asked), load.failures(rows, asked), "first tokens:",
          sorted(x["first"] - x["due"] for x in rows if x.get("first"))[:: len(rows) // 4], flush=True)  # fmt: skip
    assert len(rows) == len(asked) > 20
    # chat and tickets came without the mark that their names are replaced: none left the cluster
    assert not load.failures(rows, asked)
    S.one_stop(kube, time.time() + 120)
    summary = night(kube)
    print("night:", summary, flush=True)
    assert (summary["done"], summary["for_a_person"]) == (40, 0)
    S.wait("the night kept its engine",
           lambda: not kube.get("-n", "model", "pods", "-l", "app=engine")["items"],
           time.time() + 90)  # fmt: skip
    lines = [json.loads(x) for x in kube("-n", "model", "logs", "deployment/gateway").splitlines()]
    served = [x for x in lines if x["status"] == 200]
    assert len(served) == 40 + len(asked) and {x["to"] for x in served} == {"own"}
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
