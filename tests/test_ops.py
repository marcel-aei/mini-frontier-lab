"""Chapter 15's platform: the cluster, its manifests and the programs in it (no network, no cloud)."""

import json
import threading
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml

from lab.ops import budget, canary, coldstart, routes
from lab.ops import cluster as C
from lab.ops.pod import deadman, standin
from lab.posttrain.gpu import REVISIONS

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "act-3-scale-and-operate" / "15-platform-on-kubernetes" / "deploy"


# --- the cluster ---------------------------------------------------------------------------------


def test_a_cluster_outside_the_eu_is_refused_even_if_its_name_says_eu():
    assert C.check(C.ClusterSpec()) == []
    for region in ("us-central1", "eu-north2"):  # eu-north2 is in Iceland
        assert "not in the EU" in C.check(C.ClusterSpec(region=region))[0]
        api, calls = fake_api()
        with pytest.raises(ValueError):
            api.create(C.ClusterSpec(region=region), "lab-x-u1800000000")
        assert calls == []


def test_a_cluster_whose_own_pods_would_keep_the_gpu_busy_is_refused():
    gpu = C.Group("gpu", C.L40S, 0, 1)
    assert C.check(C.ClusterSpec(groups=(gpu,)))
    assert C.check(C.ClusterSpec(groups=(C.Group("system", C.SYSTEM, 2, 1), gpu)))


def test_the_price_of_a_session_counts_every_node():
    spec = C.ClusterSpec()
    assert spec.usd_per_hour() == pytest.approx(2 * 0.132 + 1.55)
    assert spec.idle_usd_per_hour() == pytest.approx(0.264)
    seconds = spec.seconds_for(4.0, reserve=900)
    assert (seconds + 900) / 3600 * spec.usd_per_hour() == pytest.approx(4.0)
    assert spec.seconds_for(0.1) == 0.0


def test_gpu_nodes_scale_from_zero_and_refuse_other_pods():
    system, gpu = (C.group_body(g, "c", "eu-north1") for g in C.ClusterSpec().groups)
    assert system["spec"]["fixedNodeCount"] == "2" and "taints" not in system["spec"]["template"]
    assert gpu["spec"]["autoscaling"] == {"minNodeCount": "0", "maxNodeCount": "1"}
    assert gpu["spec"]["template"]["taints"][0]["key"] == "nvidia.com/gpu"
    cheap = C.group_body(replace(C.ClusterSpec().groups[1], preemptible=True), "c", "eu-north1")
    assert cheap["spec"]["template"]["preemptible"] == {}


def fake_api(refuse: int = 0):
    """A provider that knows one cluster with two groups and takes a round to delete each thing.
    The first ``refuse`` deletions fail."""
    calls, state = [], {"groups": {"g1": "system", "g2": "gpu"}, "cluster": True, "refuse": refuse}
    clock = [0.0]

    def call(method, path, body=None, query=None):
        calls.append((method, path))
        if method == "GET" and path == C.Nebius.GROUPS:
            return {
                "items": [{"metadata": {"id": i, "name": n}} for i, n in state["groups"].items()]
            }
        if method == "GET" and path == C.Nebius.CLUSTERS:
            mine = {"id": "c", "name": "lab-x-u1000000000", "labels": {"lab": "training"}}
            other = {"id": "d", "name": "shop", "labels": {}}
            return {"items": [{"metadata": mine}, {"metadata": other}]}
        if method == "GET":
            if not state["cluster"]:
                raise RuntimeError("Nebius GET: HTTP 404 NotFound")
            return {}
        if method == "DELETE":
            if state["refuse"]:
                state["refuse"] -= 1
                raise RuntimeError("Nebius DELETE: HTTP 503")
            if path.endswith("/c"):
                state["cluster"] = False
            else:
                state["groups"].pop(path.rsplit("/", 1)[1])
        return {"resourceId": "c"}

    def sleep(seconds):
        clock[0] += seconds

    return C.Nebius("project", call, sleep=sleep, clock=lambda: clock[0]), calls


def test_deleting_takes_the_gpu_first_and_repeats_what_failed():
    api, calls = fake_api(refuse=2)
    api.delete("c")
    gone = [p.rsplit("/", 1)[1] for m, p in calls if m == "DELETE"]
    assert gone == ["g2", "g2", "g2", "g1", "c"]


def test_deleting_does_not_claim_success():
    api, _ = fake_api(refuse=10_000)
    with pytest.raises(TimeoutError):
        api.delete("c", seconds=60)


def test_a_missing_quota_is_named_at_once():
    message = "Quota limit exceeded. Exceeded limit for container t-1, quota compute.instance.non-gpu.vcpu."
    event = {"lastOccurrence": {"level": "ERROR", "error": {"message": message}}}
    group = {"metadata": {"id": "g", "name": "system"}, "status": {"events": []}}
    api = C.Nebius("project", lambda *a: {"items": [group]})
    api.refuse_quota("c")
    group["status"]["events"].append(event)
    with pytest.raises(C.QuotaExceeded, match="system.*compute.instance.non-gpu.vcpu is"):
        api.refuse_quota("c")


def test_the_watchdog_finds_a_forgotten_cluster_and_no_other():
    api, _ = fake_api()
    found = api.clusters()
    assert [c.name for c in found] == ["lab-x-u1000000000"]
    assert C.past_deadline(found, now=2_000_000_000) == found
    assert C.past_deadline(found, now=900_000_000) == []


def test_the_kubeconfig_is_readable_by_its_owner_only(tmp_path):
    plane = {"endpoints": {"publicEndpoint": "1.2.3.4"}, "auth": {"clusterCaCertificate": "PEM"}}
    path = tmp_path / "config"
    C.write_kubeconfig(path, {"status": {"controlPlane": plane}}, "token")
    assert path.stat().st_mode & 0o077 == 0
    config = json.loads(path.read_text())
    assert config["clusters"][0]["cluster"]["server"] == "https://1.2.3.4"


# --- the cold start ------------------------------------------------------------------------------


def stamp(second: int) -> str:
    return f"2027-01-15T08:{second // 60:02d}:{second % 60:02d}Z"


def test_the_stages_of_a_cold_start_add_up():
    zero = coldstart.seconds(stamp(0))
    pod = {"status": {
        "conditions": [{"type": "PodScheduled", "status": "True", "lastTransitionTime": stamp(200)},
                       {"type": "Ready", "status": "True", "lastTransitionTime": stamp(600)}],
        "initContainerStatuses": [{"state": {"terminated": {"finishedAt": stamp(260)}}}],
        "containerStatuses": [{"state": {"running": {"startedAt": stamp(500)}}}],
    }}  # fmt: skip
    node = {"metadata": {"creationTimestamp": stamp(170)}}
    got = coldstart.stages(pod, node, zero, zero + 601.5)
    assert got == {"node": 170, "node ready": 30, "weights": 60, "engine image": 240,
                   "engine": 100, "first token": 1.5}  # fmt: skip
    warm = coldstart.stages(pod, node, zero + 190, zero + 601.5)  # the node was already there
    assert warm["node"] == 0 and sum(warm.values()) == pytest.approx(411.5)


# --- the manifests -------------------------------------------------------------------------------


def docs(folder: str) -> list[dict]:
    files = [p for p in sorted((DEPLOY / folder).glob("*.yaml")) if p.name != "kustomization.yaml"]
    return [d for p in files for d in yaml.safe_load_all(p.read_text(encoding="utf-8"))]


def test_the_manifests_keep_the_rules():
    pods = {d["metadata"]["name"]: d["spec"] for d in docs("base") if d["kind"] == "Deployment"}
    engine = pods["engine"]
    assert engine["replicas"] == 0  # a replica is a rented GPU
    pod = engine["template"]["spec"]
    node = pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
    (rule,) = node["nodeSelectorTerms"][0]["matchExpressions"]
    assert set(rule["values"]) <= set(C.EU_REGIONS)
    for spec in (p["template"]["spec"] for p in pods.values()):
        assert spec["securityContext"]["runAsNonRoot"] is True
        for c in [*spec["containers"], *spec.get("initContainers", [])]:
            assert c["securityContext"]["readOnlyRootFilesystem"] is True
            assert c["securityContext"]["capabilities"] == {"drop": ["ALL"]}
    rules = {d["metadata"]["name"]: d["spec"] for d in docs("base") if d["kind"] == "NetworkPolicy"}
    assert "ingress" not in rules["refuse-everything-else"]
    (allowed,) = rules["engine"]["ingress"]
    assert allowed["from"] == [{"podSelector": {"matchLabels": {"app": "gateway"}}}]


def test_the_engine_serves_the_recorded_model():
    (engine,) = [
        d for d in docs("base") if d["metadata"]["name"] == "engine" and d["kind"] == "Deployment"
    ]
    env = {e["name"]: e["value"]
           for e in engine["spec"]["template"]["spec"]["initContainers"][0]["env"]}  # fmt: skip
    assert REVISIONS[env["MODEL"]] == env["REVISION"]


# --- the programs in the cluster -----------------------------------------------------------------


def test_the_switch_clears_gpu_workloads_only(monkeypatch):
    calls = []

    def call(method, path, body=None):
        calls.append((method, path, body))
        name = "engine" if "deployments" in path else "night"
        return {"items": [{"metadata": {"name": name}}]}

    monkeypatch.setattr(deadman, "call", call)
    assert deadman.clear("model") == ["engine", "night"]
    assert all("labelSelector=lab%2Fgpu%3Dyes" in p for m, p, _ in calls if m == "GET")
    assert ("PATCH", "/apis/apps/v1/namespaces/model/deployments/engine", {"spec": {"replicas": 0}}) in calls  # fmt: skip


def test_the_stand_in_streams_as_many_tokens_as_asked(monkeypatch):
    monkeypatch.setenv("FIRST_SECONDS", "0")
    monkeypatch.setenv("STEP_SECONDS", "0")
    server = ThreadingHTTPServer(("127.0.0.1", 0), standin.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        body = {"prompt": [1, 2, 3], "max_tokens": 5, "stream": True}
        url = f"http://127.0.0.1:{server.server_port}/v1/completions"
        with urllib.request.urlopen(urllib.request.Request(url, json.dumps(body).encode())) as r:
            events = [json.loads(x[6:]) for x in r if x.startswith(b"data: {")]
    finally:
        server.shutdown()
    assert sum(len(e["choices"]) for e in events) == 5
    assert events[-1]["usage"] == {"prompt_tokens": 3, "completion_tokens": 5}


# --- where a request may go ----------------------------------------------------------------------


def test_a_batch_never_reaches_the_api():
    for up in ([], ["api"], ["own"], ["own", "api"]):
        for left in (None, 0.0, 10.0, 1e6):
            assert routes.route("batch", up, left, 60.0).to != routes.API
    assert routes.route("batch", ["api"], 3600, 60).to == routes.WAIT
    assert routes.route("batch", ["api"], 30, 60).to == routes.PERSON
    assert routes.route("invoice", ["own", "api"]).to == routes.PERSON  # a class without a rule


def test_chat_and_tickets_fall_back_to_the_own_model():
    for cls in ("chat", "agent"):
        assert routes.route(cls, ["own", "api"]).to == routes.API
        assert routes.route(cls, ["own"]).to == routes.OWN
        assert routes.route(cls, []).to == routes.PERSON


def test_retries_add_a_tenth_and_not_twice_the_load():
    r = routes.Retries(share=0.1, burst=10)
    for _ in range(1000):
        r.first()
        for _ in range(2):
            r.allow()
    assert r.firsts == 1000 and r.repeats == 110


# --- the error budget ----------------------------------------------------------------------------


def test_burn_rates_and_what_they_leave_of_the_budget():
    assert budget.burn(1, 100, 0.99) == pytest.approx(1)
    assert [round(a.burn, 1) for a in budget.ALARMS] == [13.4, 5.6, 0.9]
    minutes = 28 * 24 * 60
    assert budget.used([0.1] * 60, [10] * 60, 0.99, 10 * minutes) == pytest.approx(60 / minutes)


def test_an_outage_wakes_somebody_and_a_past_one_does_not():
    fast = budget.ALARMS[0]
    total = np.full(24 * 60, 10.0)
    outage = np.zeros_like(total)
    outage[600:] = 10
    assert 605 <= budget.rings(outage, total, 0.99, fast) <= 610
    assert budget.rings(np.full_like(total, 0.1), total, 0.99, fast) is None  # as allowed
    # a single miss at night, in an hour with one request, is a burn rate of 100
    lone, quiet = np.zeros(600), np.zeros(600)
    lone[300] = quiet[300] = 1
    assert budget.rings(lone, quiet, 0.99, fast) == 300
    assert budget.rings(lone, quiet, 0.99, fast, at_least=5) is None


# --- the canary ----------------------------------------------------------------------------------


def test_a_canary_of_the_calculated_size_finds_the_worse_model():
    old, new = 37 / 2048, 176 / 2048  # bf16 and INT4 at the step limit, chapter 14
    n = canary.needed(old, new)
    a, b = (np.arange(2048) < k for k in (37, 176))
    assert 0.74 < canary.found(a, b, n, bad=True) / 2000 < 0.88
    assert canary.found(a, a, n, bad=True) / 2000 < 0.08
    assert canary.needed(902 / 2048, 866 / 2048) > 50 * n  # the solved share shows it far later
    with pytest.raises(ValueError):
        canary.needed(0.4, 0.4)
