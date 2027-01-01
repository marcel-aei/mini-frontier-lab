"""Chapter 15's platform: the cluster, its manifests and the programs in it (no network, no cloud)."""

import json
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from lab.ops import budget, canary, coldstart, costs, fakes, fleet, load, routes
from lab.ops import cluster as C
from lab.ops.pod import deadman, gateway, night, recorded, scaler, standin
from lab.ops.pod import load as generator
from lab.posttrain.gpu import REVISIONS
from lab.serve import slo, traffic
from lab.serve.scheduler import Request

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
    assert spec.usd_per_hour() == pytest.approx(2 * 0.132 + 1.82)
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


def test_no_pod_gets_variables_from_the_names_of_services():
    """A service ``engine`` puts ENGINE_PORT=tcp://... into every pod, over a program's default."""
    for doc in docs("base"):
        spec = doc.get("spec", {})
        spec = spec.get("jobTemplate", {}).get("spec", spec)
        if "template" in spec:
            assert spec["template"]["spec"]["enableServiceLinks"] is False, doc["metadata"]["name"]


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


def test_an_alarm_counts_only_what_follows_the_fault():
    total, missed = np.full(600, 10.0), np.zeros(600)
    missed[:20] = missed[400:] = 10
    fast = budget.ALARMS[0]
    assert budget.rings(missed, total, 0.99, fast) < 20
    assert 400 <= budget.rings(missed, total, 0.99, fast, since=300) < 420
    assert budget.simple_rings(missed, total, 0.99) == 2
    assert budget.expected_month().sum() == pytest.approx(19_000)


def test_a_canary_of_the_calculated_size_finds_the_worse_model():
    old, new = 37 / 2048, 176 / 2048  # bf16 and INT4 at the step limit, chapter 14
    n = canary.needed(old, new)
    a, b = (np.arange(2048) < k for k in (37, 176))
    assert 0.74 < canary.found(a, b, n, bad=True) / 2000 < 0.88
    assert canary.found(a, a, n, bad=True) / 2000 < 0.08
    assert canary.needed(902 / 2048, 866 / 2048) > 50 * n  # the solved share shows it far later
    with pytest.raises(ValueError):
        canary.needed(0.4, 0.4)


# --- the gateway and the night -----------------------------------------------------------------


@pytest.fixture
def start():
    """Starts a server on a free port and returns its address; all end with the test."""
    servers = []

    def run(server) -> str:
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield run
    for s in servers:
        s.shutdown()
        s.server_close()


def engine(start) -> str:
    return start(ThreadingHTTPServer(("127.0.0.1", 0), standin.Handler))


def broken(start, code: int = 500, stream: bool = False, silent: float = 0.0) -> str:
    """An engine that fails: at once with ``code``, or after the first token of a stream, where it
    may stay ``silent`` for some seconds instead of closing the connection."""

    class Broken(standin.Handler):
        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if not stream:
                return self.reply(code, {})
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.event({"choices": [{"text": " half"}]})
            time.sleep(silent)
            self.close_connection = True

    return start(ThreadingHTTPServer(("127.0.0.1", 0), Broken))


DOORS: dict[str, gateway.Gateway] = {}


def door(start, replicas: list[str], api: str | None = None) -> tuple[str, list[dict]]:
    lines: list[dict] = []
    pool = gateway.Pool(lambda: replicas)
    g = gateway.Gateway(pool, api, "key", "api-model", write=lambda x: lines.append(json.loads(x)))
    url = start(gateway.serve(g, 0))
    DOORS[url] = g
    return url, lines


def _post(url: str, cls: str, prompt: str = "a", **more) -> tuple[int, bytes]:
    headers = {"X-Class": cls, "Content-Type": "application/json"}
    headers |= {k.replace("_", "-"): v for k, v in more.pop("headers", {}).items()}
    body = json.dumps({"prompt": prompt, "max_tokens": 3, **more}).encode()
    try:
        with urllib.request.urlopen(
            urllib.request.Request(f"{url}/v1/completions", body, headers), timeout=10
        ) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def post(url: str, cls: str, prompt: str = "a", **more) -> tuple[int, bytes]:
    """One request. A gateway writes its line after the answer, so wait until it is idle."""
    answer = _post(url, cls, prompt, **more)
    while url in DOORS and DOORS[url].active:
        time.sleep(0.001)
    return answer


CLEAN = {"X_Pseudonymised": "yes"}


def test_the_same_prefix_stays_until_its_replica_is_too_full():
    load = {"a": 0, "b": 0, "c": 0}
    homes = {f"system prompt {i}": gateway.pick(f"system prompt {i}", load) for i in range(300)}
    assert min(np.unique(list(homes.values()), return_counts=True)[1]) > 60
    without = {"a": 0, "b": 0}
    assert all(gateway.pick(p, without) == home for p, home in homes.items() if home != "c")
    home = homes["system prompt 0"]
    assert gateway.pick("system prompt 0", load | {home: 50}) != home


def test_a_batch_goes_to_the_own_engine_or_waits_and_never_to_the_api(start):
    api = engine(start)
    url, lines = door(start, [engine(start)], api)
    assert post(url, "batch", headers=CLEAN)[0] == 200
    url, more = door(start, [], api)
    assert post(url, "batch", headers=CLEAN | {"X_Seconds_Left": "60"})[0] == 503
    assert post(url, "batch", headers=CLEAN | {"X_Seconds_Left": "0"})[0] == 422
    assert post(url, "something new", headers=CLEAN)[0] == 422
    assert [x["to"] for x in lines + more] == ["own", "wait", "person", "person"]


def test_the_api_gets_only_requests_without_names(start):
    api, own = engine(start), engine(start)
    url, lines = door(start, [own], api)
    post(url, "chat", headers=CLEAN)
    post(url, "chat")
    assert [x["replica"] for x in lines] == [api, own]


def test_a_failing_replica_is_left_alone_and_the_request_repeated(start):
    bad, good = broken(start), engine(start)
    url, lines = door(start, [bad, good])
    assert {post(url, "batch", f"prompt {i}")[0] for i in range(20)} == {200}
    assert sum(x["tries"] == 2 for x in lines) == 1  # then it is known to be down
    assert {x["replica"] for x in lines} == {good}


def test_a_stream_that_broke_off_is_not_repeated(start):
    bad = broken(start, stream=True)
    url, lines = door(start, [bad])
    assert b"half" in post(url, "batch", stream=True)[1]
    assert lines[0]["status"] == "broken off" and lines[0]["tries"] == 1


def test_a_stream_that_falls_silent_is_given_up(start):
    url, lines = door(start, [broken(start, stream=True, silent=3)])
    DOORS[url].silence = 0.2
    begin = time.monotonic()
    assert b"half" in post(url, "batch", stream=True)[1]
    assert time.monotonic() - begin < 2 and lines[0]["status"] == "broken off"
    assert lines[0]["error"] == "TimeoutError"


def test_a_caller_that_hangs_up_does_not_take_a_replica_down(start, monkeypatch):
    monkeypatch.setenv("STEP_SECONDS", "0.01")
    url, lines = door(start, [engine(start)])
    host, port = url.removeprefix("http://").split(":")
    body = json.dumps({"prompt": "a", "max_tokens": 100, "stream": True})
    with socket.create_connection((host, int(port))) as s:
        s.sendall(
            f"POST /v1/completions HTTP/1.1\r\nHost: x\r\nX-Class: batch\r\n"
            f"Content-Length: {len(body)}\r\n\r\n{body}".encode()
        )
        s.recv(100)
    for _ in range(100):
        if lines:
            break
        time.sleep(0.05)
    assert lines[0]["status"] == "caller gone"
    assert post(url, "batch")[0] == 200


def test_a_wrong_request_does_not_take_a_replica_down(start):
    url, lines = door(start, [broken(start, 400)])
    assert [post(url, "batch")[0] for _ in range(2)] == [400, 400]


def test_the_line_about_a_request_holds_no_text(start):
    url, lines = door(start, [engine(start)])
    status, answer = post(url, "batch", "The pump of Ms Example leaks", stream=True)
    assert status == 200 and answer.count(b"token") >= 3
    assert "Example" not in json.dumps(lines)
    assert (
        lines[0]["usage"]["completion_tokens"] == 3 and 0 < lines[0]["first"] <= lines[0]["seconds"]
    )


@pytest.fixture(scope="module")
def store() -> recorded.Recorded:
    return recorded.Recorded(load.pack())


def test_the_pod_computes_the_prompts_of_the_generator(store):
    asked = {r.id: r for r in traffic.day(3, 40, (10, 10.01))}
    rows = [json.loads(x) for x in load.lines(asked.values(), 36_000).splitlines()]
    assert len(rows) == len(asked) and {r["class"] for r in rows} == set(traffic.CLASSES)
    for r in rows:
        body = store.body(r["conversation"], r["salt"], r["turn"])
        assert np.array_equal(body["prompt"], asked[r["id"]].prompt)
        assert body["max_tokens"] == asked[r["id"]].output_len
    other = json.loads(load.lines(asked.values(), 36_000, shift=5).splitlines()[0])
    first, moved = (np.array(store.body(x["conversation"], x["salt"], x["turn"])["prompt"])
                    for x in (rows[0], other))  # fmt: skip
    shared = store.head["shared"][rows[0]["class"]]
    assert (
        np.array_equal(first[:shared], moved[:shared]) and (first[shared:] != moved[shared:]).all()
    )


def test_the_list_of_a_night_fits_into_a_config_map():
    work = load.night_work(traffic.day(0))
    assert 1200 < work.count("\n") < 1500 and len(work) < 500_000 and len(load.pack()) < 500_000


def batches(n: int) -> list[dict]:
    drawn = load.night_work(traffic.day(0, hours=(10, 11), classes=("batch",)))
    return [json.loads(x) for x in drawn.splitlines()[:n]]


def test_the_night_rents_the_engine_and_gives_it_back(start, tmp_path, store, monkeypatch):
    monkeypatch.setenv("FIRST_SECONDS", "0")
    monkeypatch.setenv("STEP_SECONDS", "0")
    replicas, orders, real = [], [], engine(start)

    def scale(n: int) -> None:
        orders.append(n)
        replicas[:] = [real] * n

    url, _ = door(start, replicas)
    work, done = batches(12), tmp_path / "done.jsonl"
    a, b = work[0]["id"], work[1]["id"]
    done.write_text(f'{{"id": "{a}", "answer": "x"}}\n{{"id": "{b}", "ans')  # stopped while writing
    s = night.night(work, store, done, url, scale, time.time() + 30, in_flight=4)
    assert (s["done_before"], s["done"], s["for_a_person"]) == (1, 12, 0)
    replies = sum(n for w in work[1:] for _, n in store.turns(w["conversation"]))
    assert orders == [1, 0] and s["completion_tokens"] == replies
    assert night.night(work, store, done, url, scale, time.time() + 30)["done"] == 12
    assert orders == [1, 0, 0]  # nothing to do: no GPU


def test_a_night_without_an_engine_ends_at_its_deadline(start, tmp_path, store):
    orders: list[int] = []
    url, _ = door(start, [])
    s = night.night(batches(1), store, tmp_path / "d", url, orders.append, time.time() + 1)
    assert s["for_a_person"] == 1 and orders == [1, 0]


def test_one_after_the_other_ignores_the_prefix():
    pool = gateway.Pool(lambda: ["a", "b"], by="turn")
    assert [pool.take("the same", set()) for _ in range(4)] == ["a", "b", "a", "b"]


def rows_of(url: str, asked: list[Request], store) -> list[dict]:
    rows: list[dict] = []
    lines = [json.loads(x) for x in load.lines(asked, 36_000).splitlines()]
    generator.play(lines, store, url, rows.append)
    return rows


def test_the_generator_sends_on_time_and_turns_wait_for_each_other(start, monkeypatch, store):
    monkeypatch.setenv("FIRST_SECONDS", "0.5")
    monkeypatch.setenv("STEP_SECONDS", "0")
    url, _ = door(start, [engine(start)])
    drawn = traffic.day(1, 200, (10, 10 + 20 / 3600))
    chats = [r for r in drawn if r.cls == "chat"][:10]
    ticket = list(load.tasks(r for r in drawn if r.cls == "agent").values())[0]
    asked = [*(replace(r, arrival=36_000 + 0.02 * i) for i, r in enumerate(chats))]
    asked += [replace(r, arrival=36_000) for r in ticket]
    rows = rows_of(url, asked, store)
    by = {r["id"]: r for r in rows}
    assert len(by) == len(asked) > 12 and not load.failures(rows, asked)
    # all chats were sent before the first was answered
    assert max(by[r.id]["sent"] for r in chats) < by[chats[0].id]["first"]
    assert by[ticket[1].id]["sent"] >= by[ticket[0].id]["end"] + ticket[1].gap - 1e-3
    report = slo.check(load.done(rows, asked), {"agent": slo.Objective(task=30)})
    assert report["agent"].n == 1 and report["chat"].p50["ttft"] >= 0.5


def test_a_refused_request_is_counted_and_its_ticket_ends(start, store):
    url, _ = door(start, [])
    ticket = list(load.tasks(traffic.day(1, 200, (10, 10 + 20 / 3600), ("agent",))).values())[0]
    rows = rows_of(url, ticket, store)
    assert load.done(rows, ticket) == []
    rest = len(ticket) - 1
    assert load.failures(rows, ticket) == {"agent": {"422": 1, "skipped": rest}}
    assert load.failures(rows[:1], ticket) == {"agent": {"422": 1, "lost": rest}}


def test_a_gateway_told_to_stop_finishes_what_is_open(start, monkeypatch):
    monkeypatch.setenv("FIRST_SECONDS", "0.6")
    url, own = "", engine(start)
    g = gateway.Gateway(gateway.Pool(lambda: [own]), write=lambda line: None)
    server = gateway.serve(g, 0)
    url = start(server)
    got: list[tuple] = []
    asking = threading.Thread(target=lambda: got.append(post(url, "batch")))
    asking.start()
    time.sleep(0.2)
    gateway.drain(server, g, before=0.0)
    assert g.active == 0
    asking.join()
    assert got[0][0] == 200


def test_a_full_gateway_refuses_at_once_and_keeps_what_it_has(start, monkeypatch):
    monkeypatch.setenv("FIRST_SECONDS", "0.6")
    url, lines = door(start, [engine(start)])
    DOORS[url].most = 1
    got: list[tuple] = []
    first = threading.Thread(target=lambda: got.append(_post(url, "batch")))
    first.start()
    time.sleep(0.2)
    status, answer = _post(url, "chat")
    assert status == 503 and b"too many" in answer and not got
    first.join()
    assert got[0][0] == 200 and post(url, "chat")[0] == 200
    assert [x["status"] for x in lines] == [503, 200, 200]


# --- the autoscaler and the simulated fleet -------------------------------------------------------


def test_the_autoscaler_goes_up_at_once_and_down_late():
    s = scaler.Scaler(target=10, least=1, most=3, hold=60)
    assert s.want(0, 1, 10.5) == 1  # within a tenth of the target
    assert s.want(15, 1, 25) == 3
    assert s.want(30, 3, 5) == 3 and s.want(74, 3, 5) == 3
    assert s.want(76, 3, 5) == 1  # the wish for three is a minute old
    assert s.want(90, 1, 500) == 3 and scaler.Scaler(10, least=0).want(0, 1, 0) == 0


def test_a_fleet_of_one_is_chapter_14s_simulator():
    from lab.infer import examples as X
    from lab.infer import steptime

    model, engine = X.steptime("bf16", "l40s"), X.gpu("speed-bf16", "l40s")["engine"]
    asked = traffic.day(3, 16, (10, 10 + 60 / 3600))
    one = fleet.run(asked, model, engine, scaler.Scaler(1e9))
    real = {d.id: d for d in steptime.simulate(asked, model, engine).done}
    assert len(one.done) == len(real) > 100
    assert all(abs(d.finished - real[d.id].finished) < 1e-6 for d in one.done)


def test_a_replica_serves_only_after_its_start_and_is_paid_from_the_order():
    from lab.infer import examples as X

    model, engine = X.steptime("bf16", "l40s"), X.gpu("speed-bf16", "l40s")["engine"]
    asked = traffic.day(3, 48, (10, 10 + 60 / 3600))
    r = fleet.run(asked, model, engine, scaler.Scaler(5, most=2), start_seconds=25)
    second = r.replicas[1]
    assert second.steps and second.steps[0].at >= second.ordered + 25
    assert len(r.done) == len(asked)
    end = max(d.finished for d in r.done)
    assert r.gpu_seconds(end) == pytest.approx(2 * end - r.replicas[0].ordered - second.ordered)


def test_the_gateway_tells_the_autoscaler_how_much_is_open(start):
    url, _ = door(start, [engine(start)])
    with urllib.request.urlopen(f"{url}/load", timeout=5) as r:
        assert json.load(r) == {"open": 0, "replicas": 1}


def cluster_session():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "gpu" / "cluster.py"
    spec = importlib.util.spec_from_file_location("cluster_session", path)
    session = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(session)
    return session


def test_a_provider_without_a_free_machine_ends_the_wait():
    session = cluster_session()
    event = {"occurrenceCount": "3", "lastOccurrence": {
        "error": {"details": [{"code": "NotEnoughResources"}]}}}  # fmt: skip
    group = {"metadata": {"id": "g", "name": "gpu"}, "status": {"events": [event]}}
    watch = session.Watch(C.Nebius("p", lambda *a: {"items": [group]}), "c")
    watch()  # what was refused before this wait does not count
    event["occurrenceCount"], watch.looked = "6", 0.0
    watch()
    event["occurrenceCount"], watch.looked = "7", 0.0
    with pytest.raises(C.NoCapacity, match="4 attempts"):
        watch()


def test_the_log_carries_the_providers_words_once(capsys):
    session = cluster_session()
    event = {
        "lastOccurrence": {"level": "ERROR", "code": "NoNode", "error": {"message": "none free"}}
    }
    group = {"status": {"state": "RUNNING", "targetNodeCount": "1", "events": [event]}}
    watch = session.Watch()
    watch.tell(group)
    watch.tell(group)
    said = capsys.readouterr().out
    assert said.count("none free") == 1 and said.count("wants 1, has 0") == 1


def test_a_waiting_pod_says_what_it_waits_for():
    session = cluster_session()
    condition = {"type": "PodScheduled", "status": "False", "reason": "Unschedulable",
                 "message": "0/2 nodes are available"}  # fmt: skip
    pod = {"status": {"phase": "Pending", "conditions": [condition]}}
    assert "Unschedulable: 0/2 nodes" in session.pod_state(pod)
    assert session.pod_state(None) == "no pod"


def test_a_session_ends_even_if_something_hangs():
    session = cluster_session()
    kube, began = session.Kube(), time.time()
    kube.base = ["sleep"]
    with pytest.raises(RuntimeError, match="no answer"):
        kube("30", seconds=0.2)
    with pytest.raises(TimeoutError, match="time is over"), session.no_longer_than(1):
        kube("30")
    assert time.time() - began < 5


def test_a_gpu_on_demand_is_paid_from_the_order_until_its_node_is_gone():
    from lab.ops import costs

    one = costs.on_demand([100.0], start=600, empty=60)
    assert (one.paid_seconds, one.orders, one.late) == (660, 1, 1)
    # the second comes while the node starts, the third keeps it, the fourth orders a new one
    day = costs.on_demand([0.0, 10.0, 650.0, 2000.0], start=600, empty=60)
    assert (day.paid_seconds, day.orders, day.late) == (710 + 660, 2, 3)
    assert costs.night(700, 600, 60).paid_seconds == 1360
    assert costs.always().usd > day.usd


def test_what_the_manifests_let_out():
    from lab.ops import residency as R

    assert set(R.NAMED_EU["Nebius"]) - set(R.outside(R.NAMED_EU["Nebius"])) == set(C.EU_REGIONS)
    base = docs("base")
    (engine,) = [d for d in base if d["kind"] == "Deployment" and d["metadata"]["name"] == "engine"]
    pod = engine["spec"]["template"]["spec"]
    assert R.may_start(pod, {"lab/region": "eu-north1"})
    assert not R.may_start(pod, {"lab/region": "eu-north2"}) and not R.may_start(pod, {})
    assert R.may_start({}, {})  # a pod without the rule starts anywhere
    rules = [d for d in base if d["kind"] == "NetworkPolicy"]
    assert not R.may_connect(rules, "night", "10.0.0.1", 8000)
    assert not R.may_connect(rules, "load", "203.0.113.10")
    assert not R.may_connect(rules, "engine", "10.0.0.1")
    assert not R.may_connect(rules, "engine", "203.0.113.10", 80)
    assert R.may_connect(rules, "engine", "203.0.113.10")  # the weights: any public HTTPS address
    assert R.may_connect([], "engine", "203.0.113.10", 80)  # no policy, no limit


def test_the_recorded_cold_starts_add_up():
    from lab.ops import costs, examples

    run = examples.gpu(examples.BRINGUP)
    first, second = run["starts"]
    for s in (first, second):
        assert sum(s["stages"].values()) == pytest.approx(s["seconds"], abs=0.2)
        begun = [e["at"] for e in s["events"] if e["reason"] == "Started"][-1]
        phases = coldstart.engine_phases(begun, s["engine_log"])
        assert 90 < sum(phases.values()) < s["stages"]["engine"]
        assert phases["weights on the GPU"] < 3 < phases["first step"]
    assert first["seconds"] == pytest.approx(costs.START_SECONDS, abs=1)
    assert run["stops"][0]["node_seconds"] == pytest.approx(costs.EMPTY_SECONDS, abs=1)


def test_a_group_may_fetch_the_layers_of_an_image_in_parallel():
    plain, soci = C.Group("gpu", C.L40S, 0, 1), C.Group("gpu", C.L40S, 0, 1, pull="PARALLEL")
    bodies = [C.group_body(g, "c", "eu-north1")["spec"]["template"] for g in (plain, soci)]
    assert "containerRuntime" not in bodies[0]
    assert bodies[1]["containerRuntime"] == {"sociPullMode": "PARALLEL"}


def test_a_bill_is_split_without_a_rest_and_by_cause_nobody_pays_more_than_alone():
    use = costs.teams(traffic.day())
    total = costs.platform_usd(use.values())
    shares = costs.by_cause(use)
    assert sum(shares.values()) == pytest.approx(total)
    assert sum(costs.by_tokens(use).values()) == pytest.approx(total)
    for name, usd in shares.items():
        others = costs.platform_usd([t for n, t in use.items() if n != name])
        assert total - others <= usd <= costs.platform_usd([use[name]])


def test_a_batch_waits_while_no_gpu_runs_and_a_chat_goes_to_the_api():
    api = fakes.Place("api")
    entrance = fakes.Door(None, api)
    assert entrance.ask("a batch", "batch", left=3600) == "wait"
    assert entrance.ask("a chat", "chat", clean=True) == "api"
    assert entrance.ask("a chat with a name in it", "chat") == "person"
    assert api.seen == ["a chat"]
    entrance.close(), api.close()


def test_nothing_is_rented_until_a_machine_is_free():
    session = cluster_session()
    free = {"amd": 0, "intel": 0}

    def call(method, path, body=None, query=None):
        if path.startswith("/iam"):
            return {"metadata": {"parentId": "tenant"}}
        assert query["parentId"] == "tenant"
        items = []
        for host, machine in C.L40S_HOSTS.items():
            platform, preset = machine.split("/")
            items.append({"spec": {"region": "eu-north1", "computeInstance": {
                              "platform": platform, "preset": {"name": preset}}},
                          "status": {"onDemand": {"available": str(free[host])},
                                     "preemptible": {"available": "4"}}})  # fmt: skip
        return {"items": items}

    api, hosts = C.Nebius("project", call), [C.L40S_HOSTS["amd"], C.L40S_HOSTS["intel"]]
    assert api.advice("eu-north1")[hosts[0]] == {"on demand": 0, "preemptible": 4}
    with pytest.raises(SystemExit, match="nothing was rented"):
        session.free_machine(api, "eu-north1", hosts, 1, False, time.time())
    assert session.free_machine(api, "eu-north1", hosts, 1, True, time.time()) == hosts[0]
    free["intel"] = 1
    assert session.free_machine(api, "eu-north1", hosts, 1, False, time.time()) == hosts[1]


def test_a_provider_that_does_not_tell_does_not_stop_the_session():
    def refused(*args):
        raise RuntimeError("Nebius GET: HTTP 403")

    session = cluster_session()
    api = C.Nebius("project", refused)
    assert session.free_machine(api, "eu-north1", ["a", "b"], 1, False, time.time()) == "a"


def test_a_failed_creation_counts_as_a_refusal():
    event = {"occurrenceCount": "2", "lastOccurrence": {"code": "ComputeInstanceOperationFailed"}}
    group = {"metadata": {"id": "g", "name": "gpu"}, "status": {"events": [event]}}
    assert C.Nebius("p", lambda *a: {"items": [group]}).refusals("c") == 2


def test_a_log_that_breaks_off_is_followed_again(tmp_path):
    session = cluster_session()
    kubectl = tmp_path / "kubectl"  # breaks off in the middle of its second line, once
    kubectl.write_text(f"""#!/bin/bash
if [ -e {tmp_path}/broken ]; then printf '{{"id": 1}}\\n{{"id": 2}}\\n{{"id": 3}}\\n'; exec sleep 60; fi
touch {tmp_path}/broken; printf '{{"id": 1}}\\n{{"id"'
""")
    kubectl.chmod(0o755)

    class Kube:
        base = [str(kubectl)]

        def get(self, *args):
            return {"items": [{"metadata": {"name": "gateway-1"}}]}

    with session.gateway_lines(Kube()) as lines:
        pass
    assert {x["id"] for x in lines} >= {2, 3}


def test_a_load_survives_a_broken_connection_and_runs_once(tmp_path, monkeypatch):
    session = cluster_session()
    kubectl = tmp_path / "kubectl"  # does what it is asked, and every second time says it failed
    kubectl.write_text(f"""#!/bin/bash
while [ $# -gt 0 ] && [ "$1" != "--" ]; do shift; done
shift; [ $# -gt 0 ] && "$@"
n=$(cat {tmp_path}/n 2>/dev/null || echo 0); echo $((n + 1)) > {tmp_path}/n
if [ $((n % 2)) = 0 ]; then echo "read: connection reset by peer" >&2; exit 1; fi
""")
    kubectl.chmod(0o755)
    kube = session.Kube()
    kube.base = [str(kubectl)]
    monkeypatch.setattr(session, "WORK", str(tmp_path / "work"))
    monkeypatch.setattr(session, "PLAYER", f"echo x >> {tmp_path}/runs; sed s/turn/seen/")
    monkeypatch.setattr(session.time, "sleep", lambda s, real=session.time.sleep: real(s / 100))
    asked = traffic.day(15, 1, (10, 10.05))
    rows = session.play(kube, asked, 36000.0)
    assert len(rows) == len(asked) and all("seen" in r for r in rows)
    assert (tmp_path / "runs").read_text() == "x\n"


def test_a_trace_joins_the_two_logs_by_id_and_never_compares_their_clocks():
    from lab.ops import trace

    usage = {"prompt_tokens": 100, "completion_tokens": 11,
             "prompt_tokens_details": {"cached_tokens": 80}}  # fmt: skip
    caller = [
        {"id": "agent-1.1", "due": 9.0, "sent": 9.0, "first": 11.0, "end": 12.0, "status": 200, "usage": usage},
        {"id": "agent-1.0", "due": 1.0, "sent": 1.0, "first": 1.5, "end": 3.5, "status": 200, "usage": usage},
        {"id": "chat-1.0", "due": 0.0, "sent": 0.0, "first": 1.0, "end": 2.0, "status": 200, "usage": usage},
        {"id": "agent-2.0", "due": 0.0, "sent": 0.0, "first": None, "end": 2.0, "status": 503, "usage": None},
    ]  # fmt: skip
    # the gateway's clock runs an hour ahead: only its durations count
    gateway = [{"id": i, "class": c, "at": 3600.0 + t, "first": f, "replica": "a"} for i, c, t, f in (
        ("agent-1.0", "agent", 1.0, 0.4), ("agent-1.1", "agent", 9.0, 1.9), ("chat-1.0", "chat", 0.0, 1.0))]  # fmt: skip
    (t,) = trace.traces(caller, gateway, "agent")
    assert t.task == "agent-1" and [s.id for s in t.spans] == ["agent-1.0", "agent-1.1"]
    assert t.shape == (2, 22) and t.waiting == 2.5 and t.writing == 3.0 and t.seconds == 5.5
    assert t.spans[0].between == pytest.approx(0.1) and t.spans[0].pace == pytest.approx(0.2)
    assert t.spans[0].cached == 0.8
    with pytest.raises(KeyError):
        trace.traces(caller, gateway[1:], "agent")


def test_a_card_that_stays_all_day_costs_the_same_at_every_load_and_a_night_grows_with_its_work():
    from lab.ops import costs

    use = {"a": costs.Team(1_000_000, gpu_seconds=600.0), "b": costs.Team(1_000_000, api=0.5)}
    card = costs.always().usd + costs.small_nodes()
    assert costs.usd_per_million(use, 1, all_day=True) == pytest.approx(card / 2)
    assert costs.usd_per_million(use, 10, all_day=True) == pytest.approx(card / 20)
    bill = costs.small_nodes() + costs.night(6000.0).usd + 5.0
    assert costs.usd_per_million(use, 10) == pytest.approx(bill / 20)


def test_the_turns_of_a_conversation_stay_together_although_their_prompts_grow():
    names = ["a", "b"]
    turns = [list(range(n)) for n in (1215, 1633, 1765, 2100)]  # as long as the recorded tickets
    chosen = {}
    for by in ("conversation", "prefix"):
        pool = gateway.Pool(lambda: names, by=by)
        chosen[by] = []
        for i in range(40):
            row = []
            for t in turns:  # one after the other, as an agent sends them
                row.append(pool.take(gateway.prefix_of([i, *t]), set(), f"ticket {i}"))
                pool.give_back(row[-1], False)
            chosen[by].append(len(set(row)))
    assert set(chosen["conversation"]) == {1}
    assert 2 in chosen["prefix"]  # a prompt shorter than the prefix is a new key at every turn
    unnamed = gateway.Pool(lambda: names)
    assert unnamed.take("x", set()) == gateway.pick("x", {"a": 0, "b": 0})


def test_an_api_that_hangs_costs_half_a_second_once_and_not_minutes_each_time():
    hole = socket.create_server(("127.0.0.1", 0), backlog=0)  # accepts nothing: SYNs go unanswered
    full = []
    while len(full) < 8:  # fill its queue until a connection hangs
        s = socket.socket()
        s.settimeout(0.2)
        full.append(s)
        try:
            s.connect(hole.getsockname())
        except TimeoutError:
            break
    else:
        pytest.skip("this system accepts connections that nobody takes")
    own, api = (
        fakes.Place("own"),
        SimpleNamespace(address=f"http://127.0.0.1:{hole.getsockname()[1]}"),
    )
    door = fakes.Door(own, api)
    took = []
    for i in range(4):
        begin = time.monotonic()
        assert door.ask(f"chat {i}", "chat", clean=True) == "own"
        took.append(time.monotonic() - begin)
    assert 0.4 < took[0] < 1.0 and max(took[1:]) < 0.3
    g = door.gateway
    g.api_down = 0.0  # the pause is over: one request tries, the next does not wait for it
    assert g.api_answers() and not g.api_answers()
    g.api_was(failed=False)
    assert g.api_answers() and g.api_answers()
    door.close(), own.close(), hole.close(), [s.close() for s in full]


def test_a_place_that_has_accepted_may_answer_slowly():
    line = gateway.opener(0.2)
    slow = fakes.Place("slow")
    post = slow.server.RequestHandlerClass.do_POST
    slow.server.RequestHandlerClass.do_POST = lambda self: (time.sleep(0.6), post(self))[1]
    request = urllib.request.Request(slow.address, b'{"prompt": "x"}')
    assert line.open(request, timeout=5).status == 200
    slow.close()
