"""The provider interface for GPU runs and the object store (no network, no cloud)."""

import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab.core import compute, store
from lab.core.cost import MACHINES, MachinePrice, machine_price

ROOT = Path(__file__).resolve().parents[1]


def test_instance_name_carries_the_deadline():
    name = compute.instance_name("smoke-12", 1_800_000_000)
    assert name == "lab-smoke-12-u1800000000"
    assert compute.Instance("gcp", "1", name, "RUNNING").deadline == 1_800_000_000
    assert compute.Instance("gcp", "1", "other-vm", "RUNNING").deadline is None
    with pytest.raises(ValueError):
        compute.instance_name("Smoke_12", 1_800_000_000)


def test_watchdog_finds_only_lab_machines_past_their_deadline():
    machines = [
        compute.Instance("gcp", "1", "lab-a-u1000000000", "RUNNING"),
        compute.Instance("gcp", "2", "lab-b-u3000000000", "RUNNING"),
        compute.Instance("gcp", "3", "lab-c", "RUNNING"),
        compute.Instance("gcp", "4", "web-u1000000000", "RUNNING"),
    ]
    assert [i.id for i in compute.deadline_passed(machines, now=2_000_000_000)] == ["1"]


def fake_run(errors):
    calls = []

    def run(cmd, **kw):
        calls.append(cmd)
        err = errors.pop(0) if errors else ""
        return SimpleNamespace(returncode=1 if err else 0, stderr=err, stdout="[]")

    return run, calls


def test_gcp_tries_the_next_zone_when_one_is_out_of_capacity():
    run, calls = fake_run(["ZONE_RESOURCE_POOL_EXHAUSTED"])
    gcp = compute.GCP("p", "europe-west4", "sa@p", spot=False, run=run)
    zone = gcp.launch("lab-x-u1800000000", "g2-standard-8", "#!/bin/bash\n", 3600, "smoke")
    assert zone == "europe-west4-b"
    assert "--provisioning-model=STANDARD" in calls[0]
    assert "--max-run-duration=3600s" in calls[0]
    assert "--accelerator=count=1,type=nvidia-l4" in calls[0]
    assert "--labels=lab=training,plan=smoke" in calls[0]


def test_gcp_gives_up_on_errors_another_zone_would_not_fix():
    run, _ = fake_run(["Quota 'GPUS_ALL_REGIONS' exceeded"])
    gcp = compute.GCP("p", "europe-west4", "sa@p", run=run)
    with pytest.raises(RuntimeError, match="not started"):
        gcp.launch("lab-x-u1800000000", "g2-standard-8", "", 3600, "smoke")
    run, _ = fake_run(["STOCKOUT"] * 3)
    gcp = compute.GCP("p", "europe-west4", "sa@p", run=run)
    with pytest.raises(compute.CapacityError):
        gcp.launch("lab-x-u1800000000", "g2-standard-8", "", 3600, "smoke")


def test_store_picks_s3_only_with_all_three_variables():
    env = {v: "x" for v in store.S3_VARS}
    assert store.backend(env) == "s3"
    assert store.backend({**env, "STORE_ENDPOINT": ""}) == "gcloud"
    assert store.split("gs://bucket/a/b") == ("bucket", "a/b")
    with pytest.raises(ValueError):
        store.split("s3://bucket/a")


def test_store_upload_names_files_like_gcloud(tmp_path, monkeypatch):
    for v in store.S3_VARS:
        monkeypatch.setenv(v, "x")
    sent = []
    monkeypatch.setattr(
        store, "_s3", lambda: SimpleNamespace(upload_file=lambda f, b, k: sent.append((b, k)))
    )
    (tmp_path / "run" / "ckpt").mkdir(parents=True)
    (tmp_path / "run" / "a.json").write_text("{}")
    (tmp_path / "run" / "ckpt" / "w.pt").write_text("")
    store.upload(tmp_path / "run" / "a.json", "gs://b/runs/7/")
    store.upload(tmp_path / "run", "gs://b/runs/7/")
    store.upload(tmp_path / "run" / "a.json", "gs://b/runs/7/vm.json")
    assert sent == [
        ("b", "runs/7/a.json"),
        ("b", "runs/7/run/a.json"),
        ("b", "runs/7/run/ckpt/w.pt"),
        ("b", "runs/7/vm.json"),
    ]
    store.upload(tmp_path / "run", None)  # no store: nothing happens


def test_a_machine_without_spot_price_is_refused_for_spot(monkeypatch):
    monkeypatch.setitem(
        MACHINES, ("gpu-x", "elsewhere"), MachinePrice("gpu-x", 1, "H100", 2.0, None, "elsewhere")
    )
    assert machine_price("gpu-x", "elsewhere", spot=False) == 2.0
    with pytest.raises(ValueError):
        machine_price("gpu-x", "elsewhere", spot=True)


def test_a_plan_moves_to_another_provider_only_with_a_machine_there():
    from dataclasses import replace

    from lab.pretrain.gpu import PLANS, at

    main = PLANS["main"]
    assert at(main, "europe-west4") is main
    with pytest.raises(ValueError):
        at(main, "elsewhere")
    moved = at(replace(main, elsewhere=(("elsewhere", "gpu-x"),)), "elsewhere")
    assert moved.machine == "gpu-x" and moved.hours == main.hours


def test_the_composed_startup_script_is_valid_bash(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("ctl", ROOT / "scripts" / "gpu" / "ctl.py")
    ctl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctl)
    gcp = compute.GCP("p", "europe-west4", "sa@p")
    text = ctl.script(gcp, {"PLAN": "smoke", "ARGS": "--steps 10 'a b'"})
    assert "self_terminate()" in text and "export PLAN=smoke" in text
    (tmp_path / "s.sh").write_text(text)
    assert subprocess.run(["bash", "-n", str(tmp_path / "s.sh")]).returncode == 0


def fake_nebius(states):
    """A Nebius API that answers list calls with one machine in the given states, in turn."""
    calls = []

    def call(method, path, body=None, query=None):
        calls.append((method, path, body, query))
        if method == "GET":
            state = states.pop(0) if states else "RUNNING"
            item = {"metadata": {"id": "ci-1", "name": "lab-x-u1800000000"}, "status": {}}
            item["metadata"]["labels"] = {"lab": "training"}
            item["status"]["state"] = state
            other = {"metadata": {"id": "ci-2", "name": "web", "labels": {}}, "status": {}}
            return {"items": [item, other]}
        return {}

    nebius = compute.Nebius("project-1", "sa-1", "token", call=call, sleep=lambda s: None)
    return nebius, calls


def test_nebius_creates_a_machine_that_cannot_restart_itself():
    nebius, calls = fake_nebius(["CREATING", "STARTING", "RUNNING"])
    machine = "gpu-h100-sxm/8gpu-128vcpu-1600gb"
    assert nebius.launch("lab-x-u1800000000", machine, "#!/bin/bash\n", 3600, "main") == "nebius"
    method, path, body, _ = calls[0]
    assert (method, path) == ("POST", "/compute/v1/instances")
    assert body["metadata"]["labels"] == {"lab": "training", "plan": "main"}
    assert body["spec"]["resources"] == {
        "platform": "gpu-h100-sxm",
        "preset": "8gpu-128vcpu-1600gb",
    }
    assert body["spec"]["recoveryPolicy"] == "FAIL" and body["spec"]["serviceAccountId"] == "sa-1"
    assert len(calls) == 4  # three looks until it runs
    assert "preemptible" not in body["spec"]  # on demand unless asked


def test_nebius_preemptible_machine_follows_the_spot_price():
    nebius, calls = fake_nebius(["RUNNING"])
    nebius.preemptible = True
    nebius.launch("lab-x-u1800000000", "gpu-h100-sxm/8gpu-128vcpu-1600gb", "", 600, "hw-multi")
    spec = calls[0][2]["spec"]
    assert spec["preemptible"] == {"onPreemption": "STOP"} and spec["followsSpotPrice"] == {}
    assert spec["recoveryPolicy"] == "FAIL"


def test_nebius_lists_and_deletes_only_lab_machines():
    nebius, calls = fake_nebius([])
    found = nebius.instances()
    assert [(i.id, i.status) for i in found] == [("ci-1", "RUNNING")]
    nebius.terminate(found[0])
    assert calls[-1][:2] == ("DELETE", "/compute/v1/instances/ci-1")
    nebius, _ = fake_nebius(["ERROR"])
    with pytest.raises(RuntimeError):
        nebius.launch("lab-x-u1800000000", "gpu-h100-sxm/1gpu-16vcpu-200gb", "", 600, "smoke")


def test_every_provider_has_prices_for_the_gpu_plans():
    from lab.pretrain.gpu import PLANS, at, estimate

    for name in compute.PROVIDERS:
        p = compute.from_env(name, env={})
        for plan in ("smoke", "sweep", "main"):
            est = estimate(at(PLANS[plan], p.where), p.where, spot=p.spot)
            assert est["max_usd"] > 0
    with pytest.raises(ValueError):
        compute.from_env("elsewhere", env={})


def test_nebius_self_termination_is_valid_bash(tmp_path):
    nebius, _ = fake_nebius([])
    (tmp_path / "s.sh").write_text(nebius.self_terminate())
    assert subprocess.run(["bash", "-n", str(tmp_path / "s.sh")]).returncode == 0


def test_nebius_gets_the_script_as_cloud_config():
    import base64

    import yaml

    text = compute.cloud_config("#!/bin/bash\necho 'a: b'\n")
    assert text.startswith("#cloud-config\n")
    config = yaml.safe_load(text)
    assert base64.b64decode(config["write_files"][0]["content"]).decode().endswith("'a: b'\n")
    assert "lab-run.sh" in config["runcmd"][0][2]


def test_nebius_starts_without_the_account_when_it_may_not_attach_it():
    nebius, calls = fake_nebius([])
    inner = nebius.call

    def call(method, path, body=None, query=None):
        if method == "POST" and "serviceAccountId" in body["spec"]:
            calls.append((method, path, body, query))
            raise RuntimeError('Nebius POST: HTTP 403 {"code":"PermissionDenied"}')
        return inner(method, path, body, query)

    nebius.call = call
    nebius.launch("lab-x-u1800000000", "gpu-h100-sxm/1gpu-16vcpu-200gb", "", 600, "smoke")
    posts = [c for c in calls if c[0] == "POST"]
    assert len(posts) == 2 and "serviceAccountId" not in posts[1][2]["spec"]


def test_store_check_writes_reads_and_deletes_one_object(monkeypatch):
    objects = {}

    class FakeS3:
        def put_object(self, Bucket, Key, Body):
            objects[(Bucket, Key)] = Body

        def get_object(self, Bucket, Key):
            return {"Body": SimpleNamespace(read=lambda: objects[(Bucket, Key)])}

        def list_objects_v2(self, **kw):
            return {}

        def delete_object(self, Bucket, Key):
            del objects[(Bucket, Key)]

    monkeypatch.setattr(store, "_s3", FakeS3)
    store.check("gs://b/runs/")
    assert objects == {}
