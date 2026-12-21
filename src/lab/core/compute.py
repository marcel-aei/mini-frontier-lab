"""Rented GPU machines behind one interface, so that the provider can be exchanged.

Two implementations: GCP (Compute Engine through ``gcloud``) and Nebius (its REST API). Another
provider implements ``Provider`` below, adds its prices to ``lab.core.cost.MACHINES`` under a key
of its own, the plans' machines there (``lab.pretrain.gpu.Plan.elsewhere``), and its name to
``PROVIDERS``; the startup script, the store and the training code stay as they are.

A training or evaluation run needs four things from a provider, and nothing else:

- **launch** a machine of a given type with a startup script, under a name that carries the
  run id and the time after which the machine must be gone (its deadline);
- **list** the lab's machines (every name starts with ``lab-``);
- **terminate** one of them;
- a **price** per machine hour, which lives in ``lab.core.cost.MACHINES`` like every price.

The startup script (``scripts/gpu/run.sh``) is the same on every provider. It checks out the
commit, installs PyTorch, fetches the data from the object store (``lab.core.store``), runs the
plan and copies the results back; only the last line differs: how a machine deletes itself.
Training code and records never see the provider.

Three safeguards hold on every provider: the training loop stops at a time limit derived from
the money the run may spend; the machine deletes itself at its deadline (on GCP also through
``--max-run-duration``); and ``deadline_passed`` lets a scheduled job delete any machine whose
deadline has passed, which is the only safeguard that works when a machine has hung.

Nothing here runs on its own: ``scripts/gpu/ctl.py`` calls it, from the workflow *Train on GPU*
that the owner of the project starts by hand for every run.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass

PREFIX = "lab-"
_DEADLINE = re.compile(r"-u(\d{10})$")


@dataclass(frozen=True)
class Instance:
    """One of the lab's machines at a provider."""

    provider: str
    id: str
    name: str
    status: str
    where: str = ""  # zone or region

    @property
    def deadline(self) -> int | None:
        """Unix time after which the machine must be gone, read from its name."""
        m = _DEADLINE.search(self.name)
        return int(m.group(1)) if m else None


def instance_name(run_id: str, deadline: float) -> str:
    """``lab-<run id>-u<deadline>``: lowercase, short enough for every provider (63 characters)."""
    name = f"{PREFIX}{run_id}-u{int(deadline)}"
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", name):
        raise ValueError(f"not a valid machine name: {name}")
    return name


def deadline_passed(instances: list[Instance], now: float | None = None) -> list[Instance]:
    """The lab's machines whose deadline has passed (machines without one are left alone)."""
    now = time.time() if now is None else now
    return [
        i
        for i in instances
        if i.name.startswith(PREFIX) and i.deadline is not None and i.deadline < now
    ]


class CapacityError(RuntimeError):
    """No machine of this type is free right now; another zone, region or time may have one."""


class Provider:
    """What the lab needs from a GPU provider."""

    name: str = ""
    spot: bool = False  # whether ``launch`` rents interruptible machines at the Spot price
    where: str = ""  # the key of ``lab.core.cost.MACHINES`` for this provider's prices

    def launch(self, name: str, machine: str, script: str, max_seconds: int, plan: str) -> str:
        """Start ``machine`` running ``script``; returns where it runs. Raises CapacityError."""
        raise NotImplementedError

    def instances(self) -> list[Instance]:
        raise NotImplementedError

    def terminate(self, instance: Instance) -> None:
        raise NotImplementedError

    def self_terminate(self) -> str:
        """The shell function ``self_terminate`` that the startup script calls at its end."""
        raise NotImplementedError

    def price_now(self, machine: str) -> float | None:
        """USD per hour the provider asks right now, if its API says; the launcher refuses a
        price above the table in ``lab.core.cost``."""
        return None

    def machine_env(self) -> dict[str, str]:
        """Variables the machine itself needs, e.g. a key with which it deletes itself."""
        return {}

    @property
    def native_store(self) -> bool:
        """Whether the machine reaches the bucket without the store's key (GCP: its account)."""
        return False


# --- Google Cloud ------------------------------------------------------------------------------

ZONES = {
    "europe-west4": ["europe-west4-a", "europe-west4-b", "europe-west4-c"],
    "us-central1": ["us-central1-a", "us-central1-b", "us-central1-c", "us-central1-f"],
}
IMAGE_FAMILY = "common-cu129-ubuntu-2404-nvidia-580"
IMAGE_PROJECT = "deeplearning-platform-release"
ACCELERATOR = {"g2-standard-8": "nvidia-l4", "g2-standard-4": "nvidia-l4"}  # a2/a3 include theirs
_CAPACITY = ("ZONE_RESOURCE_POOL_EXHAUSTED", "STOCKOUT", "does not exist in zone", "not available")


class GCP(Provider):
    """Compute Engine through ``gcloud``: a Spot or on-demand VM that GCP deletes at its
    ``--max-run-duration`` whatever happens inside it."""

    name = "gcp"
    native_store = True

    def __init__(
        self,
        project: str,
        region: str,
        service_account: str,
        spot: bool = True,
        disk_gb: int = 100,
        run: Callable = subprocess.run,
    ):
        self.project, self.where, self.service_account = project, region, service_account
        self.spot, self.disk_gb, self.run = spot, disk_gb, run

    def command(self, name: str, machine: str, script_file: str, max_seconds: int, plan: str):
        cmd = [
            "gcloud",
            "compute",
            "instances",
            "create",
            name,
            f"--project={self.project}",
            f"--machine-type={machine}",
            "--provisioning-model=" + ("SPOT" if self.spot else "STANDARD"),
            "--instance-termination-action=DELETE",
            f"--max-run-duration={max_seconds}s",
            "--maintenance-policy=TERMINATE",
            f"--image-family={IMAGE_FAMILY}",
            f"--image-project={IMAGE_PROJECT}",
            f"--boot-disk-size={self.disk_gb}GB",
            f"--service-account={self.service_account}",
            "--scopes=cloud-platform",
            f"--labels=lab=training,plan={plan}",
            f"--metadata-from-file=startup-script={script_file}",
        ]
        if machine in ACCELERATOR:
            cmd.append(f"--accelerator=count=1,type={ACCELERATOR[machine]}")
        return cmd

    def launch(self, name, machine, script, max_seconds, plan, dry_run=False) -> str:
        path = f"/tmp/{name}.sh"
        with open(path, "w") as f:
            f.write(script)
        base = self.command(name, machine, path, max_seconds, plan)
        for zone in ZONES[self.where]:
            cmd = [*base, f"--zone={zone}"]
            if dry_run:
                return " ".join(cmd)
            result = self.run(cmd, capture_output=True, text=True)
            if result.returncode == 0:
                return zone
            print(result.stderr.strip())
            if not any(c.lower() in result.stderr.lower() for c in _CAPACITY):
                raise RuntimeError("not started: an error that another zone would not fix")
        raise CapacityError(f"no zone of {self.where} had capacity for {machine}")

    def instances(self) -> list[Instance]:
        out = self.run(
            [
                "gcloud",
                "compute",
                "instances",
                "list",
                f"--project={self.project}",
                "--filter=labels.lab=training",
                "--format=json",
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        return [
            Instance("gcp", str(v["id"]), v["name"], v["status"], v["zone"].rsplit("/", 1)[-1])
            for v in json.loads(out or "[]")
        ]

    def terminate(self, instance: Instance) -> None:
        self.run(
            [
                "gcloud",
                "compute",
                "instances",
                "delete",
                instance.name,
                f"--zone={instance.where}",
                f"--project={self.project}",
                "--quiet",
            ],
            check=True,
        )

    def self_terminate(self) -> str:
        return (
            "self_terminate() {\n"
            '  md() { curl -sf -H "Metadata-Flavor: Google" '
            '"http://metadata.google.internal/computeMetadata/v1/instance/$1"; }\n'
            '  gcloud compute instances delete "$(md name)" '
            "--zone \"$(md zone | awk -F/ '{print $NF}')\" --quiet\n"
            "}\n"
        )


# --- Nebius -------------------------------------------------------------------------------------

NEBIUS_API = "https://api.nebius.cloud"
NEBIUS_IMAGE_FAMILY = "ubuntu24.04-cuda13.0"  # Ubuntu with the NVIDIA driver
_NEBIUS_CAPACITY = ("resource_exhausted", "not enough", "no capacity", "insufficient")


def cloud_config(script: str) -> str:
    """The startup script as cloud-init YAML (Nebius accepts only that): written to a file and
    started in the background, so that cloud-init finishes while the run goes on."""
    data = base64.b64encode(script.encode()).decode()
    return (
        "#cloud-config\n"
        "write_files:\n"
        "  - path: /opt/lab-run.sh\n"
        "    permissions: '0755'\n"
        "    encoding: b64\n"
        f"    content: {data}\n"
        "runcmd:\n"
        '  - [sh, -c, "setsid nohup bash /opt/lab-run.sh > /dev/null 2>&1 &"]\n'
    )


class Nebius(Provider):
    """Nebius AI Cloud through its REST API, on demand. A machine is created with a service
    account of its own (``service_account``) whose only use is to delete the machine: the
    startup script asks the metadata service for that account's token and the machine's id, so no
    key travels to the machine. Where the launcher may not hand out that account, the machine starts
    without it and powers itself off instead: with ``recoveryPolicy FAIL`` Nebius treats that as a
    failure, does not start it again and stops charging for it; the watchdog deletes it later.
    Nebius has no maximum run duration, so the deadline in the script and the watchdog are the
    safeguards. With ``preemptible`` the machine takes the spot price of the moment (Nebius
    publishes no fixed one, so the time limit is still computed from the on-demand price, an
    upper bound) and Nebius may stop it at any time; a stopped machine costs no GPU time, and
    the watchdog deletes it. That is for short measurements when no regular machine is free."""

    name = "nebius"
    where = "nebius"  # one price everywhere: the key of lab.core.cost.MACHINES
    spot = False  # preemptible prices move with demand, so the lab rents on demand

    def __init__(
        self,
        project: str,
        service_account: str,
        token: str,
        subnet: str = "",
        disk_gb: int = 100,
        call: Callable | None = None,
        sleep: Callable = time.sleep,
        preemptible: bool = False,
    ):
        self.project, self.service_account, self.token = project, service_account, token
        self.subnet, self.disk_gb, self.sleep = subnet, disk_gb, sleep
        self.preemptible = preemptible
        self.call = call or self._http

    def _http(self, method: str, path: str, body: dict | None = None, query: dict | None = None):
        url = NEBIUS_API + path + ("?" + urllib.parse.urlencode(query) if query else "")
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("Authorization", f"Bearer {self.token}")
        req.add_header("Content-Type", "application/json")
        # the API's firewall refuses urllib's default agent (Cloudflare error 1010)
        req.add_header("User-Agent", "lab-gpu-ctl/1.0")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")
            if e.code == 429 or any(c in text.lower() for c in _NEBIUS_CAPACITY):
                raise CapacityError(f"Nebius: {text[:300]}") from e
            raise RuntimeError(f"Nebius {method} {path}: HTTP {e.code} {text[:500]}") from e

    def body(self, name: str, machine: str, script: str, plan: str) -> dict:
        """The request that creates the machine; ``machine`` is ``platform/preset``."""
        platform, preset = machine.split("/")
        nic = {"name": "eth0", "ipAddress": {}, "publicIpAddress": {}}
        pricing = (
            {"preemptible": {"onPreemption": "STOP"}, "followsSpotPrice": {}}
            if self.preemptible
            else {}
        )
        if self.subnet:
            nic["subnetId"] = self.subnet
        return {
            "metadata": {
                "parentId": self.project,
                "name": name,
                "labels": {"lab": "training", "plan": plan},
            },
            "spec": {
                "resources": {"platform": platform, "preset": preset},
                "bootDisk": {
                    "attachMode": "READ_WRITE",
                    "managedDisk": {  # deleted with the machine
                        "name": f"{name}-boot",
                        "spec": {
                            "type": "NETWORK_SSD",
                            "sizeGibibytes": str(self.disk_gb),
                            "sourceImageFamily": {"imageFamily": NEBIUS_IMAGE_FAMILY},
                        },
                    },
                },
                "networkInterfaces": [nic],
                "cloudInitUserData": cloud_config(script),
                "serviceAccountId": self.service_account,
                "recoveryPolicy": "FAIL",  # also the only policy a preemptible machine takes
                **pricing,
            },
        }

    def launch(self, name, machine, script, max_seconds, plan, dry_run=False) -> str:
        body = self.body(name, machine, script, plan)
        if dry_run:
            shown = {**body, "spec": {**body["spec"], "cloudInitUserData": "<startup script>"}}
            return json.dumps(shown, indent=1)
        if not (self.project and self.service_account and self.token):
            raise RuntimeError("Nebius needs NEBIUS_PROJECT_ID, NEBIUS_MACHINE_SA and a token")
        try:
            self.call("POST", "/compute/v1/instances", body)
        except RuntimeError as e:
            if "PermissionDenied" not in str(e):
                raise
            # the launcher may create machines but not hand them an account: start it without
            # one; the machine then cannot delete itself and powers off instead (see below)
            print("Nebius refused to attach the service account; starting without it")
            del body["spec"]["serviceAccountId"]
            self.call("POST", "/compute/v1/instances", body)
        for _ in range(30):  # creation is asynchronous: wait until it runs or fails
            self.sleep(10)
            state = next((i.status for i in self.instances() if i.name == name), "")
            if state == "RUNNING":
                return "nebius"
            if state == "ERROR":
                raise RuntimeError(f"Nebius could not start {name}: see the console")
        return "nebius (still starting)"

    def instances(self) -> list[Instance]:
        found, token = [], ""
        while True:
            query = {"parentId": self.project, "pageSize": "100"}
            if token:
                query["pageToken"] = token
            page = self.call("GET", "/compute/v1/instances", None, query)
            for v in page.get("items", []):
                if v.get("metadata", {}).get("labels", {}).get("lab") != "training":
                    continue
                found.append(
                    Instance(
                        "nebius",
                        v["metadata"]["id"],
                        v["metadata"]["name"],
                        v.get("status", {}).get("state", ""),
                        "nebius",
                    )
                )
            token = page.get("nextPageToken", "")
            if not token:
                return found

    def terminate(self, instance: Instance) -> None:
        self.call("DELETE", f"/compute/v1/instances/{instance.id}")

    def self_terminate(self) -> str:
        return (
            "self_terminate() {\n"
            '  md() { curl -sf -H "Metadata: true" "http://metadata.nebius.internal/v1/$1"; }\n'
            '  curl -sf -A lab-gpu-ctl/1.0 -X DELETE -H "Authorization: Bearer $(md iam/sa/token/access_token)" '
            f'"{NEBIUS_API}/compute/v1/instances/$(md instance-data/id)" '
            '|| echo "== could not delete this machine: powering off, the watchdog deletes it"\n'
            # A delete the API accepts can still leave the machine running (seen: the plan went
            # on for half an hour past its deadline); powered off, a machine costs no GPU time.
            "  sleep 30; shutdown -h now\n"
            "}\n"
        )


def from_env(name: str, spot: bool = True, env=os.environ, preemptible: bool = False) -> Provider:
    """The provider ``name`` with its settings from the environment (the workflow's variables);
    ``preemptible`` applies to Nebius only."""
    if name == "gcp":
        return GCP(
            env.get("GCP_PROJECT", ""),
            env.get("GCP_REGION", "europe-west4"),
            env.get("GCP_TRAINER_SA", ""),
            spot=spot,
        )
    if name == "nebius":
        return Nebius(
            env.get("NEBIUS_PROJECT_ID", ""),
            env.get("NEBIUS_MACHINE_SA", ""),
            env.get("NEBIUS_TOKEN", ""),
            subnet=env.get("NEBIUS_SUBNET_ID", ""),
            preemptible=preemptible,
        )
    raise ValueError(f"unknown provider {name}: {PROVIDERS}")


PROVIDERS = ("gcp", "nebius")  # a further provider implements Provider and is added here
