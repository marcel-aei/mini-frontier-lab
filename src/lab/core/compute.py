"""Rented GPU machines behind one interface, so that the provider can be exchanged.

GCP is the one implementation so far. Another provider (one with on-demand GPUs and an HTTP API)
implements ``Provider`` below, adds its prices to ``lab.core.cost.MACHINES`` under a key of its
own, the plans' machines there (``lab.pretrain.gpu.Plan.elsewhere``), and its name to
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

import json
import re
import subprocess
import time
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


PROVIDERS = ("gcp",)  # a second provider implements Provider and is added here
