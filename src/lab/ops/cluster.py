"""A rented Kubernetes cluster that cannot leave the EU and cannot be forgotten.

A cluster is a control plane and groups of nodes. ``ClusterSpec`` describes both as data, and
three rules are checked on that data before anything is rented:

* **Region.** Every node runs in a region of the EU (``check``): the installer batches may only
  be processed there (chapter 06).
* **Money.** ``usd_per_hour`` is the price with every group at its largest size, on demand. The
  time a session may take follows from it and from the money it may spend.
* **An end.** The cluster's name carries its deadline, like the name of a training machine
  (``lab.core.compute``), so that the watchdog recognizes a forgotten one.

``Nebius`` talks to the provider's REST API for managed Kubernetes. ``scripts/gpu/cluster.py``
creates a cluster, runs one measurement on it and deletes it, all in one job.
"""

from __future__ import annotations

import base64
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from lab.core import compute
from lab.core.cost import machine_price

# The name does not say it: eu-north2 is in Iceland, which is not a member of the EU.
EU_REGIONS = {
    "eu-north1": "Finland",
    "eu-south1": "Spain",
    "eu-west1": "France",
    "eu-west2": "France",
}
VERSION = "1.36"
SYSTEM = "cpu-d3/4vcpu-16gb"
# The same card beside two kinds of host. Which one is free changes by the day.
L40S_HOSTS = {"amd": "gpu-l40s-d/1gpu-16vcpu-96gb", "intel": "gpu-l40s-a/1gpu-8vcpu-32gb"}
L40S = L40S_HOSTS["amd"]
GPU_TAINT = "nvidia.com/gpu"  # only pods that ask for a GPU may stand on a GPU node


@dataclass(frozen=True)
class Group:
    """Nodes of one kind; ``least`` smaller than ``most`` lets the cluster change their number."""

    name: str
    machine: str  # platform/preset, priced in lab.core.cost.MACHINES
    least: int
    most: int
    disk_gb: int = 64
    preemptible: bool = False
    pull: str = ""  # "PARALLEL": the layers of an image are fetched and unpacked at the same time

    @property
    def gpu(self) -> bool:
        raise NotImplementedError


@dataclass(frozen=True)
class ClusterSpec:
    region: str = "eu-north1"
    groups: tuple[Group, ...] = field(
        default=(Group("system", SYSTEM, 2, 2), Group("gpu", L40S, 0, 1, disk_gb=200))
    )
    version: str = VERSION

    def usd_per_hour(self) -> float:
        """With every group at its largest size and on demand: the most an hour can cost (a
        calculation; the control plane is free, disks add less than 0.03 USD)."""
        raise NotImplementedError

    def idle_usd_per_hour(self) -> float:
        """What the cluster costs while nothing runs on it."""
        raise NotImplementedError

    def seconds_for(self, max_usd: float, reserve: float = 900.0) -> float:
        """How long a session may last so that it costs at most ``max_usd``; ``reserve`` seconds
        of that are kept for taking the cluster down."""
        raise NotImplementedError


def check(spec: ClusterSpec) -> list[str]:
    """What is wrong with a cluster; an empty list allows it."""
    raise NotImplementedError


def cluster_body(spec: ClusterSpec, project: str, name: str, subnet: str = "") -> dict:
    """The request that creates the control plane."""
    raise NotImplementedError


def group_body(g: Group, cluster_id: str, region: str) -> dict:
    """The request that creates one group. GPU nodes carry a taint, so nothing that does not
    need a GPU keeps one running."""
    raise NotImplementedError


def kubeconfig(cluster: dict, token: str) -> dict:
    """The configuration with which ``kubectl`` reaches the cluster, from the API's answer."""
    raise NotImplementedError


@dataclass(frozen=True)
class Found:
    """One of the lab's clusters at the provider."""

    id: str
    name: str
    state: str


def past_deadline(clusters: list[Found], now: float | None = None) -> list[Found]:
    """The lab's clusters whose deadline has passed: the rule for training machines."""
    raise NotImplementedError


class Gone(RuntimeError):
    """The provider does not know the resource (any more)."""


class QuotaExceeded(Exception):
    """The account may not rent what the cluster needs."""


class NoCapacity(Exception):
    """The provider has no free machine of the kind the cluster asks for."""


class Nebius:
    """Managed Kubernetes at Nebius through its REST API. ``call(method, path, body, query)``
    is the one of ``lab.core.compute.Nebius``."""

    CLUSTERS, GROUPS = "/mk8s/v1/clusters", "/mk8s/v1/node-groups"

    def __init__(self, project: str, call: Callable, subnet: str = "",
                 sleep: Callable = time.sleep, clock: Callable = time.time):  # fmt: skip
        raise NotImplementedError

    def get(self, path: str) -> dict:
        raise NotImplementedError

    def _items(self, path: str, parent: str) -> list[dict]:
        raise NotImplementedError

    def clusters(self) -> list[Found]:
        raise NotImplementedError

    def create(self, spec: ClusterSpec, name: str) -> str:
        """Request the control plane; returns the cluster's id at once, so that the caller can
        delete what it requested even if it never becomes ready."""
        raise NotImplementedError

    def wait_cluster(self, cluster_id: str, seconds: float = 1200) -> dict:
        raise NotImplementedError

    def add_group(self, group: Group, cluster_id: str, region: str) -> str:
        raise NotImplementedError

    def groups(self, cluster_id: str) -> list[dict]:
        raise NotImplementedError

    def refuse_quota(self, cluster_id: str) -> None:
        """Raise ``QuotaExceeded`` if a group reports that the account's quota stops its nodes.
        Waiting does not help then, and the small nodes cost money meanwhile."""
        raise NotImplementedError

    def refusals(self, cluster_id: str) -> int:
        """How often the provider could not deliver a node. It reports one failed attempt in up to
        two events, the failed creation and its reason, so the more frequent of the two counts."""
        raise NotImplementedError

    def advice(self, region: str) -> dict[str, dict[str, int]]:
        """How many machines of each kind (``platform/preset``) the provider could start now within
        the account's quota, ``on demand`` and ``preemptible``. It is a look at one moment and no
        reservation. The question goes to the account's tenant, the parent of the project."""
        raise NotImplementedError

    def delete(self, cluster_id: str, seconds: float = 900) -> None:
        """Take the cluster down, GPU nodes first, and return only once the provider no longer
        knows it. A failed request is repeated: this is the step that ends the bill."""
        raise NotImplementedError


def write_kubeconfig(path, cluster: dict, token: str) -> None:
    raise NotImplementedError
