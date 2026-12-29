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
        return self.machine.startswith("gpu-")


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
        return sum(g.most * machine_price(g.machine) for g in self.groups)

    def idle_usd_per_hour(self) -> float:
        """What the cluster costs while nothing runs on it."""
        return sum(g.least * machine_price(g.machine) for g in self.groups)

    def seconds_for(self, max_usd: float, reserve: float = 900.0) -> float:
        """How long a session may last so that it costs at most ``max_usd``; ``reserve`` seconds
        of that are kept for taking the cluster down."""
        return max(0.0, max_usd / self.usd_per_hour() * 3600 - reserve)


def check(spec: ClusterSpec) -> list[str]:
    """What is wrong with a cluster; an empty list allows it."""
    wrong = []
    if spec.region not in EU_REGIONS:
        wrong.append(
            f"region {spec.region} is not in the EU: the batches may not be processed there"
        )
    if not any(not g.gpu and g.least >= 2 for g in spec.groups):
        wrong.append(
            "no two nodes without a GPU: the cluster's own pods would keep a GPU node busy"
        )
    for g in spec.groups:
        if not 0 <= g.least <= g.most:
            wrong.append(f"group {g.name}: {g.least} to {g.most} nodes")
    return wrong


def cluster_body(spec: ClusterSpec, project: str, name: str, subnet: str = "") -> dict:
    """The request that creates the control plane."""
    plane: dict = {"version": spec.version, "etcdClusterSize": "1",
                   "endpoints": {"publicEndpoint": {}}}  # fmt: skip
    if subnet:
        plane["subnetId"] = subnet
    return {
        "metadata": {
            "parentId": project,
            "name": name,
            "region": spec.region,
            "labels": {"lab": "training"},
        },  # fmt: skip
        "spec": {"controlPlane": plane},
    }


def group_body(g: Group, cluster_id: str, region: str) -> dict:
    """The request that creates one group. GPU nodes carry a taint, so nothing that does not
    need a GPU keeps one running."""
    platform, preset = g.machine.split("/")
    template: dict = {
        "metadata": {"labels": {"lab/group": g.name, "lab/region": region}},
        "resources": {"platform": platform, "preset": preset},
        "bootDisk": {"type": "NETWORK_SSD", "sizeGibibytes": str(g.disk_gb)},
        "networkInterfaces": [{"publicIpAddress": {}}],
    }
    if g.gpu:
        template["gpuSettings"] = {"driversPreset": "cuda13.0"}
        template["taints"] = [{"key": GPU_TAINT, "value": "present", "effect": "NO_SCHEDULE"}]
    if g.pull:
        template["containerRuntime"] = {"sociPullMode": g.pull}
    if g.preemptible:
        template |= {"preemptible": {}, "followsSpotPrice": {}}
    spec: dict = {"template": template}
    if g.least == g.most:
        spec["fixedNodeCount"] = str(g.least)
    else:
        spec["autoscaling"] = {"minNodeCount": str(g.least), "maxNodeCount": str(g.most)}
    return {"metadata": {"parentId": cluster_id, "name": g.name}, "spec": spec}


def kubeconfig(cluster: dict, token: str) -> dict:
    """The configuration with which ``kubectl`` reaches the cluster, from the API's answer."""
    plane = cluster["status"]["controlPlane"]
    server = plane["endpoints"]["publicEndpoint"]
    ca = base64.b64encode(plane["auth"]["clusterCaCertificate"].encode()).decode()
    return {
        "apiVersion": "v1", "kind": "Config", "current-context": "lab",
        "clusters": [{"name": "lab", "cluster": {
            "server": server if server.startswith("https://") else f"https://{server}",
            "certificate-authority-data": ca}}],
        "users": [{"name": "lab", "user": {"token": token}}],
        "contexts": [{"name": "lab", "context": {"cluster": "lab", "user": "lab"}}],
    }  # fmt: skip


@dataclass(frozen=True)
class Found:
    """One of the lab's clusters at the provider."""

    id: str
    name: str
    state: str


def past_deadline(clusters: list[Found], now: float | None = None) -> list[Found]:
    """The lab's clusters whose deadline has passed: the rule for training machines."""
    as_machines = [compute.Instance("", c.id, c.name, c.state) for c in clusters]
    late = {i.id for i in compute.deadline_passed(as_machines, now)}
    return [c for c in clusters if c.id in late]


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
        self.project, self.call, self.subnet = project, call, subnet
        self.sleep, self.clock = sleep, clock

    def get(self, path: str) -> dict:
        try:
            return self.call("GET", path)
        except RuntimeError as e:
            if "HTTP 404" in str(e) or "NotFound" in str(e):
                raise Gone(path) from e
            raise

    def _items(self, path: str, parent: str) -> list[dict]:
        out, token = [], ""
        while True:
            query = {"parentId": parent, "pageSize": "100"} | (
                {"pageToken": token} if token else {}
            )
            page = self.call("GET", path, None, query)
            out += page.get("items", [])
            token = page.get("nextPageToken", "")
            if not token:
                return out

    def clusters(self) -> list[Found]:
        return [
            Found(c["metadata"]["id"], c["metadata"]["name"], c.get("status", {}).get("state", ""))
            for c in self._items(self.CLUSTERS, self.project)
            if c["metadata"].get("labels", {}).get("lab") == "training"
        ]

    def create(self, spec: ClusterSpec, name: str) -> str:
        """Request the control plane; returns the cluster's id at once, so that the caller can
        delete what it requested even if it never becomes ready."""
        if wrong := check(spec):
            raise ValueError("; ".join(wrong))
        made = self.call("POST", self.CLUSTERS, cluster_body(spec, self.project, name, self.subnet))
        return made["resourceId"]

    def wait_cluster(self, cluster_id: str, seconds: float = 1200) -> dict:
        end = self.clock() + seconds
        while self.clock() < end:
            c = self.get(f"{self.CLUSTERS}/{cluster_id}")
            plane = c.get("status", {}).get("controlPlane", {})
            if c.get("status", {}).get("state") == "RUNNING" and plane.get("endpoints"):
                return c
            self.sleep(10)
        raise TimeoutError(f"cluster {cluster_id} not running after {seconds:.0f} s")

    def add_group(self, group: Group, cluster_id: str, region: str) -> str:
        return self.call("POST", self.GROUPS, group_body(group, cluster_id, region))["resourceId"]

    def groups(self, cluster_id: str) -> list[dict]:
        return self._items(self.GROUPS, cluster_id)

    def refuse_quota(self, cluster_id: str) -> None:
        """Raise ``QuotaExceeded`` if a group reports that the account's quota stops its nodes.
        Waiting does not help then, and the small nodes cost money meanwhile."""
        for g in self.groups(cluster_id):
            for event in g.get("status", {}).get("events", []):
                text = json.dumps(event)
                if "Quota limit exceeded" in text:
                    quota = re.search(r"quota ([\w.-]*\w)", text)
                    raise QuotaExceeded(
                        f"group {g['metadata']['name']}: the quota "
                        f"{quota.group(1) if quota else '(see the events)'} is too small"
                    )

    def refusals(self, cluster_id: str) -> int:
        """How often the provider could not deliver a node. It reports one failed attempt in up to
        two events, the failed creation and its reason, so the more frequent of the two counts."""
        events = [e for g in self.groups(cluster_id) for e in g.get("status", {}).get("events", [])]
        return max(
            sum(int(e.get("occurrenceCount", 1)) for e in events if mark in json.dumps(e))
            for mark in ("NotEnoughResources", "ComputeInstanceOperationFailed")
        )

    def advice(self, region: str) -> dict[str, dict[str, int]]:
        """How many machines of each kind (``platform/preset``) the provider could start now within
        the account's quota, ``on demand`` and ``preemptible``. It is a look at one moment and no
        reservation. The question goes to the account's tenant, the parent of the project."""
        tenant = self.get(f"/iam/v1/projects/{self.project}")["metadata"]["parentId"]
        out: dict[str, dict[str, int]] = {}
        for item in self._items("/capacity/v1/resource-advice", tenant):
            what = item["spec"]
            if what.get("region") != region or "computeInstance" not in what:
                continue
            machine = what["computeInstance"]
            row = out.setdefault(f"{machine['platform']}/{machine['preset']['name']}",
                                 {"on demand": 0, "preemptible": 0})  # fmt: skip
            for name, key in (("on demand", "onDemand"), ("preemptible", "preemptible")):
                free = int(item.get("status", {}).get(key, {}).get("available", 0))
                row[name] = max(row[name], free)  # one entry per data center fabric
        return out

    def delete(self, cluster_id: str, seconds: float = 900) -> None:
        """Take the cluster down, GPU nodes first, and return only once the provider no longer
        knows it. A failed request is repeated: this is the step that ends the bill."""
        end, last = self.clock() + seconds, None
        while self.clock() < end:
            try:
                self.get(f"{self.CLUSTERS}/{cluster_id}")
                groups = self.groups(cluster_id)
                groups.sort(key=lambda g: g["metadata"]["name"] != "gpu")
                for g in groups:
                    if g.get("status", {}).get("state") != "DELETING":
                        self.call("DELETE", f"{self.GROUPS}/{g['metadata']['id']}")
                if not groups:
                    self.call("DELETE", f"{self.CLUSTERS}/{cluster_id}")
            except Gone:
                return
            except Exception as e:  # noqa: BLE001  (a refused or broken request: try again)
                last = e
            self.sleep(10)
        raise TimeoutError(f"cluster {cluster_id} still there after {seconds:.0f} s: {last}")


def write_kubeconfig(path, cluster: dict, token: str) -> None:
    path.touch(mode=0o600)
    path.write_text(json.dumps(kubeconfig(cluster, token)))
