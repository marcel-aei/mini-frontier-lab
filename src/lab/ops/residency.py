"""Where the customer's data can get to: regions, nodes and connections (lesson 15.2).

Data leave the EU in three ways: the cluster is ordered elsewhere, a pod starts on a node that
stands elsewhere, or a program opens a connection. Each way has its own guard. The functions here
answer what a guard would do, from the same manifests and the same list that the cluster uses, so
that a test can ask before a cluster exists.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Iterable, Mapping

# Regions whose name begins with "eu-" and where they are, from the providers' own lists
# (docs.nebius.com/overview/regions, docs.aws.amazon.com/global-infrastructure/latest/regions).
NAMED_EU = {
    "Nebius": {"eu-north1": "Finland", "eu-north2": "Iceland", "eu-south1": "Spain",
               "eu-west1": "France", "eu-west2": "France"},
    "AWS": {"eu-central-1": "Germany", "eu-central-2": "Switzerland", "eu-north-1": "Sweden",
            "eu-south-1": "Italy", "eu-south-2": "Spain", "eu-west-1": "Ireland",
            "eu-west-2": "United Kingdom", "eu-west-3": "France"},
}  # fmt: skip
NOT_MEMBERS = {"Iceland", "Switzerland", "United Kingdom"}


def outside(regions: Mapping[str, str]) -> list[str]:
    """The regions of a provider that a test on the name would let through by mistake."""
    return [r for r, country in regions.items() if country in NOT_MEMBERS]


def may_start(pod: Mapping, labels: Mapping[str, str]) -> bool:
    """Whether the scheduler may put a pod on a node with ``labels``, by the pod's required node
    affinity. The terms are alternatives, the expressions of a term all have to hold."""
    affinity = pod.get("affinity", {}).get("nodeAffinity", {})
    required = affinity.get("requiredDuringSchedulingIgnoredDuringExecution")
    if not required:
        return True
    for term in required["nodeSelectorTerms"]:
        rules = term["matchExpressions"]
        if any(r["operator"] != "In" for r in rules):
            raise ValueError("only the operator In is understood here")
        if all(labels.get(r["key"]) in r["values"] for r in rules):
            return True
    return False


def may_connect(policies: Iterable[Mapping], app: str, address: str, port: int = 443) -> bool:
    """Whether a pod labelled ``app`` may open a TCP connection to ``address``. Policies add up:
    a pod that any policy selects may do what one of them allows, and nothing else."""
    selected = [p["spec"] for p in policies
                if "Egress" in p["spec"]["policyTypes"] and _selects(p["spec"]["podSelector"], app)]  # fmt: skip
    if not selected:
        return True
    to = ipaddress.ip_address(address)
    for rule in (r for s in selected for r in s.get("egress", [])):
        ports = rule.get("ports")
        if ports and not any(
            p["port"] == port and p.get("protocol", "TCP") == "TCP" for p in ports
        ):
            continue
        blocks = [x["ipBlock"] for x in rule.get("to", []) if "ipBlock" in x]
        if "to" not in rule or any(_inside(to, b) for b in blocks):
            return True
    return False


def _selects(selector: Mapping, app: str) -> bool:
    if selector.get("matchLabels", {}).get("app", app) != app:
        return False
    return all(e["key"] == "app" and e["operator"] == "In" and app in e["values"]
               for e in selector.get("matchExpressions", []))  # fmt: skip


def _inside(address, block: Mapping) -> bool:
    return address in ipaddress.ip_network(block["cidr"]) and not any(
        address in ipaddress.ip_network(e) for e in block.get("except", [])
    )
