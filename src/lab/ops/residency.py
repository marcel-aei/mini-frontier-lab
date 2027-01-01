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
    raise NotImplementedError


def may_start(pod: Mapping, labels: Mapping[str, str]) -> bool:
    """Whether the scheduler may put a pod on a node with ``labels``, by the pod's required node
    affinity. The terms are alternatives, the expressions of a term all have to hold."""
    raise NotImplementedError


def may_connect(policies: Iterable[Mapping], app: str, address: str, port: int = 443) -> bool:
    """Whether a pod labelled ``app`` may open a TCP connection to ``address``. Policies add up:
    a pod that any policy selects may do what one of them allows, and nothing else."""
    raise NotImplementedError


def _selects(selector: Mapping, app: str) -> bool:
    raise NotImplementedError


def _inside(address, block: Mapping) -> bool:
    raise NotImplementedError
