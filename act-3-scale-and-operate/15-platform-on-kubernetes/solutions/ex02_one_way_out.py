"""Exercise 15.2: close every way to a public address except one.

The proxy knows the few names that are allowed (the hub of the weights, the API's EU address, the
provider's storage) and refuses the others, which a network policy cannot do: it sees addresses.
What a policy can do is to make sure that nobody goes around the proxy.
"""

from __future__ import annotations

import copy

import yaml

from lab.core.config import REPO_ROOT
from lab.ops.residency import may_connect

BASE = REPO_ROOT / "act-3-scale-and-operate" / "15-platform-on-kubernetes" / "deploy" / "base"
APPS = ("engine", "gateway", "night", "scaler", "deadman", "load")
ABROAD, INTERFACE = "203.0.113.10", "10.0.0.1"
PRIVATE = [{"ipBlock": {"cidr": c}} for c in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")]
WEB = [{"protocol": "TCP", "port": 443}]


def public(rule: dict) -> bool:
    """A rule that lets a pod out: no target at all, or every public address."""
    return "to" not in rule or any(
        x.get("ipBlock", {}).get("cidr") == "0.0.0.0/0" for x in rule["to"]
    )


def one_way_out(policies: list[dict]) -> list[dict]:
    out = copy.deepcopy(policies)
    for p in out:
        for rule in [r for r in p["spec"].get("egress", []) if public(r)]:
            print(
                f"{p['metadata']['name']}: ports {[x['port'] for x in rule['ports']]} to any address"
            )
            if "to" in rule:  # weights or API: through the proxy from now on
                rule |= {"to": [{"podSelector": {"matchLabels": {"app": "proxy"}}}],
                         "ports": [{"protocol": "TCP", "port": 3128}]}  # fmt: skip
            else:  # the cluster's own interface, assumed to have a private address
                rule["to"] = PRIVATE
    exit_rule = {"to": [{"ipBlock": {"cidr": "0.0.0.0/0", "except": ["10.0.0.0/8"]}}], "ports": WEB}
    proxy = {"podSelector": {"matchLabels": {"app": "proxy"}}, "policyTypes": ["Egress"],
             "egress": [exit_rule]}  # fmt: skip
    return [*out, {"metadata": {"name": "proxy"}, "spec": proxy}]


if __name__ == "__main__":
    before = list(yaml.safe_load_all((BASE / "network.yaml").read_text(encoding="utf-8")))
    after = one_way_out(before)
    leaves = {name: [a for a in (*APPS, "proxy") if may_connect(rules, a, ABROAD)]
              for name, rules in (("before", before), ("after", after))}  # fmt: skip
    for name, apps in leaves.items():
        print(f"{name}: a public address is open to {', '.join(apps)}")
    assert "engine" in leaves["before"] and leaves["after"] == ["proxy"]
    # the switch, the night's job and the autoscaler still reach the cluster's interface
    assert all(may_connect(after, a, INTERFACE) for a in ("deadman", "night", "scaler"))
