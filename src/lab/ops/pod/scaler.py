"""The autoscaler: how many replicas of the engine the load needs.

Every ``EVERY`` seconds it asks the gateway how many requests are open, and gives each replica
``TARGET`` of them. It scales up at once and down only when the smaller number would have been
enough for ``HOLD`` seconds: a replica that was given back too early costs a cold start, one that
was kept too long costs minutes of an idle GPU. It never goes below ``LEAST`` or above ``MOST``.

The class ``Scaler`` is the rule alone, so that a simulated fleet (``lab.ops.fleet``) and the
cluster follow the same one.
"""

from __future__ import annotations

import json
import math
import os
import time
import urllib.request

try:
    from lab.ops.pod.night import scale
except ImportError:  # in the pod the files lie side by side
    from night import scale


class Scaler:
    def __init__(self, target: float, least: int = 1, most: int = 3, hold: float = 300.0,
                 slack: float = 0.1):  # fmt: skip
        self.target, self.least, self.most, self.hold, self.slack = target, least, most, hold, slack
        self.wanted: list[tuple[float, int]] = []

    def want(self, now: float, replicas: int, total: float) -> int:
        """The number of replicas from now on, given the signal summed over all of them. Within
        ``slack`` of the target nothing changes, or the fleet would follow every fluctuation."""
        n = math.ceil(total / self.target)
        if replicas and abs(total / (replicas * self.target) - 1) <= self.slack:
            n = replicas
        n = min(max(n, self.least), self.most)
        self.wanted = [(t, w) for t, w in self.wanted if t > now - self.hold] + [(now, n)]
        return max(n, min(replicas, max(w for _, w in self.wanted)))


def main() -> None:
    env = os.environ
    rule = Scaler(float(env["TARGET"]), int(env["LEAST"]), int(env["MOST"]), float(env["HOLD"]))
    replicas = rule.least
    scale(env["NAMESPACE"], replicas)
    while True:
        time.sleep(float(env["EVERY"]))
        try:
            with urllib.request.urlopen(env["GATEWAY"] + "/load", timeout=5) as r:
                seen = json.load(r)
            n = rule.want(time.time(), replicas, seen["open"])
            print(json.dumps({"at": round(time.time(), 1), **seen, "replicas": n}), flush=True)
            if n != replicas:
                scale(env["NAMESPACE"], n)
                replicas = n
        except OSError as e:  # next time; without a number the fleet stays as it is
            print(json.dumps({"at": round(time.time(), 1), "error": str(e)}), flush=True)


if __name__ == "__main__":
    main()
