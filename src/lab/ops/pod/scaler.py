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
        raise NotImplementedError

    def want(self, now: float, replicas: int, total: float) -> int:
        """The number of replicas from now on, given the signal summed over all of them. Within
        ``slack`` of the target nothing changes, or the fleet would follow every fluctuation."""
        raise NotImplementedError


def main() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    main()
