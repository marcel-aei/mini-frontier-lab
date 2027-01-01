"""Chapter 15's recordings for the lessons (``data/fixtures/15``)."""

from __future__ import annotations

import json
import lzma
import re
from functools import cache

from lab.core.config import FIXTURES_DIR
from lab.ops import coldstart, load
from lab.serve import traffic


@cache
def fleets() -> dict:
    """The simulated mornings (``scripts/simulate_chapter15.py``)."""
    raise NotImplementedError


def fixed(least: int) -> dict:
    """The run in which the fleet keeps ``least`` replicas."""
    raise NotImplementedError


def followed(signal: str) -> list[dict]:
    """The runs that follow ``signal``, by target."""
    raise NotImplementedError


@cache
def gpu(run: str) -> dict:
    """What a session on a rented cluster recorded (``scripts/gpu/cluster.py``), by its run id."""
    raise NotImplementedError


BRINGUP = "k8s-bringup-20261228-224557"
NIGHT = "k8s-night-20261229-140329"


def nights() -> list[dict]:
    """The measured nights: seconds from the order to the first answer (``start``), to the last one
    (``work``), and until the empty GPU node was gone (``empty``)."""
    raise NotImplementedError


START = "k8s-start-20261229-200123"


def started(found: str) -> list[dict]:
    """The three starts that found ``nothing``, the ``image``, or ``image, weights, kernels``."""
    raise NotImplementedError


def pull_seconds(start: dict) -> float:
    """How long the engine's image took to arrive, by the cluster's own event; 0 if it was there."""
    raise NotImplementedError


def phases(start: dict) -> dict[str, float]:
    """The engine's own stage of a start, by its log (``coldstart.engine_phases``)."""
    raise NotImplementedError


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    """Stage by stage over several starts."""
    raise NotImplementedError


LOAD = "k8s-load-20261229-213642"


def window(scale: float) -> dict:
    """The five minutes of the peak hour that one replica served at ``scale`` times the load."""
    raise NotImplementedError


@cache
def answered(scale: float) -> tuple:
    """The answered requests of that window, as ``lab.serve.slo.check`` reads them."""
    raise NotImplementedError


def served(w: dict) -> tuple:
    """The answered requests of any recorded window ``w``."""
    raise NotImplementedError


ROUTES = "k8s-route-20261230-233924"
ROUTES_BY_PREFIX = "k8s-route-20261230-104112"  # an earlier gateway chose by the prompt's beginning


def routed(scale: float, pick: str, run: str = ROUTES) -> list[dict]:
    """The two windows on two replicas in which the gateway chose the replica by ``pick``: by the
    ``conversation``, or each ``turn`` to the next one."""
    raise NotImplementedError


def turns(w: dict) -> list[dict]:
    """Every request after a conversation's first: whether the replica of the turn before got it
    (``same``), its prompt tokens, how many were ``cached``, and the turn ``before``'s prompt."""
    raise NotImplementedError


SCALE = "k8s-scale-20270101-131240"
SCALE_TAKEN_BACK = "k8s-scale-20270101-000937"  # a preemptible card, gone after two minutes


def peak() -> dict:
    """The morning at 64 times the load that began with one replica and the autoscaler. The provider
    had no second card when it was ordered, so the run ended after this window."""
    raise NotImplementedError


ROLLOUT = "k8s-rollout-20261230-141136"


def rollout(drained: bool) -> dict:
    """25 minutes at 32 times the load, in which two replicas get a new version and then the old one
    back: with the engine as it is, or with a pause before it is told to stop (``drained``)."""
    raise NotImplementedError


def shifts(w: dict) -> list[dict]:
    """Each replica that served in the window ``w``: from its first request to its last, in seconds
    after the start, and the moments at which it broke answers off."""
    raise NotImplementedError


def unfinished(rows: list[dict], cls: str) -> tuple[int, int]:
    """(tasks of a class with an unanswered request, all its tasks)."""
    raise NotImplementedError


DRILL = "k8s-drill-20261231-162150"
DRILL_BEFORE = (
    "k8s-drill-20261230-154244"  # the gateway still waited for a connection without a limit
)


def drilled(what: str, run: str = DRILL) -> list[dict]:
    """The two windows in which the ``api`` was gone for three minutes, or a ``replica`` killed."""
    raise NotImplementedError


def outage(w: dict) -> tuple[float, float]:
    """When the outage in the window ``w`` began and ended, in seconds after its start."""
    raise NotImplementedError
