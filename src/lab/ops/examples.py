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
    return json.loads((FIXTURES_DIR / "15" / "sim.json").read_text())


def fixed(least: int) -> dict:
    """The run in which the fleet keeps ``least`` replicas."""
    return next(r for r in fleets()["runs"] if r["least"] == least and r["target"] >= 1e9)


def followed(signal: str) -> list[dict]:
    """The runs that follow ``signal``, by target."""
    return [r for r in fleets()["runs"] if r["signal"] == signal and r["target"] < 1e9]


@cache
def gpu(run: str) -> dict:
    """What a session on a rented cluster recorded (``scripts/gpu/cluster.py``), by its run id."""
    file = FIXTURES_DIR / "15" / "gpu" / run / f"{run.rsplit('-', 2)[0]}.json"
    if file.exists():
        return json.loads(file.read_text())
    return json.loads(lzma.decompress(file.with_suffix(".json.xz").read_bytes()))  # the large ones


BRINGUP = "k8s-bringup-20261228-224557"
NIGHT = "k8s-night-20261229-140329"


def nights() -> list[dict]:
    """The measured nights: seconds from the order to the first answer (``start``), to the last one
    (``work``), and until the empty GPU node was gone (``empty``)."""
    out = []
    for n in gpu(NIGHT)["nights"]:
        s = n["summary"]
        work, empty = s["seconds_of_work"], n["stop"]["node_seconds"]
        out.append({"start": n["seconds"] - work - empty, "work": work, "empty": empty,
                    "batches": s["batches"], "done": s["done"], "tokens": s["completion_tokens"]})  # fmt: skip
    return out


START = "k8s-start-20261229-200123"


def started(found: str) -> list[dict]:
    """The three starts that found ``nothing``, the ``image``, or ``image, weights, kernels``."""
    return [s for s in gpu(START)["starts"] if s["found"] == found]


def pull_seconds(start: dict) -> float:
    """How long the engine's image took to arrive, by the cluster's own event; 0 if it was there."""
    for e in start["events"]:
        if m := re.search(r"pulled image \"vllm.* in (?:(\d+)m)?([\d.]+)s \(", e["text"]):
            return 60 * int(m[1] or 0) + float(m[2])
    return 0.0


def phases(start: dict) -> dict[str, float]:
    """The engine's own stage of a start, by its log (``coldstart.engine_phases``)."""
    began = [e["at"] for e in start["events"] if e["reason"] == "Started"][-1]
    return coldstart.engine_phases(began, start["engine_log"])


def mean(rows: list[dict[str, float]]) -> dict[str, float]:
    """Stage by stage over several starts."""
    return {k: sum(r[k] for r in rows) / len(rows) for k in rows[0]}


LOAD = "k8s-load-20261229-213642"


def window(scale: float) -> dict:
    """The five minutes of the peak hour that one replica served at ``scale`` times the load."""
    return next(w for w in gpu(LOAD)["loads"] if w["scale"] == scale)


@cache
def answered(scale: float) -> tuple:
    """The answered requests of that window, as ``lab.serve.slo.check`` reads them."""
    return served(window(scale))


def served(w: dict) -> tuple:
    """The answered requests of any recorded window ``w``."""
    asked = traffic.day(15, w["scale"], (w["start"], w["start"] + w["window"] / 3600))
    return tuple(load.done(w["requests"], asked))


ROUTES = "k8s-route-20261230-233924"
ROUTES_BY_PREFIX = "k8s-route-20261230-104112"  # an earlier gateway chose by the prompt's beginning


def routed(scale: float, pick: str, run: str = ROUTES) -> list[dict]:
    """The two windows on two replicas in which the gateway chose the replica by ``pick``: by the
    ``conversation``, or each ``turn`` to the next one."""
    return [w for w in gpu(run)["loads"] if (w["scale"], w["pick"]) == (scale, pick)]


def turns(w: dict) -> list[dict]:
    """Every request after a conversation's first: whether the replica of the turn before got it
    (``same``), its prompt tokens, how many were ``cached``, and the turn ``before``'s prompt."""
    where = {x["id"]: x["replica"] for x in w["gateway"]}
    usage = {x["id"]: x["usage"] for x in w["requests"]}
    out = []
    for name, u in usage.items():
        task, k = name.rsplit(".", 1)
        if (earlier := f"{task}.{int(k) - 1}") in where:
            out.append({"same": where[name] == where[earlier], "prompt": u["prompt_tokens"],
                        "cached": u["prompt_tokens_details"]["cached_tokens"],
                        "before": usage[earlier]["prompt_tokens"]})  # fmt: skip
    return out


SCALE = "k8s-scale-20270101-131240"
SCALE_TAKEN_BACK = "k8s-scale-20270101-000937"  # a preemptible card, gone after two minutes


def peak() -> dict:
    """The morning at 64 times the load that began with one replica and the autoscaler. The provider
    had no second card when it was ordered, so the run ended after this window."""
    return gpu(SCALE)["loads"][0]


ROLLOUT = "k8s-rollout-20261230-141136"


def rollout(drained: bool) -> dict:
    """25 minutes at 32 times the load, in which two replicas get a new version and then the old one
    back: with the engine as it is, or with a pause before it is told to stop (``drained``)."""
    return next(w for w in gpu(ROLLOUT)["loads"] if w["drained"] == drained)


def shifts(w: dict) -> list[dict]:
    """Each replica that served in the window ``w``: from its first request to its last, in seconds
    after the start, and the moments at which it broke answers off."""
    out: dict[str, dict] = {}
    for x in w["gateway"]:
        if not (name := x.get("replica")) or x["status"] not in (200, "broken off"):
            continue
        at = x["at"] - w["began"]
        s = out.setdefault(name, {"replica": name, "first": at, "last": at, "broken": []})
        s["first"], s["last"] = min(s["first"], at), max(s["last"], at)
        if x["status"] != 200:
            s["broken"].append(at)
    return sorted(out.values(), key=lambda s: s["first"])


def unfinished(rows: list[dict], cls: str) -> tuple[int, int]:
    """(tasks of a class with an unanswered request, all its tasks)."""
    tasks: dict[str, bool] = {}
    for x in rows:
        name = x["id"].rsplit(".", 1)[0]
        if name.startswith(cls):
            tasks[name] = tasks.get(name, True) and x["status"] == 200
    return sum(not ok for ok in tasks.values()), len(tasks)


DRILL = "k8s-drill-20261231-162150"
DRILL_BEFORE = (
    "k8s-drill-20261230-154244"  # the gateway still waited for a connection without a limit
)


def drilled(what: str, run: str = DRILL) -> list[dict]:
    """The two windows in which the ``api`` was gone for three minutes, or a ``replica`` killed."""
    return [w for w in gpu(run)["loads"] if w["drill"] == what]


def outage(w: dict) -> tuple[float, float]:
    """When the outage in the window ``w`` began and ended, in seconds after its start."""
    e = w["events"][0]
    return e["began"] - w["began"], e["ended"] - w["began"]
