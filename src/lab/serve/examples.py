"""The measurements of chapter 13's lessons, from the recordings in ``data/fixtures/13``: the
customer's requests rendered with its model's tokenizer (``prompts.json``) and the GPU run
``sv-bench`` (``scripts/serving_gpu.py``, started by the workflow *Train on GPU*)."""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

from lab.serve.engine import StepShape, Trace
from lab.serve.slo import Objective
from lab.serve.steptime import StepTime, fit

FIXTURES = Path(__file__).resolve().parents[3] / "data" / "fixtures"
GPU_DIR = FIXTURES / "13" / "gpu"
BENCH = "sv-bench"  # the recorded run, set when it is collected

# The customer's objectives (lesson 13.2): staff reading a streamed answer, an agent's ticket
# that a person checks, and a batch due the next morning.
OBJECTIVES = {
    "chat": Objective(ttft=1.0, tpot=0.05),
    "agent": Objective(task=10.0),
    "batch": Objective(deadline=True),
}


def _runs() -> list[Path]:
    return sorted(GPU_DIR.glob(f"{BENCH}*")) if GPU_DIR.exists() else []


@cache
def gpu(part: str, run: str = "") -> dict:
    """One measurement of the recorded ``sv-bench`` runs: the newest run that holds the part
    without an error (a later run may repeat only the parts an earlier one could not finish),
    or the part of the run whose name ends with ``run``, for the engine's earlier versions."""
    for run_dir in reversed(_runs()):
        if not run_dir.name.endswith(run):
            continue
        path = run_dir / f"{part}.json"
        if path.exists():
            body = json.loads(path.read_text())
            if "error" not in body:
                return body
    raise FileNotFoundError(
        f"no sv-bench run in data/fixtures/13/gpu holds {part} without an error"
    )


def _shape(row: dict) -> StepShape:
    """A grid step's shape; its decoders all have the same length, so the padded gather reads
    exactly their context (recorded before ``decode_padded`` existed)."""
    shape = row["shape"]
    return StepShape(**{"decode_padded": shape["decode_context"], **shape})


@cache
def engine_steps(run: str = "") -> list[tuple[StepShape, float, dict]]:
    """(shape, seconds, case) of every measured step of the engine."""
    return [
        (_shape(r), r["seconds"], r) for r in gpu("engine-steps", run)["rows"] if "seconds" in r
    ]


@cache
def engine_steptime(run: str = "") -> StepTime:
    """The step-time model of the engine, fitted on all of its measured steps."""
    rows = engine_steps(run)
    return fit([s for s, _, _ in rows], [t for _, t, _ in rows], name="engine (lab GPT d20)")


def qwen_shape(row: dict) -> StepShape:
    """The shape of a measured step of the customer's model (one prefill or one decode)."""
    if row["kind"] == "prefill":
        n, s = row["tokens"], row["start"]
        return StepShape(n, 1, n * s + n * (n + 1) // 2, 0, 0)
    context = row["batch"] * (row["context"] + 1)
    return StepShape(0, 0, 0, row["batch"], context, context)


@cache
def qwen_steps() -> list[tuple[StepShape, float, dict]]:
    return [(qwen_shape(r), r["seconds"], r) for r in gpu("qwen-steps")["rows"] if "seconds" in r]


@cache
def qwen_steptime() -> StepTime:
    """The step-time model of the customer's model on the H100, fitted on its prefills and
    decodes (Hugging Face's implementation, one kind of work per step)."""
    rows = qwen_steps()
    return fit([s for s, _, _ in rows], [t for _, t, _ in rows], name="Qwen3.5-2B (H100)")


@cache
def replayed(name: str) -> Trace:
    """The engine's run of one load, scheduled again with its measured step times
    (``lab.serve.sim.replay``): the same steps, now with every step's padded gather."""
    from lab.serve import gpu as G
    from lab.serve.sim import replay

    body, trace = load(name)
    settings = dict(body["settings"])
    share = settings.pop("share")
    reqs = G.load_requests(body["scale"], gpu("engine-steps")["config"]["vocab"])
    return replay(reqs, [s.seconds for s in trace.steps], body["pool_blocks"], body["block_size"],
                  share=share, **settings)  # fmt: skip


FIT_LOADS = ("x1", "x8-static", "x32")  # the loads the running engine's model is fitted on


@cache
def running_steptime(loads: tuple[str, ...] = FIT_LOADS) -> StepTime:
    """The step-time model of the engine fitted on the steps it took while serving ``loads``
    (lesson 13.13), with the shapes it recorded; the other loads stay for testing it."""
    steps = [s for name in loads for s in load(name)[1].steps]
    return fit(
        [s.shape for s in steps], [s.seconds for s in steps], name="engine, steps under load"
    )


@cache
def load(name: str, run: str = "") -> tuple[dict, Trace]:
    """One load the engine served: its settings and its trace (``run`` as in ``gpu``)."""
    body = gpu(f"engine-load-{name}", run)
    return {k: v for k, v in body.items() if k != "trace"}, Trace.from_dict(body["trace"])


# --- what the API delivers today (lesson 13.2) ----------------------------------------------------


@cache
def api_chat_seconds() -> dict[str, list[float]]:
    """Seconds from request to complete answer of chapter 03's chat questions with search, per
    provider (recorded with the requests, not streamed)."""
    body = json.loads((FIXTURES / "13" / "prompts.json").read_text())
    out: dict[str, list[float]] = {}
    for c in body["chat"]:
        out.setdefault(c["id"].split("-")[0], []).append(c["latency_s"])
    return out


@cache
def api_ticket_seconds() -> dict[str, list[float]]:
    """Seconds the frontier model took over all turns of a one-ticket episode of chapter 05,
    per provider (the model's time only; the tools answered at once)."""
    from lab.evals import examples as E

    return {p: [sum(r.latency_s for r in run.responses) for run in E.env_runs(p) if run.task.level == 1]
            for p in ("anthropic", "openai", "gemini")}  # fmt: skip


@cache
def api_streams() -> dict[str, dict]:
    """Time to the first token and per token of chapter 02's one streamed answer per provider."""
    from lab.chat import examples as C

    out = {}
    for p in ("anthropic", "openai", "gemini"):
        r = C.run_stream(C.chat_client(p, f"stream-{p}"))
        n = r.response.usage.output_tokens
        out[p] = {"ttft": r.ttft_s, "tpot": (r.deltas[-1].t - r.deltas[0].t) / max(n - 1, 1),
                  "tokens": n}  # fmt: skip
    return out


# --- the recorded simulations (scripts/simulate_chapter13.py) ------------------------------------


@cache
def simulations() -> dict:
    """The simulator's runs of the peak hour, with the step-time models fitted on the GPU run."""
    return json.loads((FIXTURES / "13" / "sim.json").read_text())


def run_summary(name: str) -> dict:
    """The summary of one recorded run (``lab.serve.sim.summary``)."""
    return simulations()["runs"][name]["summary"]


@cache
def run_done(name: str) -> tuple:
    """Every request a recorded run served (only the runs the lessons follow request by request)."""
    return tuple(Trace.from_dict({"steps": {}, "rejected": [], "preemptions": 0, "truncated": False,
                                  **simulations()["runs"][name]["trace"]}).done)  # fmt: skip
