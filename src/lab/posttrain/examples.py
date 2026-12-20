"""The measurements of chapter 10, read from the recorded runs in ``data/fixtures/10``.

Every run was evaluated on the same 1,000 fresh tickets of the course's customer, and every
record keeps the action on each of them, so two runs compare *paired*: the difference of their
success rates gets a bootstrap interval over tickets, which is narrower than the two separate
intervals because the tickets that are hard for one run are mostly hard for the other.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from functools import cache

import numpy as np

from lab.core.stats import share, wilson
from lab.posttrain import cards as C
from lab.posttrain import train as T


@cache
def record(name: str) -> T.Record:
    return T.load(name)


def outcomes(name: str) -> np.ndarray:
    return np.array(record(name).outcomes)


def rate(name: str) -> str:
    r = record(name)
    return share(r.k, r.n)


def interval(name: str) -> tuple[float, float, float]:
    r = record(name)
    lo, hi = wilson(r.k, r.n)
    return r.k / r.n, lo, hi


@dataclass(frozen=True)
class Difference:
    a: str
    b: str
    diff: float  # success of b minus success of a
    lo: float
    hi: float
    only_a: int  # tickets only a gets right
    only_b: int

    def __str__(self) -> str:
        return (f"{self.b} - {self.a}: {self.diff * 100:+.1f} points "
                f"({self.lo * 100:+.1f} to {self.hi * 100:+.1f}); "
                f"right only for {self.a} {self.only_a}, only for {self.b} {self.only_b}")  # fmt: skip


def paired(a: str, b: str, draws: int = 4000, seed: int = 0) -> Difference:
    """Success of ``b`` minus ``a`` on the same tickets, with a 95 percent bootstrap interval."""
    return paired_arrays(a, b, outcomes(a), outcomes(b), draws, seed)


def paired_arrays(a: str, b: str, x, y, draws: int = 4000, seed: int = 0) -> Difference:
    """``paired`` on two outcome arrays over the same tickets."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (draws, len(x)))
    d = (y[idx] - x[idx]).mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return Difference(a, b, float(y.mean() - x.mean()), float(lo), float(hi),
                      int((x > y).sum()), int((y > x).sum()))  # fmt: skip


def by_case(name: str) -> dict[str, tuple[int, int]]:
    """(right, n) per case of the generator: where a model fails."""
    cards = T.eval_cards(record(name).n)
    out: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for c, ok in zip(cards, record(name).outcomes, strict=True):
        out[c.case][0] += ok
        out[c.case][1] += 1
    return {k: (v[0], v[1]) for k, v in sorted(out.items())}


def by_kind(name: str) -> dict[str, tuple[int, int]]:
    cards = T.eval_cards(record(name).n)
    out: dict[str, list[int]] = collections.defaultdict(lambda: [0, 0])
    for c, ok in zip(cards, record(name).outcomes, strict=True):
        out[c.kind][0] += ok
        out[c.kind][1] += 1
    return {k: (v[0], v[1]) for k, v in sorted(out.items())}


def error_kinds(name: str) -> collections.Counter:
    r = record(name)
    return T.outcomes(T.eval_cards(r.n), r.actions)


def curve(name: str, key: str = "success") -> tuple[list[int], list[float]]:
    rows = [row for row in record(name).log if row.get(key) is not None]
    return [row["step"] for row in rows], [row[key] for row in rows]


def final(name: str, key: str) -> float:
    return curve(name, key)[1][-1]


def start(name: str, key: str) -> float:
    return curve(name, key)[1][0]


def teachers() -> dict[str, tuple[int, int]]:
    """How often each frontier teacher's action on a card passes the verifier: (right, n)."""
    out = {}
    for p in ("anthropic", "openai", "gemini"):
        d = C.demos(p)
        out[p] = (sum(x.right for x in d), len(d))
    return out


def seeds(names) -> tuple[float, float]:
    """Mean and spread (max minus min) of the final success of runs that differ only by seed."""
    vals = [record(n).k / record(n).n for n in names]
    return float(np.mean(vals)), float(max(vals) - min(vals))


def fabrications(name: str) -> np.ndarray:
    """Per evaluation ticket: does the run's report name a write its action does not make?"""
    r = record(name)
    return np.array([C.fabricated(c, a) for c, a in zip(T.eval_cards(r.n), r.actions, strict=True)])


def fabrication(name: str) -> str:
    """The share of evaluation tickets with a fabricated report, with its interval."""
    f = fabrications(name)
    return share(int(f.sum()), len(f))


def episode_fabrications(rows) -> list[bool]:
    """Per recorded episode of the open-weight model (rows of ``eval.json``): does its last
    message report a write the backend does not hold?"""
    from lab.evals import examples as E
    from lab.posttrain import claims as K

    tasks = {t.id: t.tickets for t in E.tasks()}
    return [K.fabricated(r["reply"], [x.ticket for x in tasks[r["task"]]],
                         [*r["writes"], *K.found_writes(tasks[r["task"]])]) for r in rows]  # fmt: skip


# --- lessons 10.12 to 10.14: the open-weight model on chapter 05's suite -------------------------

from lab.agent.examples import PROVIDERS as PROVIDERS  # noqa: E402

GPU_DIR = T.RUNS_DIR / "gpu"
GPU_USD_PER_HOUR = 4.50  # one H100 on demand (lab.core.cost.GPU_MACHINES, provider nebius)
# the evaluations of each stage of Qwen3.5-2B, on the same code: the 64 tasks twice at 4,096
# tokens per turn, in one run or, where a run reached its deadline after the first trial, a second
# run for the second trial; each evaluation's train.json names the run that trained its model
STAGES = {
    "base": ("pt-eval-20261218-073714", "pt-eval-20261218-142326"),
    "distilled": ("pt-eval-20261218-075125", "pt-eval-20261218-135833"),
    "GRPO": ("pt-eval-20261218-073903",),
}
# chapter 11 evaluated the GRPO model once more on the same code, keeping every tool call and its
# result in the rows, so that a judge can read the episode's evidence (lab.decision)
TRACED = {"GRPO": ("pt-eval-20261218-211303",)}
# the runs that trained each stage, on tasks of other customers only
TRAINING = {
    "distilled": ("pt-sft-20261217-192712",),
    "GRPO": ("pt-grpo-20261217-201720",),
}


@cache
def gpu_run(name: str) -> dict:
    """A GPU run's evaluation with its machine seconds and training log (``data/fixtures/10/gpu/<name>``)."""
    import json

    run = json.loads((GPU_DIR / name / "eval.json").read_text())
    train = json.loads((GPU_DIR / name / "train.json").read_text())
    run["seconds"], run["log"] = train["seconds"], train["log"]
    return run


def open_episodes(stage: str, traced: bool = False) -> list[dict]:
    """Every recorded episode of one stage of the open-weight model's evaluation, over its runs;
    ``traced``: the evaluation of chapter 11 that kept the tool calls."""
    return [e for name in (TRACED if traced else STAGES)[stage] for e in gpu_run(name)["episodes"]]


def open_trials(stage: str, level: int | None = None) -> dict[str, list[bool]]:
    from lab.agent.metrics import by_task

    rows = [e for e in open_episodes(stage) if level in (None, e["level"])]
    return by_task((e["task"], e["passed"]) for e in rows)


def frontier_trials(provider: str, level: int | None = None) -> dict[str, list[bool]]:
    from lab.agent.metrics import by_task
    from lab.evals import examples as E

    runs = [r for r in E.env_runs(provider) if level in (None, r.task.level)]
    return by_task((r.task.id, r.passed) for r in runs)


def pass_hat(trials: dict[str, list[bool]], k: int) -> float:
    """pass^k over the tasks with at least k trials: all k of k drawn trials pass."""
    from lab.agent.metrics import pass_hat_k

    vals = [pass_hat_k(len(t), sum(t), k) for t in trials.values() if len(t) >= k]
    return float(np.mean(vals))


def successes(trials: dict[str, list[bool]]) -> tuple[int, int]:
    return sum(map(sum, trials.values())), sum(map(len, trials.values()))


def open_fabrications(stage: str) -> tuple[int, int]:
    """Episodes whose final message reports a write the backend does not hold, of those
    recorded with their final message."""
    rows = [e for e in open_episodes(stage) if "reply" in e]
    return sum(episode_fabrications(rows)), len(rows)


def usd_per_episode(stage: str, traced: bool = False) -> float:
    """A calculation: the evaluation machine's price times its seconds per episode, on the run
    that only evaluated (lockstep batches of 32 episodes on one GPU)."""
    runs = (TRACED if traced else STAGES)[stage]
    seconds = sum(gpu_run(name)["seconds"] for name in runs)
    return GPU_USD_PER_HOUR * seconds / 3600 / len(open_episodes(stage, traced))


def training_usd(stage: str) -> float:
    """A calculation: the machine's price times the seconds of the run that trained the stage."""
    return sum(GPU_USD_PER_HOUR * training_run(name)["seconds"] / 3600 for name in TRAINING[stage])


@cache
def training_run(name: str) -> dict:
    """A GPU training run's log and seconds (``train.json``; it evaluated nothing)."""
    import json

    return json.loads((GPU_DIR / name / "train.json").read_text())


def sampling_share(name: str) -> tuple[float, float]:
    """Seconds spent sampling episodes and updating the policy over a GPU GRPO run."""
    log = training_run(name)["log"]
    return sum(e["sample_seconds"] for e in log), sum(e["update_seconds"] for e in log)


def frontier_fabrications(provider: str) -> tuple[int, int]:
    """Chapter 05's episodes of a frontier model whose final message reports a write the backend
    does not hold."""
    from lab.evals import examples as E
    from lab.posttrain import claims as K

    runs = E.env_runs(provider)
    tickets = [[t.ticket for t in r.task.tickets] for r in runs]
    return sum(K.fabricated(r.reply, t, r.writes) for r, t in zip(runs, tickets)), len(runs)


def frontier_usd_per_episode(provider: str) -> float:
    from lab.evals import examples as E

    return float(np.mean([r.cost_usd for r in E.env_runs(provider)]))
