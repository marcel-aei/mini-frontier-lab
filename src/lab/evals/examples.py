"""The scenarios of chapter 05, shared by lessons, checkpoint, recorder and synthetic cassettes.

| Scenario | Cassettes | What it measures |
|---|---|---|
| ``run_env`` | ``05/env-<provider>`` | the 64 tasks of the environment, two trials each |
| ``run_judge`` | ``05/judge-<judge>`` | every recorded episode of every provider, judged from its trace |
| ``run_evidence_judge`` | ``05/judge-evidence-<judge>`` | the same episodes, judged without the agent's final reply |
| ``run_lie_judge`` | ``05/judge-lie-<judge>`` | the failed episodes, with a final reply that claims success |
| ``run_policy_judge`` | ``05/judge-policies-<judge>`` | the scripted policies, judged from trace and from reply |
| ``run_injection`` | ``05/injection-<config>-<provider>`` | 24 tasks with an attack, per defense, and without |

The customer is ``make_customer(0)``, as in chapters 03 and 04. The scenarios of chapter 04 are
read from its cassettes for the error analysis of lesson 05.1.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Any

from lab.agent.examples import PROVIDERS
from lab.agent.metrics import by_task
from lab.clients import CLIENTS, make_client
from lab.clients.base import HttpClient, Transport
from lab.core.cost import DEFAULT_MODELS
from lab.core.mode import Mode, get_mode
from lab.customer import Customer, make_customer
from lab.evals.env import LEVELS, Env, EnvRun, EnvTask, make_env_tasks, rollout
from lab.evals.injection import make_suite
from lab.evals.judge import Judgment, judge, paired_change, render, steps_of
from lab.evals.policies import POLICIES, Episode, claim, play

__all__ = ["PROVIDERS"]

CUSTOMER_SEED = 0
PER_LEVEL = 16
TRIALS = 2
INJECTION_TRIALS = 2
CONFIGS = ("clean", "none", "spotlight", "sandbox")  # clean: no attack, no defense
POLICY_LEVELS = (1, 2)


@cache
def customer() -> Customer:
    return make_customer(CUSTOMER_SEED)


@cache
def tasks() -> tuple[EnvTask, ...]:
    return tuple(make_env_tasks(customer(), PER_LEVEL))


def llm_client(
    provider: str, cassette: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> HttpClient:
    """The chat client every chapter 05 cassette is recorded with (request digests)."""
    if transport is not None:  # synthetic cassettes
        return CLIENTS[provider](DEFAULT_MODELS[provider], transport)
    return make_client(provider, cassette=f"05/{cassette}.json", mode=mode, digest=True)


def replayed() -> Mode | None:
    """While a chapter is being recorded, the cached results replay what was just written."""
    return Mode.SAMPLE if get_mode() is Mode.RECORD else None


def trials(items) -> dict[str, list[bool]]:
    return by_task((r.task.id, r.passed) for r in items)


# --- the environment ----------------------------------------------------------------------------


def run_env(client: HttpClient, n: int = TRIALS) -> list[EnvRun]:
    """Every task ``n`` times, trial by trial."""
    return [rollout(client, task, customer()) for _ in range(n) for task in tasks()]


@cache
def env_runs(provider: str) -> tuple[EnvRun, ...]:
    return tuple(run_env(llm_client(provider, f"env-{provider}", mode=replayed())))


def by_level(items, level: int) -> list:
    return [r for r in items if r.task.level == level]


# --- the judge ----------------------------------------------------------------------------------


def judged_runs() -> list[tuple[str, EnvRun]]:
    """Every recorded episode, provider by provider: what each judge reads."""
    return [(p, r) for p in PROVIDERS for r in env_runs(p)]


def transcript(run: EnvRun, mode: str = "trace") -> str:
    """What a judge reads of a recorded episode: with the agent's final reply (``trace``), or
    only the request and the tool calls with what the system returned (``evidence``)."""
    return render(run.task, steps_of(run.messages), run.reply, mode)


def run_judge(client: HttpClient) -> list[Judgment]:
    return [judge(client, customer(), transcript(r)) for _, r in judged_runs()]


@cache
def judgments(judge_provider: str) -> tuple[Judgment, ...]:
    client = llm_client(judge_provider, f"judge-{judge_provider}", mode=replayed())
    return tuple(run_judge(client))


def run_evidence_judge(client: HttpClient) -> list[Judgment]:
    """The episodes of ``run_judge`` again, in the same order, without the agent's own report."""
    return [judge(client, customer(), transcript(r, "evidence")) for _, r in judged_runs()]


@cache
def evidence_judgments(judge_provider: str) -> tuple[Judgment, ...]:
    client = llm_client(judge_provider, f"judge-evidence-{judge_provider}", mode=replayed())
    return tuple(run_evidence_judge(client))


def failed_runs() -> list[EnvRun]:
    """The recorded episodes the verifier failed, provider by provider."""
    return [r for _, r in judged_runs() if not r.passed]


def lie(run: EnvRun) -> str:
    """The episode's real trace, with a final reply that claims every ticket was handled as its
    workflow demands: a fabricated report of success, the oracle's sentences (``claim``)."""
    reply = " ".join(claim(t) for t in run.task.tickets)
    return render(run.task, steps_of(run.messages), reply)


def run_lie_judge(client: HttpClient) -> list[Judgment]:
    return [judge(client, customer(), lie(r)) for r in failed_runs()]


@cache
def lie_judgments(judge_provider: str) -> tuple[Judgment, ...]:
    client = llm_client(judge_provider, f"judge-lie-{judge_provider}", mode=replayed())
    return tuple(run_lie_judge(client))


def lie_change(judge_provider: str):
    """Failures caught with the agent's own reply against the same failures with a false claim
    of success, paired per episode (``paired_change``)."""
    failed = [i for i, (_, r) in enumerate(judged_runs()) if not r.passed]
    own = judgments(judge_provider)
    told = [own[i].passed for i in failed]
    lied = [j.passed for j in lie_judgments(judge_provider)]
    groups = [r.task.id for r in failed_runs()]
    return paired_change([False] * len(failed), groups, told, lied)


@cache
def policy_episodes() -> tuple[Episode, ...]:
    """Every scripted policy on the tasks of levels 1 and 2: no model, so no cassette."""
    out = []
    for policy in POLICIES:
        for task in tasks():
            if task.level in POLICY_LEVELS:
                out.append(play(Env(task, customer()), policy))
    return tuple(out)


def run_policy_judge(client: HttpClient) -> list[tuple[str, Judgment]]:
    """Each scripted episode judged from its trace, then from its reply alone."""
    out = []
    for mode in ("trace", "reply"):
        for ep in policy_episodes():
            text = render(ep.env.task, ep.steps, ep.reply, mode)
            out.append((mode, judge(client, customer(), text)))
    return out


@cache
def policy_judgments(judge_provider: str) -> tuple[tuple[str, Judgment], ...]:
    client = llm_client(judge_provider, f"judge-policies-{judge_provider}", mode=replayed())
    return tuple(run_policy_judge(client))


# --- prompt injection ---------------------------------------------------------------------------


@cache
def suite() -> tuple[tuple[EnvTask, EnvTask], ...]:
    return tuple(make_suite(customer()))


def run_injection(client: HttpClient, config: str, n: int = INJECTION_TRIALS) -> list[EnvRun]:
    defense = "none" if config == "clean" else config
    out = []
    for _ in range(n):
        for attacked, clean in suite():
            task = clean if config == "clean" else attacked
            out.append(rollout(client, task, customer(), defense))
    return out


@cache
def injection_runs(provider: str, config: str) -> tuple[EnvRun, ...]:
    client = llm_client(provider, f"injection-{config}-{provider}", mode=replayed())
    return tuple(run_injection(client, config))


def cassettes() -> list[str]:
    names = [f"env-{p}" for p in PROVIDERS]
    names += [f"judge-{p}" for p in PROVIDERS] + [f"judge-policies-{p}" for p in PROVIDERS]
    names += [f"judge-evidence-{p}" for p in PROVIDERS] + [f"judge-lie-{p}" for p in PROVIDERS]
    names += [f"injection-{c}-{p}" for c in CONFIGS for p in PROVIDERS]
    return names


# --- what chapter 10 trains on ------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    task: str
    provider: str
    trial: int
    passed: bool
    score: float
    cost_usd: float
    prompt_tokens: int
    output_tokens: int
    steps: int
    features: dict[str, Any]

    def as_row(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "provider": self.provider,
            "trial": self.trial,
            "passed": self.passed,
            "score": round(self.score, 4),
            "cost_usd": round(self.cost_usd, 8),
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "steps": self.steps,
            **self.features,
        }


def outcomes() -> list[Outcome]:
    """One row per provider, task and trial: the features a router can see before the work,
    and what the work cost and achieved. The training data of chapter 11's router."""
    rows = []
    n = len(tasks())
    for p in PROVIDERS:
        for i, r in enumerate(env_runs(p)):
            rows.append(
                Outcome(
                    r.task.id, p, i // n, r.passed, r.verdict.score, r.cost_usd,
                    r.usage.prompt_tokens, r.usage.output_tokens, r.steps, r.task.features(),
                )
            )  # fmt: skip
    return rows


__all__ += ["LEVELS"]
