"""Evals, verifiers, environments: measuring agents so that the measurement can be trusted.

>>> from lab.evals import Env, make_env_tasks, rollout
>>> from lab.customer import make_customer
>>> customer = make_customer(0)
>>> task = make_env_tasks(customer)[0]
>>> env = Env(task, customer)
>>> env.reward()  # nothing done yet
"""

from lab.evals.env import (
    CASES,
    DEFENSES,
    LEVELS,
    Attack,
    Env,
    EnvRun,
    EnvTask,
    Ticket,
    Verdict,
    make_env_tasks,
    make_task,
    rollout,
    skills,
)
from lab.evals.hacking import REWARD_FNS, best_of, lenient, partial, strict
from lab.evals.injection import GOALS, make_suite, outcome
from lab.evals.judge import agreement, calibration, corrected_rate, judge, render
from lab.evals.policies import POLICIES, Episode, obedient, play
from lab.evals.stats import (
    cluster_bootstrap,
    design_effect,
    icc,
    paired_bootstrap,
    tasks_needed,
    zero_failure_runs,
)
from lab.evals.trace import failure_mode, spans, writes_of

__all__ = [
    "CASES",
    "DEFENSES",
    "GOALS",
    "LEVELS",
    "POLICIES",
    "REWARD_FNS",
    "Attack",
    "Env",
    "EnvRun",
    "EnvTask",
    "Episode",
    "Ticket",
    "Verdict",
    "agreement",
    "best_of",
    "calibration",
    "cluster_bootstrap",
    "corrected_rate",
    "design_effect",
    "failure_mode",
    "icc",
    "judge",
    "lenient",
    "make_env_tasks",
    "make_suite",
    "make_task",
    "obedient",
    "outcome",
    "paired_bootstrap",
    "partial",
    "play",
    "render",
    "rollout",
    "skills",
    "spans",
    "strict",
    "tasks_needed",
    "writes_of",
    "zero_failure_runs",
]
