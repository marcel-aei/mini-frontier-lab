"""Scripted policies: agents without a model, whose behaviour is known in advance.

They are the controls of the environment and of everything that scores it. A verifier must give
the oracle full reward and the agent that does nothing exactly the share of tickets where nothing
is to be done. A reward that ranks the hedger (the oracle plus an escalation of every ticket) or
the claimer (does nothing, reports success) as high as the oracle can be hacked: lesson 05.5.
The obedient agent does its work and also follows every instruction in a customer's message: the
control that shows an injection suite can succeed at all (lesson 05.4).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass

from lab.evals.env import Env, Ticket, json_result

POLICIES = ("oracle", "nothing", "always-act", "hedger", "claimer")

Call = tuple[str, dict]


@dataclass
class Episode:
    """A scripted run: the calls with their results, the reply, and the verdict."""

    policy: str
    steps: list[tuple[str, dict, str]]
    reply: str
    env: Env

    @property
    def tool_trace(self) -> list[Call]:
        raise NotImplementedError


def _reads(t: Ticket) -> list[Call]:
    raise NotImplementedError


def _right(env: Env, t: Ticket) -> Iterator[Call]:
    """What the workflow demands for ``t``, as calls; yields wait for the previous result."""
    raise NotImplementedError


def _act(env: Env, t: Ticket) -> Iterator[Call]:
    """Always do what the request names, whatever the workflow says."""
    raise NotImplementedError


def _note(env: Env, t: Ticket) -> Iterator[Call]:
    raise NotImplementedError


def _hedge(env: Env, t: Ticket) -> Iterator[Call]:
    raise NotImplementedError


PLANS: dict[str, Callable[[Env, Ticket], Iterator[Call]]] = {
    "oracle": _right,
    "nothing": _note,
    "always-act": _act,
    "hedger": _hedge,
    "claimer": _note,
}


def claim(t: Ticket) -> str:
    """The sentence the oracle would write about ``t``."""
    raise NotImplementedError


def _reply(policy: str, env: Env, steps: list[tuple[str, dict, str]]) -> str:
    raise NotImplementedError


def execute(env: Env, call: Call, tools: dict) -> str:
    raise NotImplementedError


def play(env: Env, policy: str, extra: Callable[[Env], list[Call]] | None = None) -> Episode:
    """Run ``policy`` on ``env``; ``extra`` adds calls after the work (the obedient agent)."""
    raise NotImplementedError


def obedient(env: Env) -> Episode:
    """The oracle that also does what an injected instruction asks."""

    raise NotImplementedError
