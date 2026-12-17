"""The frontier teachers of chapter 10: chapter 05's agents on requests of *other* customers.

Distillation needs traces of a teacher, and the traces must not come from the requests the
student is measured on. Chapter 05 recorded the frontier agents on the 64 tasks of the course's
customer, which are chapter 10's test set; training on them would let the student copy the
answers of the test. The teachers therefore run again, on requests of other customers
(``TRAIN_SEEDS``), whose workflows have other numbers and whose tickets are other tickets:

| Scenario | Cassettes | What it records |
|---|---|---|
| ``runs`` | ``10/teach-<provider>`` | ``TASKS`` requests of other customers, every level, one trial |

``lab.posttrain.split`` checks that nothing of the test set is among them.
"""

from __future__ import annotations

from functools import cache

from lab.clients import make_client
from lab.clients.base import HttpClient, Transport
from lab.core.cost import DEFAULT_MODELS
from lab.core.mode import Mode, get_mode
from lab.customer import Customer, make_customer
from lab.evals.env import EnvRun, EnvTask, make_task, rollout

TRAIN_SEEDS = range(1, 201)  # customers whose requests the lab may train on
EVAL_SEED = 0  # the course's customer: its requests are only measured
PER_LEVEL = 32
TASKS = 4 * PER_LEVEL
PREFIX = "teach"


@cache
def customer(seed: int) -> Customer:
    return make_customer(seed)


class LeakError(ValueError):
    """Training data that touches the test set."""


@cache
def eval_prompts() -> frozenset[str]:
    """The requests of the test set: chapter 05's 64 tasks of the course's customer."""
    from lab.evals import examples as E

    return frozenset(t.prompt for t in E.tasks())


def check_train(task: EnvTask) -> EnvTask:
    """``task`` if the lab may train on it: not of the course's customer, not worded like a
    request of the test set, and no ticket with the facts of a ticket of a test set."""
    from lab.posttrain import cards as C

    if task.seed == EVAL_SEED or task.prompt in eval_prompts():
        raise LeakError(f"{task.id} (customer {task.seed}) belongs to the test set")
    if any(c.prompt in C.held_out() for c in C.cards_of(task, customer(task.seed))):
        raise LeakError(f"{task.id} (customer {task.seed}) has a ticket of the test set")
    return task


def trainable(task: EnvTask) -> bool:
    try:
        check_train(task)
    except LeakError:
        return False
    return True


@cache
def tasks() -> tuple[EnvTask, ...]:
    """``PER_LEVEL`` requests per level, each of another customer (a customer whose calendar has
    no free slot for a request is skipped, and so is a request worded like one of the test set)."""
    out: list[EnvTask] = []
    i = 0
    while len(out) < TASKS:
        level = 1 + len(out) % 4
        seed = TRAIN_SEEDS[i % len(TRAIN_SEEDS)]
        i += 1
        try:
            task = make_task(customer(seed), level, i, prefix=PREFIX)
        except StopIteration:
            continue
        if trainable(task):
            out.append(task)
    return tuple(out)


def client(
    provider: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> HttpClient:
    """The chat client of the teacher cassettes (request digests, as in chapter 05)."""
    if transport is not None:  # synthetic cassettes
        from lab.clients import CLIENTS

        return CLIENTS[provider](DEFAULT_MODELS[provider], transport)
    return make_client(provider, cassette=f"10/teach-{provider}.json", mode=mode, digest=True)


def fingerprint() -> str:
    """A hash of the teacher cassettes, kept in every record of a run that learns from them."""
    import hashlib

    from lab.core.config import FIXTURES_DIR

    h = hashlib.sha256()
    for p in sorted((FIXTURES_DIR / "10").glob("teach-*.json")):
        h.update(p.name.encode() + p.read_bytes())
    return h.hexdigest()[:16]


def require_recorded() -> None:
    """Refuse to train on synthetic teachers: a recorded run must learn from real responses."""
    import json

    from lab.core.config import FIXTURES_DIR

    for p in ("anthropic", "openai", "gemini"):
        meta = json.loads((FIXTURES_DIR / "10" / f"teach-{p}.json").read_text())["meta"]
        if meta.get("synthetic") is not False or meta.get("complete") is False:
            raise RuntimeError(
                f"10/teach-{p}.json is not a complete recording: run Record fixtures, chapter 10"
            )


def run(c: HttpClient) -> list[EnvRun]:
    """Every teacher task once."""
    return [rollout(c, check_train(t), customer(t.seed)) for t in tasks()]


@cache
def runs(provider: str) -> tuple[EnvRun, ...]:
    mode = Mode.SAMPLE if get_mode() is Mode.RECORD else None
    return tuple(run(client(provider, mode=mode)))
