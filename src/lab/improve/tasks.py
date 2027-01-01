"""The requests of chapter 16, in separate drawers.

Whoever searches for a better system looks at results many times, and each look lets a little of
the test into the system. So the requests are divided by customer before the first experiment:

| Drawer | Customers | Who may look |
|---|---|---|
| ``dev`` | 201 to 400 | everybody, as often as necessary: search, failure analysis |
| ``gate`` | 401 to 1,000 | only the gate, which answers yes or no (``lab.improve.gate``) |
| ``sealed`` | from 1,001 | nobody until the end, and then only candidates named before |

Training keeps chapter 10's customers 1 to 200 (``lab.posttrain.teachers``), and the course's own
customer 0 stays the suite all earlier numbers were measured on. The requests here are batches of
3, 6 and 10 tickets in equal numbers: single tickets go to the API (chapter 15)."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections.abc import Iterator, Sequence, Set
from functools import cache

from lab.core.config import FIXTURES_DIR
from lab.evals.env import EnvTask, make_task
from lab.posttrain import cards as C
from lab.posttrain import teachers
from lab.posttrain.agent import train_tasks
from lab.posttrain.teachers import TRAIN_SEEDS, customer

DEV_SEEDS = range(201, 401)
GATE_SEEDS = range(401, 1001)
SEALED_SEEDS = range(1001, 2001)
BATCH_LEVELS = (2, 3, 4)  # 3, 6 and 10 tickets (lab.evals.env.LEVELS)
SEALED = 400
GRPO_TASKS = 2000  # more than chapter 10's run drew
GATE_SIZE = 150  # requests in one set of the gate
REGISTER = FIXTURES_DIR / "16" / "sealed.json"


class SealedError(PermissionError):
    """Somebody reached for a request that is not theirs to see."""


def _draw(seeds: Sequence[int], prefix: str, skip: Set[str] = frozenset()) -> Iterator[EnvTask]:
    """Batches of the three sizes in turn, each of another customer. A batch is left out if its
    customer's calendar has no free slot, or if one of its tickets reads like one in ``skip``.
    After the last customer the first one sends another request."""
    made = 0
    for index in itertools.count():
        seed = seeds[index % len(seeds)]
        level = BATCH_LEVELS[made % len(BATCH_LEVELS)]
        try:
            task = make_task(customer(seed), level, index, prefix=prefix)
        except StopIteration:
            continue
        if skip and facts(task) & skip:
            continue
        made += 1
        yield task


def facts(task: EnvTask) -> set[str]:
    """What decides each ticket, as text (chapter 10's cards)."""
    return {c.prompt for c in C.cards_of(task, customer(task.seed))}


@cache
def _trained() -> frozenset[str]:
    """The tickets the customer's model was trained on in chapter 10: the teachers' requests and
    those of reinforcement learning."""
    grpo = (t for t, _ in train_tasks(GRPO_TASKS))
    return frozenset().union(*map(facts, (*teachers.tasks(), *grpo)))


@cache
def dev(n: int = 150) -> tuple[EnvTask, ...]:
    """Requests to look at, change something and look at again."""
    return tuple(itertools.islice(_draw(DEV_SEEDS, "dev", _sealed_facts()), n))


@cache
def gate(number: int) -> tuple[EnvTask, ...]:
    """The gate's set ``number`` (0, 1, ...): each is used until something passes, then retired."""
    start = number * GATE_SIZE
    if start + GATE_SIZE > len(GATE_SEEDS):
        raise ValueError(
            f"the gate has {len(GATE_SEEDS) // GATE_SIZE} sets, number {number} is none"
        )
    block = GATE_SEEDS[start : start + GATE_SIZE]
    return tuple(itertools.islice(_draw(block, f"gate{number}"), GATE_SIZE))


@cache
def _sealed() -> tuple[EnvTask, ...]:
    return tuple(itertools.islice(_draw(SEALED_SEEDS, "sealed", _trained()), SEALED))


@cache
def _sealed_facts() -> frozenset[str]:
    return frozenset().union(*map(facts, _sealed()))


def fingerprint() -> str:
    """A hash of the sealed requests. It is published before the first experiment: a test that
    was exchanged later has another one."""
    text = json.dumps([t.to_dict() for t in _sealed()], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def register() -> dict:
    return json.loads(REGISTER.read_text())


def open_sealed(candidate: str) -> tuple[EnvTask, ...]:
    """The sealed requests, for a candidate that is written in the register. The register is a
    file of the repository, so its history shows that the name was there before the result."""
    book = register()
    if book["fingerprint"] != fingerprint():
        raise SealedError("the sealed test is not the one that was registered")
    if candidate not in book["candidates"]:
        raise SealedError(f"{candidate!r} is not registered for the sealed test")
    return _sealed()


def check_visible(task: EnvTask) -> EnvTask:
    """``task`` if a search or a training run may use it: of a training or a dev customer, and
    without a ticket that reads like a sealed one."""
    if task.seed not in TRAIN_SEEDS and task.seed not in DEV_SEEDS:
        raise SealedError(f"{task.id} (customer {task.seed}) is not for search or training")
    if task.seed in TRAIN_SEEDS:
        teachers.check_train(task)
    if facts(task) & _sealed_facts():
        raise SealedError(f"{task.id} has a ticket of the sealed test")
    return task
