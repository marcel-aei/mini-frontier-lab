"""Checkpoint chapter 02: The Chat App.

Goal 1: At half the token budget, compaction and memory keep most of the facts of 100-turn
        conversations, clearly more than a sliding window.
Goal 2: The budget holds, measured with the provider's own token counts.
Goal 3: Memory carries the facts into a new conversation.
Goal 4: The ground truth is consistent, and the cassettes contain no keys.

Run: ``make checkpoint CHAPTER=02``
"""

import re
import statistics
from functools import cache

import pytest

from lab.chat import examples as ex
from lab.chat.context import STRATEGIES
from lab.core.config import FIXTURES_DIR

pytestmark = pytest.mark.checkpoint

# Thresholds, from the recorded runs (see checkpoint/README.md).
MIN_RECALL = {"compact": 0.8, "memory": 0.8}  # mean recall at half the budget
MIN_GAIN_OVER_WINDOW = 0.25  # recall points above the sliding window
MAX_PROMPT_RATIO = 0.55  # question prompt with a strategy / with the full history
MIN_NEW_SESSION_RECALL = 0.7


@cache
def recall_run(provider: str, strategy: str):
    return ex.run_recall(ex.chat_client(provider, f"recall-{strategy}-{provider}"), strategy)


def mean_recall(provider: str, strategy: str) -> float:
    return statistics.mean(a.recall for a in recall_run(provider, strategy))


@pytest.mark.parametrize("provider", ex.PROVIDERS)
@pytest.mark.parametrize("strategy", ["compact", "memory"])
def test_recall_at_half_budget(provider, strategy):
    recall = mean_recall(provider, strategy)
    window = mean_recall(provider, "window")
    assert recall >= MIN_RECALL[strategy], f"{strategy}: {recall:.2f}"
    assert recall >= window + MIN_GAIN_OVER_WINDOW, f"{strategy} {recall:.2f}, window {window:.2f}"


@pytest.mark.parametrize("provider", ex.PROVIDERS)
@pytest.mark.parametrize("strategy", ["window", "compact", "memory"])
def test_budget_holds_in_provider_tokens(provider, strategy):
    full = recall_run(provider, "full")
    run = recall_run(provider, strategy)
    for a, b in zip(full, run, strict=True):
        ratio = b.response.usage.prompt_tokens / a.response.usage.prompt_tokens
        assert ratio <= MAX_PROMPT_RATIO, f"conversation {b.conversation.seed}: {ratio:.2f}"


@pytest.mark.parametrize("provider", ex.PROVIDERS)
def test_memory_survives_a_new_session(provider):
    runs = recall_run(provider, "memory")
    recall = statistics.mean(sum(a.new_session) / len(a.new_session) for a in runs)
    assert recall >= MIN_NEW_SESSION_RECALL, f"{recall:.2f}"


def test_full_history_is_the_reference():
    """With everything in context the models answer almost every question."""
    for provider in ex.PROVIDERS:
        assert mean_recall(provider, "full") >= 0.9


def test_ground_truth_is_consistent():
    convs = ex.recall_conversations()
    assert len(convs) == ex.RECALL_N and all(len(c.turns) == ex.RECALL_TURNS for c in convs)
    facts = [f for c in convs for f in c.facts]
    assert sum(f.updated for f in facts) >= 0.2 * len(facts)  # enough changed facts
    assert sum(f.distractor is not None for f in facts) >= 0.2 * len(facts)
    assert convs == ex.recall_conversations()  # seeded


def test_every_strategy_was_recorded():
    for provider in ex.PROVIDERS:
        for strategy in STRATEGIES:
            assert (FIXTURES_DIR / "02" / f"recall-{strategy}-{provider}.json").exists()


def test_cassettes_contain_no_secrets():
    pattern = re.compile(r"(sk-[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|x-api-key)")
    # Only file names in the failure message: pytest would otherwise print the match.
    hits = [
        path.name
        for path in (FIXTURES_DIR / "02").glob("*.json")
        if pattern.search(path.read_text("utf-8"))
    ]
    assert hits == []
