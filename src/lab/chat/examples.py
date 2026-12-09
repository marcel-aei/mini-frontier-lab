"""The scenarios of chapter 02, shared by lessons, checkpoint, recorder and synthetic cassettes.

Every scenario is a function of a client. Recording and replaying run the same function, so the
requests match byte for byte and strict replay works.

| Scenario | Cassettes | What it measures |
|---|---|---|
| ``run_tree`` | ``02/tree-anthropic`` | edit and regenerate, two branches in one tree |
| ``run_layout`` | ``02/layout-{tail,head}-<provider>`` | cached tokens per turn for two layouts |
| ``run_rot`` | ``02/rot-<provider>`` | recall against conversation length, full context |
| ``run_recall`` | ``02/recall-<strategy>-<provider>`` | recall at half the token budget |
| ``run_stream`` | ``02/stream-<provider>`` | time to first token, tokens per second |
"""

from __future__ import annotations

import datetime as dt
import itertools
from dataclasses import dataclass, field

from lab.chat.app import INSTRUCTIONS, ChatApp
from lab.chat.context import MemoryNotes, make_strategy
from lab.chat.conversations import Conversation, make_conversation, make_conversations
from lab.chat.layout import AnthropicChatClient, PromptLayout
from lab.clients import CLIENTS, make_client
from lab.clients.base import HttpClient, Response, Transport
from lab.clients.examples import PROVIDERS
from lab.clients.recorder import RecordingTransport, ReplayTransport
from lab.clients.streaming import StreamResult, collect, stream
from lab.core.cost import DEFAULT_MODELS
from lab.core.mode import Mode

__all__ = ["PROVIDERS"]


def chat_client(
    provider: str, cassette: str, *, mode: Mode | None = None, transport: Transport | None = None
) -> HttpClient:
    """The client every chapter 02 cassette is recorded with: request digests, and for Anthropic
    cache breakpoints after the system prompt and after the last message."""
    if transport is not None:  # synthetic cassettes
        cls = AnthropicChatClient if provider == "anthropic" else CLIENTS[provider]
        return cls(DEFAULT_MODELS[provider], transport)
    client = make_client(provider, cassette=f"02/{cassette}.json", mode=mode, digest=True)
    if provider == "anthropic":
        return AnthropicChatClient(client.model, client.transport, api_key=client.api_key)
    return client


# --- Knowledge for the layout scenario: a synthetic project handbook of about 3,500 tokens ----

_POLICIES = [
    (
        "Requests",
        "Every request to a model provider goes through lab.clients. The request is logged with "
        "its provider, model, prompt tokens, cached tokens, output tokens, latency and cost in "
        "USD. Nobody calls a provider SDK directly, so every number in a report comes from the "
        "same code path.",
    ),
    (
        "Cassettes",
        "Recorded responses live in data/fixtures. Tests and lessons replay them strictly: if a "
        "request differs from the recorded one by a single byte, the replay fails and the "
        "cassette has to be recorded again. Cassettes never contain headers or keys.",
    ),
    (
        "Budgets",
        "Each experiment declares a budget in USD before it runs. The runner stops when the "
        "budget is spent and reports how far it got. Budgets are reviewed weekly; an experiment "
        "that exceeds its budget twice is redesigned before it runs again.",
    ),
    (
        "Evaluation",
        "A result counts only with a measurement against ground truth: a test set with known "
        "answers, a seeded generator, or an invoice. Judgements by a model are allowed only "
        "after the judge has been calibrated against human labels on the same task.",
    ),
    (
        "Privacy",
        "Conversations of users are stored as trees. A deleted conversation is removed from the "
        "store and from the memory within one day. Memory entries can be viewed and deleted by "
        "the user at any time, and they are never used to train models.",
    ),
    (
        "Incidents",
        "An incident is any event that makes answers wrong, slow or expensive for more than ten "
        "minutes. The person on call opens an incident document, writes down the timeline as it "
        "happens and leads a review without blame within a week.",
    ),
    (
        "Releases",
        "The chat app is released every week. A release changes the system prompt only with a "
        "new version number, because a changed system prompt invalidates every cached prefix "
        "and costs a full prompt of cache writes per active conversation.",
    ),
    (
        "Latency",
        "The target for the time to the first token is one second at the median and three "
        "seconds at the 99th percentile. Streams that stall for more than ten seconds are "
        "cancelled by the server, and the partial answer is kept and marked as cancelled.",
    ),
]

KNOWLEDGE = (
    "Project handbook of the Mini Frontier Lab (synthetic example document).\n\n"
    + "\n\n".join(
        f"Section {i}.{j} · {title}. {text}"
        for i in range(1, 7)
        for j, (title, text) in enumerate(_POLICIES, 1)
    )
)

LAYOUT_QUESTIONS = [
    "What has to be logged for every request to a model provider?",
    "What happens when a recorded request differs from the new one?",
    "How are experiment budgets enforced?",
    "When may a model be used as a judge?",
    "How quickly is a deleted conversation removed?",
    "What counts as an incident?",
    "Why does a release change the system prompt only with a new version number?",
    "What is the latency target for the first token?",
]

LAYOUT_START = dt.datetime(2026, 12, 9, 9, 0, 0)


def fixed_clock(start: dt.datetime = LAYOUT_START, step_s: int = 47):
    """A clock that advances ``step_s`` seconds per call, so recorded requests are reproducible."""
    ticks = itertools.count()
    return lambda: start + dt.timedelta(seconds=step_s * next(ticks))


def clock_start(client: HttpClient) -> dt.datetime:
    """Where the test clock starts: a recording starts at the real time and notes it in the
    cassette, a replay reads it from there, everything else starts at ``LAYOUT_START``.

    A fixed start would make every recording send byte-identical requests, and OpenAI keeps
    a prompt cache for up to 24 hours: the second recording would read the first one's cache
    and hide the effect the layout scenario measures."""
    transport = client.transport
    if isinstance(transport, RecordingTransport):
        start = dt.datetime.now(dt.UTC).replace(microsecond=0, tzinfo=None)
        transport.meta["clock_start"] = start.isoformat()
        return start
    if isinstance(transport, ReplayTransport) and "clock_start" in transport.meta:
        return dt.datetime.fromisoformat(transport.meta["clock_start"])
    return LAYOUT_START


def run_layout(client: HttpClient, time_position: str) -> list[Response]:
    """Eight turns about the handbook, with the current time at the ``head`` or the ``tail``."""
    layout = PromptLayout(INSTRUCTIONS, KNOWLEDGE, time_position=time_position)  # type: ignore[arg-type]
    app = ChatApp(client, layout=layout, clock=fixed_clock(clock_start(client)))
    for question in LAYOUT_QUESTIONS:
        app.send(question)
    return app.responses


# --- Conversation tree ---------------------------------------------------------------------

TREE_PROMPTS = {
    "name": "Suggest a name for a small research lab that studies language models. One line.",
    "mission": "Write a one-sentence mission statement for it.",
    "mission-edit": "Write a one-sentence mission statement for it, in the style of a weather report.",
}


def run_tree(client: HttpClient) -> ChatApp:
    """Ask, ask again, edit the second question, regenerate the edited answer."""
    app = ChatApp(client)
    app.send(TREE_PROMPTS["name"])
    app.send(TREE_PROMPTS["mission"])
    second_question = app.tree.parent(app.tree.active)
    app.edit(second_question, TREE_PROMPTS["mission-edit"])
    app.regenerate()
    return app


# --- Context rot: recall against conversation length, full context --------------------------

ROT_LENGTHS = (25, 50, 100, 200, 400)
ROT_N = 4
ROT_FACTS = 6


def rot_conversations() -> list[Conversation]:
    return [
        make_conversation(10_000 + 100 * length + i, n_turns=length, n_facts=ROT_FACTS)
        for length in ROT_LENGTHS
        for i in range(ROT_N)
    ]


@dataclass
class Answered:
    conversation: Conversation
    correct: list[bool]
    response: Response
    housekeeping: list[Response] = field(default_factory=list)
    new_session: list[bool] | None = None  # memory only: recall in a fresh conversation

    @property
    def recall(self) -> float:
        return sum(self.correct) / len(self.correct)


def ask(client: HttpClient, conversation: Conversation, strategy) -> tuple[ChatApp, Response]:
    app = ChatApp(client, strategy=strategy)
    for user, assistant in conversation.turns:
        app.ingest(user, assistant)
    return app, app.send(conversation.question_prompt())


def run_rot(client: HttpClient) -> list[Answered]:
    out = []
    for conv in rot_conversations():
        _, resp = ask(client, conv, make_strategy("full", None, None))
        out.append(Answered(conv, conv.score(resp.text), resp))
    return out


# --- Recall at half the token budget: the checkpoint ----------------------------------------

RECALL_N = 10
RECALL_TURNS = 100
RECALL_FACTS = 8
BUDGET_FRACTION = 0.5


def recall_conversations() -> list[Conversation]:
    return make_conversations(RECALL_N, RECALL_TURNS, seed=0, n_facts=RECALL_FACTS)


def budget_for(conversation: Conversation) -> int:
    return int(BUDGET_FRACTION * conversation.tokens)


def run_recall(client: HttpClient, strategy_name: str) -> list[Answered]:
    """All recall conversations with one strategy. Memory also answers in a new session."""
    out = []
    for conv in recall_conversations():
        strategy = make_strategy(strategy_name, client, budget_for(conv))
        app, resp = ask(client, conv, strategy)
        item = Answered(conv, conv.score(resp.text), resp)
        if isinstance(strategy, MemoryNotes):
            store = strategy.flush(conv.messages())
            fresh = MemoryNotes(client, budget_for(conv), store=store)
            resp2 = ChatApp(client, strategy=fresh).send(conv.question_prompt())
            item.new_session = conv.score(resp2.text)
            strategy.responses.append(resp2)
        item.housekeeping = list(strategy.responses)
        out.append(item)
    return out


# --- Streaming ------------------------------------------------------------------------------

STREAM_PROMPT = (
    "Explain in about 200 words how a chat app streams a model's answer to the browser, "
    "from the provider's server-sent events to the text on the screen."
)


def run_stream(client: HttpClient, cancel_after: int | None = None) -> StreamResult:
    from lab.clients.base import Message

    events = stream(client, [Message.user(STREAM_PROMPT)], system=INSTRUCTIONS, max_tokens=1024)
    return collect(events, cancel_after=cancel_after)
