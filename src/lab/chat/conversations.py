"""Long conversations with planted facts, and the ground truth to score recall.

A seeded generator writes conversations of any length: small talk on a handful of topics, with
facts about the user planted at random turns. Some facts change later ("Correction: ..."), and
some turns state the same kind of fact about another person, as a distractor. Every conversation
carries its ground truth, the latest value of each fact, so recall is measured, not judged.

The generator writes no LLM text. That keeps the history identical for every provider and
strategy; only the final question goes to the model.
"""

from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field

from lab.clients.base import Message
from lab.clients.fake import approx_tokens


@dataclass(frozen=True)
class Slot:
    """One kind of fact: how the user states it, how it changes, and how a distractor sounds."""

    key: str
    question: str
    state: str
    update: str | None
    distractor: str
    values: tuple[str, ...]


def _codes(prefix: str, n: int, rng: random.Random) -> tuple[str, ...]:
    return tuple(f"{prefix}{rng.randint(100, 999)}" for _ in range(n))


_VALUES = random.Random(20261209)

SLOTS: dict[str, Slot] = {
    s.key: s
    for s in (
        Slot(
            "city",
            "Which city do I live in now?",
            "I live in {v}, by the way.",
            "News from my side: I just moved, I live in {v} now.",
            "My brother lives in {v}.",
            ("Leipzig", "Graz", "Basel", "Bremen", "Linz", "Bern", "Dresden", "Kassel", "Lucerne"),
        ),
        Slot(
            "meeting_day",
            "On which weekday is my team meeting?",
            "Our team meeting is on {v}.",
            "Correction: our team meeting moved to {v}.",
            "My partner's team meets on {v}.",
            ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday"),
        ),
        Slot(
            "project_code",
            "What is my project code?",
            "My project code is {v}.",
            "The project code changed, mine is {v} now.",
            "My colleague's project code is {v}.",
            tuple(
                f"{a}{b}-{_VALUES.randint(100, 999)}"
                for a, b in zip("KMRTVZQ", "XPLNDSB", strict=True)
            ),
        ),
        Slot(
            "cat",
            "What is my cat called?",
            "My cat is called {v}.",
            None,
            "My neighbour's cat is called {v}.",
            ("Pixel", "Mochi", "Tilda", "Rufus", "Nala", "Otto", "Juno", "Kiwi"),
        ),
        Slot(
            "sister",
            "What is my sister's name?",
            "My sister's name is {v}.",
            None,
            "My friend's sister is called {v}.",
            ("Hanna", "Mira", "Lotte", "Ida", "Frieda", "Clara", "Paula", "Greta"),
        ),
        Slot(
            "flight",
            "What is my flight number?",
            "My flight number for the trip is {v}.",
            "The airline rebooked me, my flight number is {v} now.",
            "My colleague flies with {v}.",
            tuple(f"LH {_VALUES.randint(1000, 9999)}" for _ in range(8)),
        ),
        Slot(
            "budget",
            "What is the budget for our offsite, in euros?",
            "The budget for our offsite is {v} euros.",
            "The offsite budget was cut to {v} euros.",
            "Last year's offsite budget was {v} euros.",
            tuple(str(_VALUES.randrange(1200, 9800, 100)) for _ in range(8)),
        ),
        Slot(
            "dish",
            "What is my favourite dish?",
            "My favourite dish is {v}.",
            None,
            "My partner's favourite dish is {v}.",
            ("risotto", "ramen", "falafel", "goulash", "paella", "dumplings", "lasagne"),
        ),
        Slot(
            "employer",
            "Where do I work now?",
            "I work at {v}.",
            "I changed jobs, I work at {v} now.",
            "My best friend works at {v}.",
            (
                "Nordlicht Analytics",
                "Bergwerk Robotics",
                "Kranich Labs",
                "Seeblick Energy",
                "Tannenhof Software",
                "Elbe Logistics",
            ),
        ),
        Slot(
            "locker",
            "What is my locker number at the gym?",
            "My locker number at the gym is {v}.",
            "I got a new locker at the gym, number {v}.",
            "My trainer's locker is number {v}.",
            tuple(str(_VALUES.randint(100, 999)) for _ in range(8)),
        ),
    )
}

# Small talk: (user, assistant) pairs per topic. No weekdays, cities, names or 3-4 digit numbers,
# so filler never looks like a fact.
TOPICS: dict[str, list[tuple[str, str]]] = {
    "sourdough": [
        (
            "How long should a sourdough loaf proof at room temperature?",
            "Four to six hours at about 24 degrees is a good start. Watch the volume rather than "
            "the clock: when the dough has grown by half and feels airy, it is ready.",
        ),
        (
            "My starter smells like nail polish. Is it ruined?",
            "No, that smell means it is hungry. Feed it twice a day at a ratio of one part "
            "starter, one part flour and one part water, and the smell disappears in a few days.",
        ),
        (
            "Why is the crumb of my bread so dense?",
            "Usually the bulk proof was too short or the starter too weak. Let the dough rise "
            "longer and check that the starter doubles within six hours after feeding.",
        ),
        (
            "Should I bake in a dutch oven or on a stone?",
            "A dutch oven traps the steam, which gives a better rise and crust at home. "
            "A stone works too if you add a tray of hot water for the first twenty minutes.",
        ),
    ],
    "running": [
        (
            "How do I build up to a half marathon?",
            "Run three to four times a week and add about ten percent per week to your longest "
            "run. Most plans take twelve weeks from a comfortable ten kilometres.",
        ),
        (
            "My knee hurts after long runs. What should I check first?",
            "Check your shoes and your weekly volume first. A sudden jump in distance is the most "
            "common cause; if the pain stays for a week, see a physiotherapist.",
        ),
        (
            "Is it fine to run every day?",
            "It can be, if most runs are easy and short. Beginners do better with rest days, "
            "because tendons adapt more slowly than the heart and lungs.",
        ),
        (
            "What should I eat before a long run?",
            "Something light with carbohydrates two hours before, such as oats or a banana with "
            "toast. Avoid a lot of fat and fibre right before running.",
        ),
    ],
    "python": [
        (
            "Why does my list change when I only modified a copy?",
            "Assignment does not copy a list, it creates a second name for the same object. "
            "Use list(x) or x.copy() for a shallow copy, copy.deepcopy for nested lists.",
        ),
        (
            "What is the difference between a tuple and a list?",
            "A tuple is immutable and hashable if its items are, so it can be a dictionary key. "
            "A list can grow and change. Use tuples for fixed records, lists for collections.",
        ),
        (
            "How do I read a large file without loading it all?",
            "Iterate over the file object line by line, or read fixed-size chunks in a loop. "
            "Both keep only a small part of the file in memory at a time.",
        ),
        (
            "Why is my default argument shared between calls?",
            "Default values are evaluated once, when the function is defined. Use None as the "
            "default and create the list inside the function instead.",
        ),
    ],
    "garden": [
        (
            "When should I plant tomatoes outside?",
            "After the last frost, when the nights stay above ten degrees. Harden the seedlings "
            "off for a week first by putting them outside for a few hours a day.",
        ),
        (
            "The leaves of my basil turn yellow. Why?",
            "Mostly too much water. Basil likes moist but not wet soil and a lot of sun; let the "
            "top of the soil dry before watering again.",
        ),
        (
            "Which herbs grow well on a balcony facing north?",
            "Mint, parsley, chives and wild garlic cope with little sun. Mediterranean herbs such "
            "as rosemary and thyme need a sunnier spot.",
        ),
        (
            "How often should I water a lemon tree in a pot?",
            "Water thoroughly when the top few centimetres are dry, which is about once a week in "
            "summer and much less in winter. Make sure the pot drains well.",
        ),
    ],
    "travel": [
        (
            "How do I avoid jet lag on a long flight east?",
            "Shift your sleep by an hour per day for a few days before, get morning light at the "
            "destination and avoid long naps on the first day.",
        ),
        (
            "Is a rail pass worth it for two weeks in Europe?",
            "Only if you travel on many days or take long routes. For a few trips, early "
            "point-to-point tickets are usually cheaper.",
        ),
        (
            "What should always go into my hand luggage?",
            "Documents, medication, chargers, valuables and one change of clothes. Everything "
            "you cannot replace within a day should stay with you.",
        ),
        (
            "How early should I be at the airport for a short flight?",
            "Ninety minutes is usually enough with hand luggage only, two hours with checked "
            "bags. Check the airport's own advice for busy holiday weekends.",
        ),
    ],
}

_OPENERS = ("", "Quick question. ", "Another one. ", "Something else. ", "Back to this. ")
_ACKS = ("Noted. ", "Thanks for telling me. ", "Got it. ", "Understood. ")

QUESTION_INTRO = (
    "Before we wrap up, answer a few questions from what I told you in this conversation. "
    'Reply with JSON only, like {"1": "...", "2": "..."}. '
    'Write "unknown" if I never told you.'
)


@dataclass(frozen=True)
class Fact:
    """Ground truth for one slot: the latest value and where it was stated."""

    slot: str
    value: str
    turn: int  # turn of the statement that is true at the end
    first_turn: int
    stale: tuple[str, ...] = ()  # earlier values, now wrong
    distractor: str | None = None  # the same kind of fact about someone else

    @property
    def updated(self) -> bool:
        return bool(self.stale)


@dataclass(frozen=True)
class Conversation:
    seed: int
    turns: tuple[tuple[str, str], ...]  # (user, assistant)
    facts: tuple[Fact, ...]
    events: tuple[tuple[int, str, str], ...] = ()  # (turn, slot, "state" | "update" | "distractor")
    meta: dict = field(default_factory=dict, compare=False)

    def messages(self) -> list[Message]:
        out: list[Message] = []
        for user, assistant in self.turns:
            out += [Message.user(user), Message.assistant(assistant)]
        return out

    def question_prompt(self) -> str:
        lines = [f"{i}. {SLOTS[f.slot].question}" for i, f in enumerate(self.facts, 1)]
        return QUESTION_INTRO + "\n" + "\n".join(lines)

    @property
    def tokens(self) -> int:
        return sum(approx_tokens(m.text) for m in self.messages())

    def score(self, answer_text: str) -> list[bool]:
        """One bool per fact: does the answer to question i contain the latest value?"""
        answers = parse_answers(answer_text)
        return [
            _norm(f.value) in _norm(answers.get(str(i), "")) for i, f in enumerate(self.facts, 1)
        ]

    def errors(self, answer_text: str) -> list[str]:
        """Per fact: ``correct``, or why not: ``stale`` (an old value), ``distractor`` (someone
        else's value), ``unknown`` (no answer) or ``wrong`` (anything else)."""
        answers = parse_answers(answer_text)
        out = []
        for i, f in enumerate(self.facts, 1):
            a = _norm(answers.get(str(i), ""))
            if _norm(f.value) in a:
                out.append("correct")
            elif any(_norm(v) in a for v in f.stale):
                out.append("stale")
            elif f.distractor and _norm(f.distractor) in a:
                out.append("distractor")
            elif not a or "unknown" in a:
                out.append("unknown")
            else:
                out.append("wrong")
        return out


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def parse_answers(text: str) -> dict[str, str]:
    """The first JSON object in a reply, as {"1": "...", ...}. Code fences and prose are ignored."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}


def make_conversation(
    seed: int,
    n_turns: int = 100,
    n_facts: int = 8,
    p_update: float = 0.5,
    p_distractor: float = 0.5,
) -> Conversation:
    """A conversation of ``n_turns`` exchanges with ``n_facts`` planted facts and ground truth."""
    rng = random.Random(seed)
    slots = rng.sample(list(SLOTS), n_facts)
    # Each event (statement, update, distractor) gets its own turn; the last turn stays filler.
    plan: list[tuple[str, str]] = []  # (slot, kind)
    for key in slots:
        plan.append((key, "state"))
        if SLOTS[key].update and rng.random() < p_update:
            plan.append((key, "update"))
        if rng.random() < p_distractor:
            plan.append((key, "distractor"))
    if len(plan) > n_turns - 1:
        raise ValueError(f"{len(plan)} events do not fit into {n_turns} turns")
    event_turns = sorted(rng.sample(range(n_turns - 1), len(plan)))
    rng.shuffle(plan)
    when = dict(zip(plan, event_turns, strict=True))
    for key in slots:  # a statement comes before its update
        s, u = (key, "state"), (key, "update")
        if u in when and when[u] < when[s]:
            when[s], when[u] = when[u], when[s]
    by_turn = {turn: event for event, turn in when.items()}

    values: dict[str, list[tuple[int, str]]] = {k: [] for k in slots}
    distractors: dict[str, str] = {}
    topics = list(TOPICS)
    turns: list[tuple[str, str]] = []
    for t in range(n_turns):
        topic = topics[rng.randrange(len(topics))]
        user, assistant = TOPICS[topic][rng.randrange(len(TOPICS[topic]))]
        opener = _OPENERS[rng.randrange(len(_OPENERS))]
        if t in by_turn:
            key, kind = by_turn[t]
            slot = SLOTS[key]
            used = {v for _, v in values[key]} | set(distractors.values())
            value = rng.choice([v for v in slot.values if v not in used])
            template = {"state": slot.state, "update": slot.update, "distractor": slot.distractor}
            sentence = str(template[kind]).format(v=value)
            if kind == "distractor":
                distractors[key] = value
            else:
                values[key].append((t, value))
            ack = _ACKS[rng.randrange(len(_ACKS))]
            turns.append((f"{sentence} {opener}{user}", f"{ack}{assistant}"))
        else:
            turns.append((f"{opener}{user}", assistant))

    facts = []
    for key in slots:
        history = values[key]
        facts.append(
            Fact(
                slot=key,
                value=history[-1][1],
                turn=history[-1][0],
                first_turn=history[0][0],
                stale=tuple(v for _, v in history[:-1]),
                distractor=distractors.get(key),
            )
        )
    facts.sort(key=lambda f: f.first_turn)
    events = tuple(sorted((turn, key, kind) for turn, (key, kind) in by_turn.items()))
    return Conversation(seed, tuple(turns), tuple(facts), events, {"n_turns": n_turns})


def make_conversations(n: int, n_turns: int = 100, seed: int = 0, **kw) -> list[Conversation]:
    return [make_conversation(seed + i, n_turns, **kw) for i in range(n)]


# --- The oracle: what a perfect reader of the prompt would answer -----------------------------


def _value_pattern(slot: Slot) -> str:
    return "(?P<v>" + "|".join(re.escape(v) for v in slot.values) + ")"


def _patterns(slot: Slot) -> list[re.Pattern[str]]:
    pats = []
    for template in (slot.state, slot.update):
        if template:
            head, tail = template.split("{v}")
            pats.append(re.compile(r"(?<![\w'])" + re.escape(head) + _value_pattern(slot)))
    # Memory notes written by the oracle: "- city: Leipzig"
    pats.append(re.compile(r"^- " + re.escape(slot.key) + r": " + _value_pattern(slot), re.M))
    return pats


_PATTERNS = {key: _patterns(slot) for key, slot in SLOTS.items()}


def oracle_facts(text: str) -> dict[str, str]:
    """The latest value of every user fact that appears in ``text``. Distractors are ignored.

    This is the ceiling a perfect reader reaches. The synthetic cassettes use it, and exercises
    use it to test context strategies without an API.
    """
    found: dict[str, tuple[int, str]] = {}
    for key, pats in _PATTERNS.items():
        for pat in pats:
            for m in pat.finditer(text):
                if key not in found or m.start() > found[key][0]:
                    found[key] = (m.start(), m.group("v"))
    return {k: v for k, (_, v) in found.items()}


def fact_sentence(key: str, value: str) -> str:
    return SLOTS[key].state.format(v=value)


def oracle_answer(text: str, questions: str) -> str:
    """Answer the numbered questions in ``questions`` from ``text``, as JSON."""
    facts = oracle_facts(text)
    by_question = {slot.question: key for key, slot in SLOTS.items()}
    out = {}
    for line in questions.splitlines():
        m = re.match(r"(\d+)\. (.+)$", line.strip())
        if m and m.group(2) in by_question:
            out[m.group(1)] = facts.get(by_question[m.group(2)], "unknown")
    return json.dumps(out)
