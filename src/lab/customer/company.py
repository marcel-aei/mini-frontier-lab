"""The course's customer: a synthetic mid-sized manufacturer of heat pumps, generated from a seed.

``make_customer(seed)`` returns the whole company: products with their properties and error codes,
documents (manuals, policies, workflow descriptions, resolved support tickets), support chats
with their ground truth, structured workflows, and questions with the chunk that answers them.
No model writes any of it, so every answer is known and every run is identical.

The documents are written the way real ones are: a manual names its product in the title and
in the overview, not in every section. "The manufacturer's warranty covers 5 years" appears in
thirty manuals with thirty different numbers, and only the document around it says which
product it belongs to. Chapter 03 measures what that does to search.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from functools import cached_property

from lab.chat.conversations import Fact
from lab.clients.base import Message
from lab.customer.texts import (
    ATTRIBUTES,
    BULLETIN_PROBLEMS,
    BULLETIN_QUESTIONS,
    COMPANY_FIRST,
    COMPANY_LAST,
    FAMILIES,
    FAULTS,
    FIRST_NAMES,
    HOP_QUESTIONS,
    KINDS,
    PLANS,
    POLICY_DOCS,
    POLICY_FACTS,
    POLICY_FILLER,
    Fault,
)

SIZES = {"HP": (6, 8, 12, 16), "HX": (10, 14, 20), "WH": (200, 300), "AC": (25, 35, 50)}
REFRIGERANTS = ("R290", "R32", "R454C")


@dataclass(frozen=True)
class ErrorCode:
    code: str  # "E-417", unique within the company
    fault: Fault
    value: str  # the threshold in the manual sentence

    @property
    def text(self) -> str:
        return f"{self.code} · {self.fault.title}. {self.fault.doc.format(v=self.value)} {self.fault.fix}"


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    family: str
    kind: str
    year: int
    power_kw: float
    weight_kg: int
    noise_db: int
    refrigerant: str
    warranty_years: int
    return_days: int
    service_months: int
    firmware: str
    clearance_cm: int
    errors: tuple[ErrorCode, ...]

    def value(self, attribute: str) -> str:
        return str(getattr(self, attribute))


@dataclass(frozen=True)
class Section:
    heading: str
    text: str


@dataclass(frozen=True)
class Document:
    id: str
    kind: str  # manual | bulletin | policy | workflow | ticket
    title: str
    sections: tuple[Section, ...]

    @property
    def text(self) -> str:
        return f"{self.title}\n\n" + "\n\n".join(f"{s.heading}\n{s.text}" for s in self.sections)


@dataclass(frozen=True)
class Chunk:
    """One section of one document: the unit that search indexes and returns."""

    id: str  # "<document id>#<section number>"
    doc_id: str
    doc_title: str
    heading: str
    text: str

    @property
    def plain(self) -> str:
        """The section as it stands in the document, without its document's title."""
        return f"{self.heading}. {self.text}"

    @property
    def titled(self) -> str:
        """The section with the document title in front: context without a model."""
        return f"{self.doc_title} · {self.plain}"


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    kind: str  # code | symptom | scoped | paraphrase | bulletin | two-hop
    gold: tuple[str, ...]  # chunk ids, in the order a reader needs them; the last one answers
    answer: str

    @property
    def hops(self) -> int:
        return len(self.gold)


@dataclass(frozen=True)
class Workflow:
    """A business process the support team follows; chapter 04's agent will execute them."""

    key: str
    name: str
    trigger: str
    steps: tuple[str, ...]
    rule: str


@dataclass(frozen=True)
class SupportChat:
    """A resolved support conversation and its ground truth."""

    ticket: str
    customer: str
    product: str  # sku
    serial: str
    code: str
    plan: str
    resolution: str  # self-fix | technician | return
    turns: tuple[tuple[str, str], ...]  # (customer, agent)

    def messages(self) -> list[Message]:
        out: list[Message] = []
        for customer, agent in self.turns:
            out += [Message.user(customer), Message.assistant(agent)]
        return out

    def facts(self) -> tuple[Fact, ...]:
        """Ground truth in the shape of chapter 02: slot, value, the turn that states it."""
        found = []
        for slot, value in (("serial", self.serial), ("code", self.code), ("plan", self.plan)):
            turn = next(i for i, (c, _) in enumerate(self.turns) if value in c)
            found.append(Fact(slot, value, turn, turn))
        return tuple(found)


@dataclass(frozen=True)
class Customer:
    seed: int
    name: str
    products: tuple[Product, ...]
    documents: tuple[Document, ...]
    chats: tuple[SupportChat, ...]
    workflows: tuple[Workflow, ...]
    policy: dict[str, str]  # policy fact key -> value
    bulletins: dict[str, tuple[str, str]]  # bulletin document id -> (part number, days)

    @cached_property
    def chunks(self) -> tuple[Chunk, ...]:
        return tuple(
            Chunk(f"{d.id}#{i:02d}", d.id, d.title, s.heading, s.text)
            for d in self.documents
            for i, s in enumerate(d.sections)
        )

    @cached_property
    def _chunk_index(self) -> dict[str, Chunk]:
        return {c.id: c for c in self.chunks}

    def chunk(self, chunk_id: str) -> Chunk:
        return self._chunk_index[chunk_id]

    def document(self, doc_id: str) -> Document:
        return next(d for d in self.documents if d.id == doc_id)

    def product(self, sku: str) -> Product:
        return next(p for p in self.products if p.sku == sku)

    def error(self, code: str) -> tuple[Product, ErrorCode]:
        return next((p, e) for p in self.products for e in p.errors if e.code == code)

    # --- ground truth --------------------------------------------------------------------

    def _section_chunk(self, doc_id: str, heading: str) -> str:
        doc = self.document(doc_id)
        i = next(i for i, s in enumerate(doc.sections) if s.heading == heading)
        return f"{doc_id}#{i:02d}"

    def all_questions(self, split: str = "test") -> dict[str, list[Question]]:
        """Every question the generator can ask, by kind, in a fixed order.

        Customers describe a fault or ask about a policy in several ways. The ``train`` split
        uses the first phrasing of each, the ``test`` split the others, so a model trained on
        one company's ``train`` questions never sees a test question's wording.
        """
        test = split == "test"
        kinds = ("code", "symptom", "scoped", "paraphrase", "bulletin")
        out: dict[str, list[Question]] = {k: [] for k in kinds}
        for p in self.products:
            doc = f"manual-{p.sku}"
            for e in p.errors:
                gold = (self._section_chunk(doc, f"Error {e.code}"),)
                out["code"].append(
                    Question(
                        "", f"What does error code {e.code} mean?", "code", gold, e.fault.title
                    )
                )
                symptom = e.fault.symptoms[1 if test else 0]
                text = f"My {p.name} {symptom}. What is wrong with it?"
                out["symptom"].append(Question("", text, "symptom", gold, e.code))
            for a in ATTRIBUTES:
                gold = (self._section_chunk(doc, a.section),)
                text = a.question.format(p=p.name)
                out["scoped"].append(Question("", text, "scoped", gold, p.value(a.key)))
        for f in POLICY_FACTS:
            gold = (self._section_chunk(f"policy-{f.doc}", f.heading),)
            for q in f.questions[1:] if test else f.questions[:1]:
                out["paraphrase"].append(Question("", q, "paraphrase", gold, self.policy[f.key]))
        for d in self.documents:
            if d.kind == "bulletin":
                p = self.product(d.id.split(":")[1])
                gold = (self._section_chunk(d.id, "Action"),)
                part, days = self.bulletins[d.id]
                for template, answer in zip(BULLETIN_QUESTIONS, (part, days), strict=True):
                    text = template.format(p=p.name)
                    out["bulletin"].append(Question("", text, "bulletin", gold, answer))
        return out

    def questions(self, per_kind: int = 50, bulletins: int = 20) -> list[Question]:
        """The retrieval test set: ``per_kind`` questions of each kind, ``bulletins`` about
        service bulletins.

        Each question has exactly one chunk that answers it. Symptom questions use error codes
        that no code question asks about, so the two kinds do not share answers.
        """
        rng = random.Random(self.seed * 7919 + 3)
        pool = self.all_questions("test")
        codes = rng.sample(pool["code"], per_kind)
        used = {q.gold for q in codes}
        symptoms = rng.sample([q for q in pool["symptom"] if q.gold not in used], per_kind)
        picked = {
            "code": codes,
            "symptom": symptoms,
            "scoped": rng.sample(pool["scoped"], per_kind),
            "paraphrase": rng.sample(pool["paraphrase"], per_kind),
            "bulletin": rng.sample(pool["bulletin"], bulletins),
        }
        return [
            Question(f"{kind}-{i:03d}", q.text, kind, q.gold, q.answer)
            for kind, qs in picked.items()
            for i, q in enumerate(qs)
        ]

    def training_pairs(self) -> list[tuple[str, str]]:
        """(question, answering chunk with its title) for every ``train`` question."""
        return [
            (q.text, self.chunk(q.gold[-1]).titled)
            for qs in self.all_questions("train").values()
            for q in qs
        ]

    def hop_questions(self, n: int = 20) -> list[Question]:
        """Questions that name an error code and ask for a property of its product: a reader
        has to find the code's manual first, then the section with the property."""
        rng = random.Random(self.seed * 7919 + 5)
        out = []
        pairs = [(product, e) for product in self.products for e in product.errors]
        for i, (p, e) in enumerate(rng.sample(pairs, n)):
            key = rng.choice(sorted(HOP_QUESTIONS))
            section = next(a.section for a in ATTRIBUTES if a.key == key)
            doc = f"manual-{p.sku}"
            gold = (
                self._section_chunk(doc, f"Error {e.code}"),
                self._section_chunk(doc, section),
            )
            text = HOP_QUESTIONS[key].format(c=e.code)
            out.append(Question(f"two-hop-{i:03d}", text, "two-hop", gold, p.value(key)))
        return out


# --- generator --------------------------------------------------------------------------------


def _products(rng: random.Random, n: int) -> list[Product]:
    combos = [(f, k, s) for f in FAMILIES for k in SIZES for s in SIZES[k]]
    chosen = sorted(rng.sample(combos, n), key=lambda c: (c[0], c[1], c[2]))
    codes = iter(rng.sample(range(100, 1000), 4 * n))
    products = []
    for family, kind, size in chosen:
        faults = rng.sample(FAULTS, 4)
        errors = tuple(ErrorCode(f"E-{next(codes)}", f, rng.choice(f.values)) for f in faults)
        power = (
            size if kind in ("HP", "HX") else (round(size / 100, 1) if kind == "WH" else size / 10)
        )
        products.append(
            Product(
                sku=f"{kind}{size}-{family[:3].upper()}",
                name=f"{family} {kind} {size}",
                family=family,
                kind=kind,
                year=rng.randint(2019, 2026),
                power_kw=float(power),
                weight_kg=rng.randint(35, 240),
                noise_db=rng.randint(38, 62),
                refrigerant=rng.choice(REFRIGERANTS),
                warranty_years=rng.choice((2, 3, 5, 7)),
                return_days=rng.choice((14, 30, 45, 60)),
                service_months=rng.choice((12, 18, 24, 36)),
                firmware=f"{rng.randint(2, 6)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}",
                clearance_cm=rng.choice((20, 30, 40, 50, 60)),
                errors=errors,
            )
        )
    return products


def _article(word: str) -> str:
    return "an" if word[0] in "aeiou" else "a"


def _manual(p: Product) -> Document:
    desc, use = KINDS[p.kind]
    sections = [
        Section(
            "Overview",
            f"The {p.name} is {_article(desc)} {desc} for {use}. It belongs to the {p.family} series and was "
            f"introduced in {p.year}. This manual covers installation, operation and service.",
        ),
        Section(
            "Specifications",
            f"Rated output: {p.power_kw:g} kW. Weight: {p.weight_kg} kg. Sound power level: "
            f"{p.noise_db} dB(A). Refrigerant: {p.refrigerant}.",
        ),
        Section(
            "Installation",
            f"Leave at least {p.clearance_cm} cm of free space on every side. Mount the unit on a "
            "level base and connect it with flexible hoses to reduce the transfer of vibration.",
        ),
        Section(
            "Maintenance",
            f"Have the unit serviced by a certified installer every {p.service_months} months. "
            "Clean the air filter and check the condensate drain at each service.",
        ),
        *(Section(f"Error {e.code}", e.text) for e in p.errors),
        Section(
            "Warranty and returns",
            f"The manufacturer's warranty covers {p.warranty_years} years from installation. "
            f"Unused units in their original packaging can be returned within {p.return_days} "
            "days of delivery.",
        ),
        Section(
            "Firmware",
            f"The current firmware is version {p.firmware}. Updates are installed through the "
            "service app; the unit restarts once and keeps its settings.",
        ),
    ]
    return Document(
        f"manual-{p.sku}",
        "manual",
        f"{p.name} · Installation and operating manual",
        tuple(sections),
    )


WORKFLOWS = {
    "rma": (
        "Return authorization",
        "A customer wants to return a unit, defective or not.",
        (
            "Check the purchase date against the product's return window.",
            "Issue an RMA number and send the return label.",
            "Inspect the unit when it arrives and decide on refund or repair.",
        ),
    ),
    "visit": (
        "Technician visit",
        "A fault cannot be fixed remotely.",
        (
            "Check the customer's service plan and its response time.",
            "Book the earliest slot within that response time.",
            "Send the technician the error code and the serial number.",
        ),
    ),
    "escalation": (
        "Escalation",
        "A ticket stays open without a solution.",
        (
            "Summarize the steps already taken in the ticket.",
            "Assign the ticket to second-level support.",
            "Inform the customer about the new contact person.",
        ),
    ),
    "firmware": (
        "Firmware rollout",
        "A new firmware version is released.",
        (
            "Install the version on the test fleet.",
            "Roll it out in waves and watch the error rates.",
            "Roll back units that report new errors.",
        ),
    ),
}


def _bulletins(rng: random.Random, products: list[Product], n: int):
    docs, truth = [], {}
    for i, p in enumerate(sorted(rng.sample(products, n), key=lambda p: p.sku)):
        problem, part = rng.choice(BULLETIN_PROBLEMS)
        number = f"SB-{rng.randint(2023, 2026)}-{i + 1:02d}"
        part_no, days = f"P-{rng.randint(10000, 99999)}", rng.choice(("30", "60", "90", "180"))
        sections = (
            Section(
                "Affected units",
                f"This bulletin applies to the {p.name} with serial numbers up to "
                f"SN-{p.sku}-{rng.randint(20000, 60000)}. Installers receive it by email.",
            ),
            Section("Problem", problem + " No other symptoms have been reported."),
            Section(
                "Action",
                f"Replace the {part} with part number {part_no} at the next service, free of "
                f"charge to the customer, within {days} days of this bulletin.",
            ),
        )
        doc_id = f"bulletin:{p.sku}"
        docs.append(Document(doc_id, "bulletin", f"Service bulletin {number}", sections))
        truth[doc_id] = (part_no, days)
    return docs, truth


def _policy_docs(policy: dict[str, str]) -> list[Document]:
    docs = []
    for key, title in POLICY_DOCS.items():
        by_heading: dict[str, list[str]] = {}
        if key in WORKFLOWS:
            _, trigger, steps = WORKFLOWS[key]
            by_heading["When it applies"] = [trigger]
            by_heading["Steps"] = [f"{i}. {s}" for i, s in enumerate(steps, 1)]
        for f in POLICY_FACTS:
            if f.doc == key:
                by_heading.setdefault(f.heading, []).append(f.sentence.format(v=policy[f.key]))
        first = next(iter(by_heading))
        by_heading[first].append(POLICY_FILLER[key])
        sections = tuple(Section(h, " ".join(t)) for h, t in by_heading.items())
        kind = "workflow" if key in WORKFLOWS else "policy"
        docs.append(Document(f"policy-{key}", kind, title, sections))
    return docs


def _workflows(policy: dict[str, str]) -> tuple[Workflow, ...]:
    rules = {
        "rma": f"An RMA number is valid for {policy['rma_valid']} days.",
        "visit": f"Free cancellation up to {policy['visit_cancel']} hours before the visit.",
        "escalation": f"Escalate after {policy['escalation_hours']} hours without a solution.",
        "firmware": f"First wave: {policy['rollout_share']} percent of connected units.",
    }
    return tuple(
        Workflow(key, name, trigger, steps, rules[key])
        for key, (name, trigger, steps) in WORKFLOWS.items()
    )


def _chat(rng: random.Random, number: int, p: Product, plan: str, response: str) -> SupportChat:
    e = rng.choice(p.errors)
    who = rng.choice(FIRST_NAMES)
    serial = f"SN-{p.sku}-{rng.randint(10000, 99999)}"
    ticket = f"T-{number}"
    resolution = rng.choice(("self-fix", "technician", "return"))
    turns = [
        (f"Hello, this is {who}. My {p.name} shows {e.code} since this morning.", "I am sorry to hear that. Could you give me the serial number from the type plate?"),
        (f"Sure, it is {serial}.", f"Thank you. {e.code} means that {e.fault.short}. {e.fault.fix}"),
    ]  # fmt: skip
    if resolution == "self-fix":
        turns.append(
            ("That worked, the unit is running again.", f"Great. I am closing ticket {ticket}.")
        )
    elif resolution == "technician":
        turns.append(
            (f"That did not help. I have the {plan} plan.", f"Then I am booking a technician; with {plan} someone is with you within {response} hours. Your ticket is {ticket}.")
        )  # fmt: skip
    else:
        turns.append(
            (f"I would rather send it back. I have the {plan} plan.", f"Understood, I am starting a return authorization under ticket {ticket}.")
        )  # fmt: skip
    return SupportChat(ticket, who, p.sku, serial, e.code, plan, resolution, tuple(turns))


def _ticket_doc(chat: SupportChat, p: Product) -> Document:
    outcome = {
        "self-fix": "The customer fixed it following the instructions.",
        "technician": "A technician visit was booked.",
        "return": "A return authorization was started.",
    }[chat.resolution]
    text = (
        f"Customer reported error {chat.code} on a {p.name} (serial {chat.serial}, plan "
        f"{chat.plan}). The agent explained the instructions from the manual. {outcome}"
    )
    title = f"Support ticket {chat.ticket}"
    return Document(f"ticket-{chat.ticket}", "ticket", title, (Section("Summary", text),))


def make_customer(
    seed: int = 0, n_products: int = 30, n_chats: int = 40, n_bulletins: int = 24
) -> Customer:
    """The whole synthetic company for ``seed``. Identical for identical arguments."""
    rng = random.Random(seed)
    name = f"{rng.choice(COMPANY_FIRST)} {rng.choice(COMPANY_LAST)}"
    policy = {f.key: rng.choice(f.values) for f in POLICY_FACTS}
    products = _products(rng, n_products)
    response = {
        "Basic": policy["basic_response"],
        "Plus": policy["plus_response"],
        "Premium": policy["premium_response"],
    }
    chats = []
    for i in range(n_chats):
        p, plan = rng.choice(products), rng.choice(PLANS)
        chats.append(_chat(rng, 48000 + 17 * i + rng.randint(0, 9), p, plan, response[plan]))
    bulletin_docs, bulletins = _bulletins(rng, products, n_bulletins)
    documents = (
        [_manual(p) for p in products]
        + bulletin_docs
        + _policy_docs(policy)
        + [_ticket_doc(c, next(p for p in products if p.sku == c.product)) for c in chats]
    )
    return Customer(
        seed,
        name,
        tuple(products),
        tuple(documents),
        tuple(chats),
        _workflows(policy),
        policy,
        bulletins,
    )


def answer_matches(answer: str, expected: str) -> bool:
    """Does ``answer`` state ``expected``? Every word and number of ``expected`` must appear as a
    whole token, so "15" does not count for "5", nor "5.0.12" for "5"."""
    tokens = set(_TOKEN.findall(answer.lower()))
    return all(t in tokens for t in _TOKEN.findall(expected.lower()))


_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
