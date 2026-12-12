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
        raise NotImplementedError("text: not written yet")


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
        raise NotImplementedError("value: not written yet")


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
        raise NotImplementedError("text: not written yet")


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
        raise NotImplementedError("plain: The section as it stands in the document, without its document's title")

    @property
    def titled(self) -> str:
        """The section with the document title in front: context without a model."""
        raise NotImplementedError("titled: The section with the document title in front: context without a model")


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    kind: str  # code | symptom | scoped | paraphrase | bulletin | two-hop
    gold: tuple[str, ...]  # chunk ids, in the order a reader needs them; the last one answers
    answer: str

    @property
    def hops(self) -> int:
        raise NotImplementedError("hops: not written yet")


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
        raise NotImplementedError("messages: not written yet")

    def facts(self) -> tuple[Fact, ...]:
        """Ground truth in the shape of chapter 02: slot, value, the turn that states it."""
        raise NotImplementedError("facts: Ground truth in the shape of chapter 02: slot, value, the turn that states it")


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
        raise NotImplementedError("chunks: not written yet")

    @cached_property
    def _chunk_index(self) -> dict[str, Chunk]:
        raise NotImplementedError("_chunk_index: not written yet")

    def chunk(self, chunk_id: str) -> Chunk:
        raise NotImplementedError("chunk: not written yet")

    def document(self, doc_id: str) -> Document:
        raise NotImplementedError("document: not written yet")

    def product(self, sku: str) -> Product:
        raise NotImplementedError("product: not written yet")

    def error(self, code: str) -> tuple[Product, ErrorCode]:
        raise NotImplementedError("error: not written yet")

    # --- ground truth --------------------------------------------------------------------

    def _section_chunk(self, doc_id: str, heading: str) -> str:
        raise NotImplementedError("_section_chunk: not written yet")

    def all_questions(self, split: str = "test") -> dict[str, list[Question]]:
        """Every question the generator can ask, by kind, in a fixed order.

        Customers describe a fault or ask about a policy in several ways. The ``train`` split
        uses the first phrasing of each, the ``test`` split the others, so a model trained on
        one company's ``train`` questions never sees a test question's wording.
        """
        raise NotImplementedError("all_questions: Every question the generator can ask, by kind, in a fixed order")

    def questions(self, per_kind: int = 50, bulletins: int = 20) -> list[Question]:
        """The retrieval test set: ``per_kind`` questions of each kind, ``bulletins`` about
        service bulletins.

        Each question has exactly one chunk that answers it. Symptom questions use error codes
        that no code question asks about, so the two kinds do not share answers.
        """
        raise NotImplementedError("questions: The retrieval test set: ``per_kind`` questions of each kind, ``bulletins`` about")

    def training_pairs(self) -> list[tuple[str, str]]:
        """(question, answering chunk with its title) for every ``train`` question."""
        raise NotImplementedError("training_pairs: (question, answering chunk with its title) for every ``train`` question")

    def hop_questions(self, n: int = 20) -> list[Question]:
        """Questions that name an error code and ask for a property of its product: a reader
        has to find the code's manual first, then the section with the property."""
        raise NotImplementedError("hop_questions: Questions that name an error code and ask for a property of its product: a reader")


# --- generator --------------------------------------------------------------------------------


def _products(rng: random.Random, n: int) -> list[Product]:
    raise NotImplementedError("_products: not written yet")


def _article(word: str) -> str:
    raise NotImplementedError("_article: not written yet")


def _manual(p: Product) -> Document:
    raise NotImplementedError("_manual: not written yet")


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
    raise NotImplementedError("_bulletins: not written yet")


def _policy_docs(policy: dict[str, str]) -> list[Document]:
    raise NotImplementedError("_policy_docs: not written yet")


def _workflows(policy: dict[str, str]) -> tuple[Workflow, ...]:
    raise NotImplementedError("_workflows: not written yet")


def _chat(rng: random.Random, number: int, p: Product, plan: str, response: str) -> SupportChat:
    raise NotImplementedError("_chat: not written yet")


def _ticket_doc(chat: SupportChat, p: Product) -> Document:
    raise NotImplementedError("_ticket_doc: not written yet")


def make_customer(
    seed: int = 0, n_products: int = 30, n_chats: int = 40, n_bulletins: int = 24
) -> Customer:
    """The whole synthetic company for ``seed``. Identical for identical arguments."""
    raise NotImplementedError("make_customer: The whole synthetic company for ``seed``. Identical for identical arguments")


def answer_matches(answer: str, expected: str) -> bool:
    """Does ``answer`` state ``expected``? Every word and number of ``expected`` must appear as a
    whole token, so "15" does not count for "5", nor "5.0.12" for "5"."""
    raise NotImplementedError("answer_matches: Does ``answer`` state ``expected``? Every word and number of ``expected`` must appear as a")


_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
