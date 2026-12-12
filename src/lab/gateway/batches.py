"""The installer partners' batches: long free-text requests full of personal data, with ground truth.

The customer's installer partners send batches of service requests by email: several end
customers per batch, each with name, address, phone number, often an email address, the unit, its
serial number and the error code, and a note in whatever words the installer chose. The customer's
data protection agreement allows these personal data to be processed only on systems it controls.

``make_batch`` generates such batches from a seed, the way the rest of the course generates its
customer: every value of personal data is known (``Batch.truth``), so a detector can be measured
against it, and so can what survives of the information the agent needs (product and error code).
The generator writes the formats installers use: a field list, a line of a table, and prose; names
of end customers come from a long list of which the detector knows only part, a note sometimes
names a second person (a neighbour, a tenant) or writes a name in lower case. The shares are
assumptions of the generator (``RARE_NAME``, ``NOTES``), standing in for a sample of the
partners' real emails, which a real project would label first.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from lab.customer import Customer

FIRST_COMMON = (
    "Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ines", "Jonas", "Katrin",
    "Lukas", "Mara", "Nils", "Olga", "Paul", "Rosa", "Stefan", "Tara", "Uwe", "Julia", "Thomas",
    "Sabine", "Michael", "Laura", "Markus", "Petra", "Jan", "Eva", "Martin",
)  # fmt: skip
FIRST_RARE = (
    "Aurelio", "Bogdan", "Chiamaka", "Dorota", "Eamon", "Fenna", "Gaspard", "Hrafn", "Ilona",
    "Jorien", "Kemal", "Liesbeth", "Mirela", "Nuno", "Oona", "Pieter", "Quirin", "Radka",
    "Siobhan", "Teodor", "Ulla", "Vesna", "Wiebke", "Ximena", "Zdenek",
)  # fmt: skip
LAST = (
    "Okafor", "Becker", "Novak", "Jansen", "Moreau", "Rossi", "Kowalski", "Fischer", "Svensson",
    "Dubois", "Horvat", "Schmitt", "Van Dijk", "Lindqvist", "Papadopoulos", "Keller", "Nowak",
    "Bauer", "Petit", "Esposito", "De Vries", "Wagner", "Bergstrom", "Marin", "Hoffmann",
    "Laurent", "Kaya", "Weber", "Costa", "Richter",
)  # fmt: skip
STREETS = {
    "de": (
        "Lindenweg",
        "Gartenstraße",
        "Am Mühlbach",
        "Schillerstraße",
        "Birkenallee",
        "Ringstraße",
    ),
    "nl": ("Kerkstraat", "Dorpsweg", "Molenlaan", "Prinsengracht"),
    "fr": ("Rue des Lilas", "Avenue Victor Hugo", "Chemin du Moulin"),
}
CITIES = {
    "de": (("50667", "Köln"), ("79098", "Freiburg"), ("04109", "Leipzig"), ("93047", "Regensburg"),
           ("24103", "Kiel")),
    "nl": (("3511 AB", "Utrecht"), ("9711 CN", "Groningen"), ("5611 AZ", "Eindhoven")),
    "fr": (("67000", "Strasbourg"), ("69002", "Lyon"), ("31000", "Toulouse")),
}  # fmt: skip
PHONES = {
    "de": ("+49 151 {a}{b}", "0151 {a}{b}", "(0221) {a} {b}", "0221/{a}{b}"),
    "nl": ("+31 6 {a} {b}", "06-{a}{b}"),
    "fr": ("+33 6 {a} {b}", "06 {p}"),
}
PARTNERS = ("Nordwind Heiztechnik", "Wärme am Rhein", "Klimabouw Utrecht", "Thermo Sud-Est",
            "Baltic Energie", "Alpen Heizung")  # fmt: skip

RARE_NAME = 0.25  # share of end customers whose first name is not on the detector's list
NOTES = {  # what the note of a request says besides the fault, with its assumed share
    "none": 0.30,
    "first-name": 0.25,  # "Please call before the visit, Anna works shifts."
    "neighbour": 0.15,  # a second person, named in prose without a label or title
    "lower-case": 0.10,  # a name written in lower case
    "title": 0.20,  # "Dr. Okafor asked for a morning slot."
}


@dataclass(frozen=True)
class Value:
    kind: str  # PERSON | EMAIL | PHONE | ADDRESS | SERIAL
    text: str
    where: str  # "field" | "note": a field the installer filled in, or free prose


@dataclass(frozen=True)
class Batch:
    id: str
    partner: str
    text: str
    truth: tuple[Value, ...]  # every value of personal data in the text
    keep: tuple[str, ...]  # what the agent needs and must survive: product names, error codes
    notes: tuple[str, ...]  # the kind of note of each request


def _phone(rng: random.Random, country: str) -> str:
    form = rng.choice(PHONES[country])
    a, b = rng.randint(100, 999), rng.randint(1000, 9999)
    pairs = " ".join(f"{rng.randint(10, 99)}" for _ in range(4))
    return form.format(a=a, b=b, p=pairs)


def _person(rng: random.Random) -> tuple[str, str]:
    first = rng.choice(FIRST_RARE if rng.random() < RARE_NAME else FIRST_COMMON)
    return first, rng.choice(LAST)


def _pick(rng: random.Random, shares: dict[str, float]) -> str:
    x, total = rng.random(), 0.0
    for key, share in shares.items():
        total += share
        if x < total:
            return key
    return key


def _request(
    rng: random.Random, customer: Customer, number: int
) -> tuple[str, list[Value], list[str], str]:
    country = rng.choice(("de", "de", "nl", "fr"))
    first, last = _person(rng)
    street = f"{rng.choice(STREETS[country])} {rng.randint(1, 120)}"
    code, city = rng.choice(CITIES[country])
    town = f"{code} {city}"
    phone = _phone(rng, country)
    email = f"{first.lower()}.{last.lower().replace(' ', '')}{rng.randint(1, 99)}@mail.example"
    product = rng.choice(customer.products)
    error = rng.choice(product.errors).code
    serial = f"SN-{product.sku}-{rng.randint(10000, 99999)}"
    with_email = rng.random() < 0.6
    truth = [Value("PERSON", f"{first} {last}", "field"), Value("ADDRESS", street, "field"),
             Value("ADDRESS", town, "field"), Value("PHONE", phone, "field"),
             Value("SERIAL", serial, "field")]  # fmt: skip
    if with_email:
        truth.append(Value("EMAIL", email, "field"))
    form = rng.choice(("fields", "table", "prose"))
    if form == "fields":
        lines = [f"{number}. Customer: {first} {last}", f"Address: {street}, {town}",
                 f"Phone: {phone}" + (f", {email}" if with_email else ""),
                 f"Unit: {product.name}, serial {serial}, shows {error}."]  # fmt: skip
        text = "\n".join(lines)
    elif form == "table":
        mail = f" | {email}" if with_email else ""
        text = f"{number}. {last.upper()}, {first} | {street} | {town} | {phone}{mail} | {product.name} | {serial} | {error}"
    else:
        reach = f" or {email}" if with_email else ""
        text = (
            f"{number}. At {first} {last}'s house, {street}, {town}, the {product.name} "
            f"({serial}) shows {error} again. Reach the customer on {phone}{reach}."
        )
    note = _pick(rng, NOTES)
    if note == "first-name":
        text += f"\nNote: please call before the visit, {first} works shifts."
    elif note == "neighbour":
        f2, l2 = _person(rng)
        text += f"\nNote: the neighbour {f2} {l2} has the same unit with the same fault."
        truth.append(Value("PERSON", f"{f2} {l2}", "note"))
    elif note == "lower-case":
        f3, l3 = _person(rng)
        p3 = _phone(rng, country)
        text += f"\nNote: the house is let, call the tenant {f3.lower()} {l3.lower()} on {p3}."
        truth += [Value("PERSON", f"{f3} {l3}", "note"), Value("PHONE", p3, "note")]
    elif note == "title":
        title = rng.choice(("Dr.", "Prof."))
        text += f"\nNote: {title} {last} asked for a morning slot."
    return text, truth, [product.name, error], note


def make_batch(customer: Customer, index: int, seed: int = 0) -> Batch:
    """Batch ``index``: one installer's email with 2 to 6 service requests."""
    rng = random.Random(f"{customer.seed}:batch:{seed}:{index}")
    partner = rng.choice(PARTNERS)
    parts, truth, keep, notes = [], [], [], []
    for i in range(rng.randint(2, 6)):
        text, values, needed, note = _request(rng, customer, i + 1)
        parts.append(text)
        truth += values
        keep += needed
        notes.append(note)
    body = (
        f"From: service@{partner.lower().replace(' ', '-').replace('ä', 'ae')}.example\n"
        f"Subject: service requests\n\nHello, please schedule the following visits.\n\n"
        + "\n\n".join(parts)
        + f"\n\nKind regards, {partner} service desk"
    )
    return Batch(f"batch-{index:05d}", partner, body, tuple(truth), tuple(keep), tuple(notes))


def make_batches(customer: Customer, n: int, seed: int = 0) -> list[Batch]:
    return [make_batch(customer, i, seed) for i in range(n)]


def _present(value: str, text: str) -> bool:
    return re.search(rf"(?<![\w]){re.escape(value)}(?![\w])", text, re.IGNORECASE) is not None


def leaked(value: Value, masked: str) -> bool:
    """Does any identifying part of ``value`` still stand in ``masked``? For a person that is the
    full name, the first name or the family name; for anything else the value itself."""
    if value.kind == "PERSON":
        parts = [value.text, *value.text.split(" ", 1)]
        return any(_present(p, masked) for p in parts if len(p) > 2)
    return _present(value.text, masked)


@dataclass(frozen=True)
class BatchResult:
    batch: Batch
    masked: str
    leaks: tuple[Value, ...]
    lost: tuple[str, ...]  # needed information that the masking destroyed

    @property
    def clean(self) -> bool:
        return not self.leaks


def check(batch: Batch, masked: str) -> BatchResult:
    leaks = tuple(v for v in batch.truth if leaked(v, masked))
    lost = tuple(k for k in batch.keep if k not in masked)
    return BatchResult(batch, masked, leaks, lost)
