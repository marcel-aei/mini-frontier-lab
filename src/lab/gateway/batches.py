"""The installer partners' batches: free text full of personal data, with its ground truth.

The customer's installer partners send batches of service requests: several end customers per
batch, each with name, street, postcode, phone number, email address, the unit, its serial
number and the error code, written in one of four styles the partners use. The customer's data
protection agreement allows these data to be processed only on systems it controls. Everything
here is synthetic: the names, streets and numbers come from lists and a random generator, and no
real person is meant.

``make_batch`` writes batches of that shape from a seed and records where every piece of personal
data stands (``Batch.spans``), so that a detector can be measured instead of trusted. Lesson 06.12
measures it in front of a model provider (``lab.gateway.pii`` replaces what it finds by tokens);
lesson 08.5 measures it in front of training (``lab.data.pii``).

``redact_spans`` is the kind of detector a gateway or a pipeline starts with: patterns for the
formats (email, phone, postcode, street, serial number) and a list of known names. Its recall on
names depends on the list, and a list never holds every name: ``GAZETTEER`` knows only part of the
names that ``make_batch`` uses, as a real list knows only part of the names of real customers.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from lab.customer import make_customer

FIRST = (
    "Anna", "Ben", "Clara", "David", "Elif", "Felix", "Greta", "Hannes", "Ines", "Jonas",
    "Katrin", "Lukas", "Mara", "Nils", "Olga", "Paul", "Rosa", "Stefan", "Tara", "Uwe",
    "Amara", "Bogdan", "Chiara", "Dries", "Emre", "Fenna", "Goran", "Hiroshi", "Ilse", "Joaquim",
    "Kasia", "Laurent", "Malin", "Nuno", "Oona", "Pieter", "Radka", "Sanne", "Tiago", "Yusuf",
)  # fmt: skip
LAST = (
    "Becker", "Schmidt", "Wagner", "Dubois", "Moreau", "Rossi", "Bianchi", "de Vries",
    "Jansen", "Novak", "Kowalski", "Nielsen", "Larsen", "Silva", "Costa", "Huber",
    "Okonkwo", "Van den Berg", "Haddad", "Szabo", "Lindqvist", "Papadopoulos", "Ferreira",
    "Vasquez", "Yilmaz", "Mbeki", "Oyelaran", "Brennan", "Kovacs", "Nakamura",
)  # fmt: skip
# Names the generator never uses unless asked to: for measuring a list on names it does not hold.
OTHER_FIRST = (
    "Aiko", "Bjarne", "Cosima", "Dragan", "Esra", "Fintan", "Gwen", "Halvard", "Irina", "Jesper",
    "Kofi", "Leonie", "Mateo", "Noor", "Ottilie", "Priya", "Quentin", "Rasmus", "Selin", "Timo",
)  # fmt: skip
OTHER_LAST = (
    "Achterberg", "Bauer", "Castellano", "Dimitrov", "Eriksen", "Fontaine", "Gallo", "Hartmann",
    "Ivanova", "Jovanovic", "Keller", "Lombardi", "Marchetti", "Nowak", "Olsen",
)  # fmt: skip
# The detector's list of names: the first 20 first names and the first 16 last names, the
# share of the generator's names a list could plausibly hold.
GAZETTEER = frozenset(FIRST[:20] + LAST[:16])

GERMAN = ("Linden", "Birken", "Garten", "Mühlen", "Rosen")
PLACES = (  # country, format of street and number, street names, postcode, cities
    ("DE", "{s}straße {n}", GERMAN, "{d5}", ("Berlin", "Leipzig", "Kassel", "Freiburg")),
    ("DE", "{s}weg {n}", GERMAN, "{d5}", ("Hamburg", "Bremen", "Ulm")),
    ("AT", "{s}gasse {n}", GERMAN, "{d4}", ("Wien", "Graz", "Linz")),
    ("NL", "{s}straat {n}", ("Kerk", "Molen", "Linde"), "{d4} {AB}", ("Utrecht", "Delft")),
    ("FR", "{n} rue des {s}", ("Lilas", "Tilleuls", "Écoles"), "{d5}", ("Lyon", "Nantes")),
    ("IT", "Via {s} {n}", ("Roma", "Garibaldi", "Mazzini"), "{d5}", ("Torino", "Bologna")),
)
DIAL = {"DE": "+49", "AT": "+43", "NL": "+31", "FR": "+33", "IT": "+39"}

TITLES = ("Mr", "Ms", "Mrs", "Dr")
TYPES = ("name", "street", "postcode", "phone", "email", "serial")


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str


@dataclass(frozen=True)
class Batch:
    text: str
    spans: tuple[Span, ...]  # the personal data, by position

    def values(self, kind: str) -> list[str]:
        return [self.text[s.start : s.end] for s in self.spans if s.kind == kind]


class _Writer:
    """Appends text and remembers where each piece of personal data went."""

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.spans: list[Span] = []
        self.pos = 0

    def add(self, text: str, kind: str | None = None) -> None:
        if kind:
            self.spans.append(Span(self.pos, self.pos + len(text), kind))
        self.parts.append(text)
        self.pos += len(text)

    def batch(self) -> Batch:
        return Batch("".join(self.parts), tuple(self.spans))


def _digits(rng: random.Random, n: int) -> str:
    return "".join(str(rng.randrange(10)) for _ in range(n))


def _phone(rng: random.Random, country: str) -> str:
    if rng.random() < 0.5:
        return f"{DIAL[country]} {rng.randrange(20, 99)} {_digits(rng, 4)} {_digits(rng, 4)}"
    return f"0{rng.randrange(150, 180)} {_digits(rng, 7)}"


def _person(rng: random.Random, names=(FIRST, LAST)) -> dict[str, str]:
    country, street_fmt, stems, post_fmt, cities = rng.choice(PLACES)
    first, last = rng.choice(names[0]), rng.choice(names[1])
    post = post_fmt.format(
        d5=_digits(rng, 5), d4=str(rng.randrange(1000, 9999)), AB=rng.choice(("AB", "KL", "TR"))
    )
    email_last = last.lower().replace(" ", "")
    return {
        "first": first,
        "last": last,
        "street": street_fmt.format(s=rng.choice(stems), n=rng.randrange(1, 120)),
        "postcode": f"{post} {rng.choice(cities)}",
        "phone": _phone(rng, country),
        "email": f"{first.lower()}.{email_last}@mail.example",
    }


def make_batch(seed: int, tickets: int = 6, customer_seed: int = 0, names=(FIRST, LAST)) -> Batch:
    """One installer partner's batch: a header and ``tickets`` requests, each about one end
    customer, written in one of four styles the partners use. ``names`` are the lists of first
    and last names to draw from."""
    rng = random.Random(seed)
    customer = make_customer(customer_seed)
    w = _Writer()
    w.add(f"Service batch B-{rng.randrange(1000, 9999)} from installer partner ")
    w.add(f"{rng.choice(('Nordwärme', 'Klimabau', 'Thermotec', 'Eco Install'))} GmbH\n\n")
    for i in range(tickets):
        p = _person(rng, names)
        product = rng.choice(customer.products)
        code = rng.choice(product.errors).code
        serial = f"SN-{product.sku}-{rng.randrange(10000, 99999)}"
        style = rng.randrange(4)
        w.add(f"{i + 1}. ")
        if style == 0:
            w.add(f"{p['last']}, {p['first']}", "name")
            w.add(" - ")
        elif style == 1:
            w.add("Customer: ")
            w.add(f"{p['first']} {p['last']}", "name")
            w.add(", ")
        elif style == 2:
            w.add(rng.choice(("Mr ", "Ms ")))
            w.add(p["last"], "name")
            w.add(", ")
        else:
            w.add("The end customer, ")
            w.add(f"{p['first']} {p['last']}", "name")
            w.add(", lives at ")
        w.add(p["street"], "street")
        w.add(", ")
        w.add(p["postcode"], "postcode")
        w.add(". Phone ")
        w.add(p["phone"], "phone")
        w.add(", email ")
        w.add(p["email"], "email")
        w.add(f".\n   {product.name} (")
        w.add(serial, "serial")
        w.add(f") shows {code}. ")
        if style == 3:
            w.add(f"{p['first']} asks for a technician this week.\n\n")
            w.spans.append(
                Span(w.pos - len(" asks for a technician this week.\n\n") - len(p["first"]),
                     w.pos - len(" asks for a technician this week.\n\n"), "name")
            )  # fmt: skip
        else:
            w.add("Please send a technician.\n\n")
    return w.batch()


# --- the detector ------------------------------------------------------------------------------

_NAME = r"[A-Z][a-z]+(?: (?:de|van|den|der) [A-Z][a-z]+| [A-Z][a-z]+)?"
PATTERNS = {
    "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
    "phone": r"\+\d{2}(?: \d{2,4}){2,3}|\b0\d{3} \d{6,8}\b",
    "postcode": r"\b\d{4,5}(?: [A-Z]{2})? [A-Z][a-zäöü]+\b",
    "street": (
        r"\b[A-ZÄÖÜ][a-zäöüß]+(?:straße|weg|gasse|straat) \d+\b"
        r"|\b\d+ rue des \w+|\bVia [A-Z][a-z]+ \d+\b"
    ),
    "serial": r"\bSN-[A-Z0-9]+-[A-Z]+-\d+\b",
    "title": r"\b(?:Mr|Ms|Mrs|Dr) (" + _NAME + ")",
}


# The same kinds of personal data in formats the generator does not write: how real text differs.
FORMAT_VARIANTS = (  # kind, sentence, the personal data in it
    ("phone", "Call 0351/4412907 after five.", "0351/4412907"),
    ("phone", "Reach me on +49 (0)351 4412907.", "+49 (0)351 4412907"),
    ("phone", "Mobile: 0172-5539018.", "0172-5539018"),
    ("phone", "Tel. 0043 1 5320 441.", "0043 1 5320 441"),
    ("email", "Write to anna.becker(at)web.de please.", "anna.becker(at)web.de"),
    ("email", "Mail ANNA.BECKER@WEB.DE today.", "ANNA.BECKER@WEB.DE"),
    ("postcode", "Delivery to D-04109 Leipzig.", "D-04109 Leipzig"),
    ("postcode", "She lives in 1010 WIEN.", "1010 WIEN"),
    ("street", "Address: Lindenstr. 12, Leipzig.", "Lindenstr. 12"),
    ("street", "Address: Am Mühlbach 3a.", "Am Mühlbach 3a"),
    ("street", "Address: Hauptstraße 7-9.", "Hauptstraße 7-9"),
    ("serial", "Unit serial sn-aurel-hp6-48211.", "sn-aurel-hp6-48211"),
)


def variant_caught(text: str, data: str) -> bool:
    """Is every letter and digit of ``data`` in ``text`` redacted?"""
    covered = [False] * len(text)
    for sp in redact_spans(text):
        for i in range(sp.start, sp.end):
            covered[i] = True
    start = text.index(data)
    return _caught(text, covered, Span(start, start + len(data), "any"))


def redact_spans(text: str) -> list[Span]:
    """Where the detector finds personal data: the patterns, then known names."""
    found: list[Span] = []
    for kind, pattern in PATTERNS.items():
        for m in re.finditer(pattern, text):
            if kind == "title":
                found.append(Span(m.start(1), m.end(1), "name"))
            else:
                found.append(Span(m.start(), m.end(), kind))
    # a known name, and a capitalized word right after a known first name or after
    # "Known, " (the two orders the batches use)
    cap = r"(?:(?:de |van den |Van den )?[A-Z][a-z]+)"
    for m in re.finditer(rf"\b({cap})(?:(, | )({cap}))?", text):
        first, sep, second = m.group(1), m.group(2), m.group(3)
        if first in GAZETTEER:
            found.append(Span(m.start(1), m.end(1), "name"))
            if second and sep == " " and first in FIRST:
                found.append(Span(m.start(3), m.end(3), "name"))
        if second and second in GAZETTEER:
            found.append(Span(m.start(3), m.end(3), "name"))
            after_last = sep == " " and second in LAST and first not in TITLES
            if (sep == ", " and second in FIRST) or after_last:
                found.append(Span(m.start(1), m.end(1), "name"))
    return found


def redact(text: str, mask: str = "[{kind}]") -> str:
    """The text with every found span replaced by its kind."""
    spans = sorted(redact_spans(text), key=lambda s: (s.start, -s.end))
    out, pos = [], 0
    for s in spans:
        if s.start < pos:
            continue
        out.append(text[pos : s.start])
        out.append(mask.format(kind=s.kind.upper()))
        pos = s.end
    out.append(text[pos:])
    return "".join(out)


def _caught(text: str, covered: list[bool], span: Span) -> bool:
    """Every letter and digit of the span is redacted; spaces and commas between the parts of
    a name ("Becker, Anna" as two names) need not be."""
    return all(covered[i] or not text[i].isalnum() for i in range(span.start, span.end))


def recall_by_kind(batches: list[Batch]) -> dict[str, tuple[int, int]]:
    """Per kind: how many pieces of personal data were fully covered by the detector's spans,
    out of how many."""
    out = {k: [0, 0] for k in TYPES}
    for b in batches:
        covered = [False] * len(b.text)
        for s in redact_spans(b.text):
            for i in range(s.start, s.end):
                covered[i] = True
        for s in b.spans:
            out[s.kind][1] += 1
            out[s.kind][0] += _caught(b.text, covered, s)
    return {k: (v[0], v[1]) for k, v in out.items()}


def false_redactions(batches: list[Batch]) -> tuple[int, int]:
    """Found spans that touch no personal data, out of all found spans."""
    wrong = total = 0
    for b in batches:
        for s in redact_spans(b.text):
            total += 1
            wrong += not any(s.start < t.end and t.start < s.end for t in b.spans)
    return wrong, total


def name_form(batch: Batch, span: Span) -> str:
    """How a name is written: "Last, First", "Mr Last", "First Last" or a first name alone."""
    text = batch.text[span.start : span.end]
    if ", " in text:
        return "Last, First"
    if batch.text[max(0, span.start - 3) : span.start] in ("Mr ", "Ms "):
        return "Mr/Ms Last"
    return "First Last" if " " in text else "first name alone"


def name_recall_by_form(batches: list[Batch]) -> dict[str, tuple[int, int]]:
    """Names caught out of present, by how they are written."""
    out: dict[str, list[int]] = {}
    for b in batches:
        covered = [False] * len(b.text)
        for s in redact_spans(b.text):
            for i in range(s.start, s.end):
                covered[i] = True
        for s in b.spans:
            if s.kind == "name":
                row = out.setdefault(name_form(b, s), [0, 0])
                row[1] += 1
                row[0] += _caught(b.text, covered, s)
    return {k: (v[0], v[1]) for k, v in sorted(out.items())}


# --- a batch through a detector ------------------------------------------------------------------


def coverage(text: str, spans) -> list[bool]:
    """Which characters of ``text`` the spans cover."""
    covered = [False] * len(text)
    for s in spans:
        for i in range(s.start, s.end):
            covered[i] = True
    return covered


@dataclass(frozen=True)
class BatchResult:
    batch: Batch
    missed: tuple[Span, ...]  # pieces of personal data not fully covered: they go out as written

    @property
    def clean(self) -> bool:
        return not self.missed


def check(batch: Batch, spans) -> BatchResult:
    """Which pieces of the batch's personal data the found ``spans`` leave uncovered."""
    covered = coverage(batch.text, spans)
    return BatchResult(batch, tuple(s for s in batch.spans if not _caught(batch.text, covered, s)))
