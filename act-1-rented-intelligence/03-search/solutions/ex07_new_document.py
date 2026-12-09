"""Solution to exercise 03.7: index a new kind of document, a page of frequently asked questions.

A new document becomes searchable in three steps: split it into sections, give every section the
context it needs, and add the sections to both indexes. The FAQ's sections are questions with
their answers and each starts with the subject it is about, so the title is enough context here
and no model call is needed; a FAQ whose answers say "it" and "this unit" would need a written
context like the other documents.

The two-tower model is not retrained: it encodes the new sections with the weights it has. The
script shows that new questions find the FAQ and that the 220 test questions are found as often
as before (recall@10 of the lab's search engine, before and after).

    uv run python act-1-rented-intelligence/03-search/solutions/ex07_new_document.py
"""

from __future__ import annotations

from lab.core.stats import share
from lab.customer import Chunk, Document, Section
from lab.search import examples as ex
from lab.search.metrics import recall_at_k
from lab.search.tool import Searcher

FAQ = Document(
    "faq-general",
    "faq",
    "Frequently asked questions",
    (
        Section(
            "Solar power",
            "Can a heat pump run on solar power? Yes. Connect the photovoltaic inverter to the "
            "smart-grid input, and the heat pump raises the storage temperature by 5 kelvin when "
            "surplus power is available.",
        ),
        Section(
            "Holiday mode",
            "What should I do with the heating while I am on holiday? Switch to holiday mode in "
            "the menu: the unit keeps the rooms at 12 degrees and protects the pipes from frost.",
        ),
        Section(
            "Subsidies",
            "Is there a subsidy for replacing an oil boiler? Many regions pay one. The installer "
            "certificate that the company issues after commissioning is the document they ask for.",
        ),
    ),
)

NEW_QUESTIONS = {
    "Can I power my heat pump with the solar panels on my roof?": "faq-general#00",
    "We are away for two weeks in winter, how should we leave the heating?": "faq-general#01",
    "Which document do I need to apply for a subsidy for my new heat pump?": "faq-general#02",
}


def faq_chunks() -> list[Chunk]:
    return [
        Chunk(f"{FAQ.id}#{i:02d}", FAQ.id, FAQ.title, s.heading, s.text)
        for i, s in enumerate(FAQ.sections)
    ]


def main() -> None:
    old_chunks = list(ex.customer().chunks)
    old_texts = ex.chunk_texts("context")
    new = faq_chunks()
    searcher = Searcher(old_chunks + new, old_texts + [c.titled for c in new], ex.two_tower())

    for question, gold in NEW_QUESTIONS.items():
        ranking = [c.id for c in searcher.search(question, 10)]
        rank = ranking.index(gold) + 1 if gold in ranking else None
        print(f"rank {rank}: {question}")
        assert rank is not None  # in the top 10, as recall@10 counts it

    questions = ex.questions()
    before = recall_at_k(
        questions, [[c.id for c in ex.searcher().search(q.text, 10)] for q in questions]
    )
    after = recall_at_k(questions, [[c.id for c in searcher.search(q.text, 10)] for q in questions])
    print(f"test questions, recall@10 before: {share(*before)}, after: {share(*after)}")
    assert abs(before[0] - after[0]) <= 3


if __name__ == "__main__":
    main()
