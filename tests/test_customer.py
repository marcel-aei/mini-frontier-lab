"""Tests for lab.customer: the synthetic company and its ground truth."""

from __future__ import annotations

from collections import Counter

from lab.customer import answer_matches, make_customer


def test_the_customer_is_seeded():
    assert make_customer(0) == make_customer(0)
    assert make_customer(0).name != make_customer(1).name or (
        make_customer(0).policy != make_customer(1).policy
    )


def test_every_question_points_at_a_chunk_that_answers_it():
    c = make_customer(0)
    for q in [*c.questions(), *c.hop_questions()]:
        chunk = c.chunk(q.gold[-1])
        assert answer_matches(chunk.text, q.answer), (q.text, chunk.text)


def test_the_test_set_has_its_kinds_and_no_shared_answers():
    qs = make_customer(0).questions()
    assert Counter(q.kind for q in qs) == {
        "code": 50,
        "symptom": 50,
        "scoped": 50,
        "paraphrase": 50,
        "bulletin": 20,
    }
    codes = {q.gold for q in qs if q.kind == "code"}
    assert not codes & {q.gold for q in qs if q.kind == "symptom"}
    assert len({q.id for q in qs}) == len(qs)


def test_scoped_sections_do_not_name_their_product():
    """The point of the chapter: the answer chunk alone cannot tell which product it is about."""
    c = make_customer(0)
    for q in c.questions():
        if q.kind in ("scoped", "bulletin"):
            chunk = c.chunk(q.gold[-1])
            assert not any(p.name in chunk.plain for p in c.products), chunk.plain


def test_train_and_test_wording_never_overlap():
    test = {q.text for q in make_customer(0).all_questions("test")["paraphrase"]}
    train = {q.text for s in (1, 2) for q in make_customer(s).all_questions("train")["paraphrase"]}
    assert test and train and not test & train
    symptoms = {
        q.text.split(" ", 3)[3] for q in make_customer(0).questions() if q.kind == "symptom"
    }
    train_symptoms = {q for q, _ in make_customer(1).training_pairs() if q.startswith("My ")}
    assert not any(s in t for s in symptoms for t in train_symptoms)


def test_two_hop_questions_name_the_code_not_the_product():
    c = make_customer(0)
    for q in c.hop_questions():
        assert q.hops == 2 and "E-" in q.text
        assert not any(p.name in q.text for p in c.products)


def test_support_chats_carry_their_ground_truth():
    c = make_customer(0)
    chat = c.chats[0]
    facts = {f.slot: f.value for f in chat.facts()}
    assert facts == {"serial": chat.serial, "code": chat.code, "plan": chat.plan}
    assert len(chat.messages()) == 2 * len(chat.turns)
    assert c.error(chat.code)[0].sku == chat.product
    assert {w.key for w in c.workflows} == {"rma", "visit", "escalation", "firmware"}


def test_answer_matching_is_strict_about_numbers():
    assert answer_matches("Answer: 5 years", "5")
    assert not answer_matches("Answer: 15", "5")
    assert not answer_matches("version 5.0.12", "5")
    assert answer_matches("Answer: E-417", "E-417")
    assert answer_matches(
        "The discharge temperature is too high.", "Discharge temperature too high"
    )
