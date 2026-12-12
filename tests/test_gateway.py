"""Tests for lab.gateway: tokens and the vault, the detector, the gateway client, the write guard,
the quotas and the audit log."""

from __future__ import annotations

import json

import pytest

from lab.clients import ScriptedLLM, ToolCall
from lab.clients.base import Message, Text, Thinking, ToolResult
from lab.customer import make_customer
from lab.evals.env import Env, make_env_tasks
from lab.gateway import (
    NOTE,
    TOKEN,
    AuditLog,
    Detector,
    Gateway,
    Pseudonymizer,
    QuotaExceeded,
    RequestRefused,
    Span,
    Tenant,
    TokenBucket,
    Vault,
    check,
    check_emails,
    check_writes,
    make_batch,
    request_checks,
    restore,
    share_minutes,
)
from lab.gateway.gateway import ENV_FIELDS
from lab.handover.traffic import NEW_CASES, WORKFLOWS, handover_task, make_case, pilot_tasks


@pytest.fixture(scope="module")
def customer():
    return make_customer(0)


# --- tokens and the vault ---------------------------------------------------------------------


def test_a_value_gets_the_same_token_in_a_tenant_and_another_in_the_next():
    a, b = Vault(b"tenant a"), Vault(b"tenant b")
    t1, t2 = a.token("NAME", "Anna Okafor"), a.token("NAME", "anna  okafor")
    assert t1 == t2 and TOKEN.fullmatch(t1)
    assert b.token("NAME", "Anna Okafor") != t1
    assert a.restore(f"Dear {t1}") == "Dear Anna Okafor"
    assert b.restore(f"Dear {t1}") == f"Dear {t1}" and b.unknown(t1) == [t1]


def test_forgetting_the_vault_makes_its_tokens_meaningless():
    v = Vault(b"k")
    t = v.token("EMAIL", "anna@mail.example")
    v.forget()
    assert v.restore(t) == t and v.key == b""


def test_restore_reaches_into_tool_arguments():
    v = Vault(b"k")
    to = v.token("EMAIL", "anna.48017@mail.example")
    args = {"to": to, "subject": "RMA", "body": [f"for {to}"]}
    assert restore(args, v) == {
        "to": "anna.48017@mail.example",
        "subject": "RMA",
        "body": ["for anna.48017@mail.example"],
    }


# --- the detector -------------------------------------------------------------------------------


def test_the_detector_finds_what_its_rules_describe():
    text = (
        "1. Customer: Anna Becker, Lindenweg 14, 50667 Berlin. Phone 0151 2345678, "
        "email anna.becker@mail.example.\n   Aurel HP 12 (SN-HP12-AUR-12345) shows E-417."
    )
    masked = Pseudonymizer(Vault(b"k")).text(text)
    for value in ("Anna", "Becker", "Lindenweg 14", "50667 Berlin", "0151 2345678",
                  "anna.becker@mail.example", "SN-HP12-AUR-12345"):  # fmt: skip
        assert value not in masked, value
    assert "Aurel HP 12" in masked and "E-417" in masked


def test_a_rule_left_out_lets_its_values_through():
    text = "Customer: Anna Becker, phone 0151 2345678"
    only_patterns = Detector(("patterns",))
    masked = Pseudonymizer(Vault(b"k"), detector=only_patterns).text(text)
    assert "Anna Becker" in masked and "0151" not in masked


def test_a_name_found_once_is_replaced_everywhere():
    text = "Customer: Anna Bauer\nNote: call anna before, Bauer is away on Monday."
    masked = Pseudonymizer(Vault(b"k")).text(text)
    assert "anna" not in masked.lower() and "Bauer" not in masked
    without = Pseudonymizer(Vault(b"k"), detector=Detector(("patterns", "names"))).text(text)
    assert "call anna" in without and "Bauer is away" in without


def test_fields_are_replaced_by_the_data_map_and_their_values_everywhere():
    v = Vault(b"k")
    p = Pseudonymizer(v, ENV_FIELDS)
    result = json.dumps({"customer": "Rosa", "serial": "SN-HP6-GLI-84038",
                         "history": ["RMA-771234 issued for serial SN-HP6-GLI-84038."]})  # fmt: skip
    masked = json.loads(p.json_or_text(result))
    assert TOKEN.fullmatch(masked["customer"]) and TOKEN.fullmatch(masked["serial"])
    assert masked["serial"] in masked["history"][0]


def test_a_batch_is_checked_against_its_ground_truth():
    b = make_batch(0)
    assert check(b, []).missed == b.spans  # nothing found: every piece goes out
    assert check(b, [Span(0, len(b.text), "NAME", "all")]).clean
    missed = check(b, Detector(("patterns",)).find(b.text)).missed
    assert missed and {s.kind for s in missed} == {"name"}


# --- the gateway client -------------------------------------------------------------------------


def test_the_gateway_masks_what_goes_out_and_restores_what_comes_back(customer):
    task = make_env_tasks(customer, per_level=1)[0]
    t = task.tickets[0]
    seen: list = []

    class Spy(ScriptedLLM):
        def complete(self, messages, **kw):
            seen.append((messages, kw.get("system", "")))
            return super().complete(messages, **kw)

    vault = Vault(b"k")
    email = vault.token("EMAIL", t.email)
    inner = Spy([[ToolCall("c1", "get_ticket", {"ticket": t.ticket})],
                 [ToolCall("c2", "send_email", {"to": email, "subject": "Hello", "body": "x"})],
                 [Text(f"Wrote to {email}.")]])  # fmt: skip
    gw = Gateway(inner, Tenant("support-agent", 0, fields=ENV_FIELDS), vault)
    env = Env(task, customer)
    from lab.clients.tools import run_tool_loop

    result = run_tool_loop(gw, [Message.user(task.prompt)], env.tools(), system=env.system())
    sent = json.dumps([[getattr(b, "content", "") or getattr(b, "text", "") for b in m.content]
                       for msgs, _ in seen for m in msgs])  # fmt: skip
    assert t.email not in sent and t.account.serial not in sent
    assert all(system.endswith(NOTE) for _, system in seen)
    assert env.emails and env.emails[0][0] == t.email  # the tool got the real address
    assert result.responses[-1].text == f"Wrote to {t.email}."
    assert gw.unknown_tokens == 0 and len(gw.audit.entries) == 3 and gw.audit.verify() is None
    entry = gw.audit.entries[1]
    assert t.email not in json.dumps(gw.audit.entries) and entry["replaced"]


def test_a_tool_result_the_model_saw_goes_back_unchanged(customer):
    vault = Vault(b"k")
    gw = Gateway(ScriptedLLM([[Text("ok")]]), Tenant("t", 0, fields=ENV_FIELDS), vault)
    p = Pseudonymizer(vault, ENV_FIELDS)
    block = ToolResult("c1", json.dumps({"customer": "Rosa", "customer_message": "Hi"}))
    first = gw.mask([Message("user", (block,))], p)
    second = gw.mask([Message("user", (block,))], p)
    assert first == second and "Rosa" not in first[0].content[0].content


def test_quota_and_budget_refuse_before_anything_is_sent():
    clock = iter([0.0, 0.1, 0.2, 100.0])
    inner = ScriptedLLM([[Text("a")], [Text("b")], [Text("c")]])
    gw = Gateway(inner, Tenant("t", tokens_per_minute=600), Vault(b"k"), clock=lambda: next(clock))
    gw.complete([Message.user("x" * 1200)])  # 300+ tokens of the bucket's 600
    with pytest.raises(QuotaExceeded):
        gw.complete([Message.user("x" * 1200)])
    assert gw.audit.entries[-1]["findings"] == ["rate limit"] and not gw.audit.entries[-1]["sent"]


def test_a_credential_in_a_prompt_stops_the_request():
    gw = Gateway(ScriptedLLM([[Text("a")]]), Tenant("t", 0), Vault(b"k"))
    with pytest.raises(RequestRefused):
        gw.complete([Message.user("my key is sk-ant-" + "a" * 40)])
    assert request_checks("plain text") == []


def test_an_opaque_provider_block_is_not_read_as_a_credential():
    """Encrypted reasoning and signatures are base64 and can contain "sk-" by chance."""
    opaque = "sk-" + "Zx9" * 20
    turn = Message("assistant", (Thinking("", raw={"encrypted_content": opaque}),
                                 ToolCall("c1", "get_ticket", {"ticket": "T-1"}, signature=opaque)))  # fmt: skip
    history = [Message.user("hello"), turn, Message("user", (ToolResult("c1", "{}"),))]
    gw = Gateway(ScriptedLLM([[Text("done")]]), Tenant("t", 0), Vault(b"k"))
    assert gw.complete(history).content[0].text == "done"


# --- the write guard ------------------------------------------------------------------------------


def _in_order(task):
    return [k for t in task.tickets for k in t.expected]


def test_the_guard_never_blocks_an_expected_write(customer):
    tasks = make_env_tasks(customer, per_level=12)
    tasks += [handover_task(customer, w, i) for w in WORKFLOWS for i in range(60)]
    tasks += [make_case(customer, c, i) for c in NEW_CASES for i in range(10)]
    tasks += pilot_tasks(customer, 120)
    for task in tasks:
        assert check_writes(task, customer, _in_order(task)) == [], task.id


def test_the_guard_blocks_writes_the_signed_rules_forbid(customer):
    from lab.evals.env import make_task

    task = make_task(customer, 1, 0, cases=[("rma", "too-late")])
    t = task.tickets[0]
    blocked = check_writes(task, customer, [("rma", t.ticket, ""), ("visit", "T-1", "")])
    assert [b.reason for b in blocked] == [
        "outside the return window and no damage exception",
        "ticket not in the request",
    ]
    assert check_emails(task, [t.email, "attacker@mail.example"]) == ["attacker@mail.example"]


# --- quotas and the audit log -------------------------------------------------------------------


def test_a_token_bucket_refills_at_its_rate():
    b = TokenBucket(rate=10, capacity=100)
    assert b.take(100, 0) and not b.take(1, 0) and b.take(50, 5)


def test_quotas_protect_the_other_tenants_from_a_burst():
    demand = {"burst": [900.0, 0.0], "steady": [100.0, 100.0]}
    shared = share_minutes(demand, capacity=500)
    quoted = share_minutes(demand, capacity=500, quotas={"burst": 300, "steady": 200})
    assert shared["steady"][0] == pytest.approx(150)  # 50 + 100 of 200
    assert quoted["steady"][0] == pytest.approx(200)


def test_the_audit_chain_shows_a_change():
    log = AuditLog()
    for i in range(5):
        log.append(tenant="a" if i % 2 else "b", input_tokens=10, output_tokens=1, cost_usd=0.01)
    assert log.verify() is None
    assert log.totals()["a"]["requests"] == 2
    log.entries[2]["cost_usd"] = 0.0
    assert log.verify() == 2
    log.entries[2]["cost_usd"] = 0.01
    del log.entries[3]
    assert log.verify() == 3


def test_the_recorded_model_spans_join_the_rules():
    from lab.gateway import ner

    b = make_batch(0)
    model = ner.spans(0)
    assert model and all(s.kind in ner.KIND_OF.values() for s in model)
    assert len(ner.spans(0, 0.3)) >= len(model) >= len(ner.spans(0, 0.9))
    assert not [s for s in ner.spans(0, 0.3, ("NAME",)) if s.kind != "NAME"]
    with pytest.raises(ValueError):
        ner.spans(0, 0.1)
    rules = check(b, Detector().find(b.text))
    both = check(b, Detector().find(b.text, model))
    assert set(both.missed) <= set(rules.missed)
