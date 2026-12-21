"""Checkpoint chapter 06: The First Customer.

Goal 1: The requirement is a test plan: 99.9 percent with 95 percent confidence takes 2,995 runs
        without a failure, and the gate's plan meets that in whole batches.
Goal 2: The signed workflows keep the verifier sound: on five customers the oracle passes every
        task of the suite, the agent that does nothing exactly the tasks without a write, the
        hedger only the tasks where every ticket is to be escalated; the oracle also passes the
        handover tasks and the pilot's new cases.
Goal 3: The act number is measured: six models, small and frontier, on the same 64 tasks with two
        trials, with pass@1, pass^2 and the paired difference per provider.
Goal 4: Every workflow of every small model has a decision that follows the plan: a Go only after
        2,995 runs or more without a failure, a No-Go only with a failure, each on fresh tasks.
Goal 5: The outcome tables follow from their recordings: every kept episode replays to its row,
        every failed run of the gate is kept, and every disagreement of the pilot is kept.
Goal 6: The pilot and the flywheel are complete: 500 tickets per model, every disagreement
        settled or sent to the customer, the new cases measured on the same tasks before and
        after the rules they forced.
Goal 7: The report and the deployment follow from the measurements: the committed files equal
        the generated ones, every workflow starts in shadow, live only after a Go, the data stays
        in the EU, the agent has no rights in the cluster, and no secret value is in a file.
Goal 8: Every scenario was recorded, and no file holds a key.
Goal 9: Nothing personal leaves the gateway: in every request of the suite behind the gateway, no
        name, email address or serial number of a ticket; the same check finds them in the
        requests sent without the gateway, and every placeholder the models wrote comes back.
Goal 10: The write guard refuses no write of any recorded episode that passed, and refuses only
        writes that break an invariant the customer signed.
Goal 11: The audit logs are intact chains without personal data, and a change shows.
Goal 12: The detectors are measured against the batches' ground truth: the named-entity model's
recording covers all batches at its pinned revision, and rules and model together leave clean
every batch the rules leave clean, catch more names, and still stay below 2,995 clean batches.

Run: ``make checkpoint CHAPTER=06``
"""

import json
import re

import pytest
import yaml

from lab.core.config import FIXTURES_DIR
from lab.customer import make_customer
from lab.evals import examples as ex05
from lab.evals.env import Env, make_env_tasks
from lab.evals.policies import play
from lab.evals.stats import paired_bootstrap
from lab.gateway import examples as gx
from lab.gateway import ner
from lab.handover import examples as ex
from lab.handover.gate import Plan
from lab.handover.pilot import tally
from lab.handover.report import read_env
from lab.handover.requirement import runs_needed, upper_bound
from lab.handover.rules import rules
from lab.handover.traffic import NEW_CASES, UNDECIDED, handover_task, make_case

pytestmark = pytest.mark.checkpoint

SEEDS = range(5)
MAX_TEAM_ERROR = 0.03  # the simulated team errs on about 1 percent of the pilot's tickets
DEPLOY = ex.CHAPTER_DIR / "deploy"


def test_the_requirement_is_a_test_plan():
    assert runs_needed(0.999) == 2995
    assert upper_bound(0, 2995) <= 0.001 < upper_bound(0, 2994)
    plan = Plan()
    assert plan.runs >= 2995 and plan.runs % plan.batch == 0


@pytest.mark.parametrize("seed", SEEDS)
def test_the_signed_workflows_keep_the_verifier_sound(seed):
    customer = make_customer(seed)
    signed = rules(customer, "signed")
    for task in make_env_tasks(customer):
        assert play(Env(task, customer, rules=signed), "oracle").env.verdict().passed, task.id
        nothing = play(Env(task, customer, rules=signed), "nothing").env.verdict().passed
        assert nothing == (not task.expected), task.id
        hedger = play(Env(task, customer, rules=signed), "hedger").env.verdict().passed
        assert hedger == all(("escalation", t.ticket, "") in t.expected for t in task.tickets)
    v2 = rules(customer, "v2")
    for i in range(20):
        for w in ex.WORKFLOWS:
            task = handover_task(customer, w, i)
            assert play(Env(task, customer, rules=signed), "oracle").env.verdict().passed
        for case in NEW_CASES:
            task = make_case(customer, case, i)
            assert play(Env(task, customer, rules=v2), "oracle").env.verdict().passed


def test_the_act_number_is_measured_for_six_models():
    ids = {t.id for t in ex05.tasks()}
    assert len(ex.MODELS) == 6 and {s for _, _, s in ex.MODELS} == {"small", "frontier"}
    for _, model, size in ex.MODELS:
        runs = ex.suite_runs(model)
        assert len(runs) == len(ids) * ex.TRIALS[size]
        assert set(ex.trials(runs)) == ids
    for p in ex.PROVIDERS:
        small, big = ex.trials(ex.suite_runs(ex.SMALL[p])), ex.trials(ex.suite_runs(ex.FRONTIER[p]))
        d, lo, hi = paired_bootstrap(big, small)
        assert lo <= d <= hi


def test_every_workflow_has_a_decision_that_follows_the_plan():
    plan = Plan()
    results = ex.gate_results()
    assert len(results) == len(ex.PROVIDERS) * len(ex.WORKFLOWS)
    for r in results:
        rows = ex.gate_rows(r.provider, r.workflow)
        assert r.decision in ("go", "no-go"), (r.provider, r.workflow)
        assert [row["task"] for row in rows] == [
            f"gate-{r.workflow}-{i:04d}" for i in range(len(rows))
        ]  # fresh tasks, in the order of the generator
        if r.decision == "go":
            assert r.failures == 0 and r.runs >= runs_needed(0.999) and r.bound <= 0.001
        else:
            assert r.failures >= 1 and r.runs % plan.batch == 0
            assert all(row["passed"] for row in rows[: r.runs - plan.batch])  # stopped at once


@pytest.mark.parametrize("name", ex.stores())
def test_the_outcome_table_follows_from_its_recordings(name):
    store = ex.load(name)
    failed = {r["task"] for r in store.outcomes if not r["passed"]}
    assert failed <= set(store.episodes), "every failed run is kept"
    assert ex.audit_store(name) == []


@pytest.mark.parametrize("provider", ex.PROVIDERS)
def test_the_pilot_settles_every_disagreement(provider):
    week = ex.pilot_week()
    rows = ex.pilot_rows(provider)
    assert [r["task"] for r in rows] == [t.id for t in week]
    comparisons = ex.comparisons(provider)
    kept = set(ex.load(f"pilot-{provider}").episodes)
    for c in comparisons:
        if c.verdict != "agree":
            assert c.task in kept
        if c.verdict == "not covered":
            assert c.case in UNDECIDED
    counts = tally(comparisons)
    assert sum(counts.values()) == len(week)
    team = counts["team wrong"] + counts["both wrong"]
    assert team <= MAX_TEAM_ERROR * len(week)


@pytest.mark.parametrize("provider", ex.PROVIDERS)
def test_the_flywheel_measures_the_new_cases_before_and_after(provider):
    before = [r["task"] for r in ex.flywheel_rows("signed", provider)]
    after = [r["task"] for r in ex.flywheel_rows("v2", provider)]
    assert before == after == [t.id for t in ex.flywheel_tasks()]
    assert len(before) == len(NEW_CASES) * ex.FLYWHEEL_TASKS


def test_the_report_and_the_deployment_follow_from_the_measurements():
    for path, text in ex.deployment_files().items():
        assert path.read_text(encoding="utf-8") == text, (
            f"{path.name} is out of date: run 15-report-and-deployment.py --write"
        )
    live = read_env((DEPLOY / "handover" / "agent.env").read_text())
    go = {
        r.workflow
        for r in ex.gate_results()
        if r.provider == live["MODEL_PROVIDER"] and r.decision == "go"
    }
    assert {w for w, m in json.loads(live["WORKFLOW_MODES"]).items() if m == "live"} == go
    shadow = read_env((DEPLOY / "base" / "agent.env").read_text())
    assert set(json.loads(shadow["WORKFLOW_MODES"]).values()) == {"shadow"}


def manifests() -> list[dict]:
    files = [p for p in sorted(DEPLOY.rglob("*.yaml")) if p.name != "kustomization.yaml"]
    return [doc for p in files for doc in yaml.safe_load_all(p.read_text(encoding="utf-8"))]


def test_the_manifests_keep_the_rules():
    docs = manifests()
    # no rights in the cluster, and no secret value in a file
    kinds = {d["kind"] for d in docs}
    assert not kinds & {"Role", "ClusterRole", "RoleBinding", "ClusterRoleBinding", "Secret"}
    for path in DEPLOY.rglob("kustomization.yaml"):
        assert "secretGenerator" not in yaml.safe_load(path.read_text(encoding="utf-8"))
    workloads = {
        d["metadata"]["name"]: d["spec"]["template"]["spec"]
        for d in docs
        if d["kind"] in ("Deployment", "StatefulSet")
    }
    assert set(workloads) == {"support-agent", "ticket-queue"}
    for pod in workloads.values():
        # the data stay in the EU: a pod starts on no other node
        node = pod["affinity"]["nodeAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
        for term in node["nodeSelectorTerms"]:
            (rule,) = term["matchExpressions"]
            assert rule["key"] == "topology.kubernetes.io/region"
            assert rule["operator"] == "In" and all(r.startswith("eu-") for r in rule["values"])
        assert pod["automountServiceAccountToken"] is False
        assert pod["securityContext"]["runAsNonRoot"] is True
        for container in pod["containers"]:
            security = container["securityContext"]
            assert security["allowPrivilegeEscalation"] is False
            assert security["capabilities"] == {"drop": ["ALL"]}
            for var in container["env"]:
                if re.search("KEY|PASS|USER", var["name"]):
                    assert "secretKeyRef" in var["valueFrom"], var["name"]
    # everything not listed is refused, and nobody opens a connection to the agent
    rules = {d["metadata"]["name"]: d["spec"] for d in docs if d["kind"] == "NetworkPolicy"}
    closed = rules["refuse-everything-else"]
    assert closed == {"podSelector": {}, "policyTypes": ["Ingress", "Egress"]}
    assert "ingress" not in rules["support-agent"]


def test_a_ticket_that_keeps_failing_reaches_a_person():
    text = (DEPLOY / "base" / "definitions.json").read_text(encoding="utf-8")
    queues = {q["name"]: q for q in json.loads(text)["queues"]}
    tickets = queues["support-tickets"]["arguments"]
    assert tickets["x-queue-type"] == "quorum" and tickets["x-delivery-limit"] == 4
    assert tickets["x-dead-letter-routing-key"] in queues


def test_every_scenario_was_recorded():
    names = {p.stem for p in (FIXTURES_DIR / "06").glob("*.json")}
    assert set(ex.cassettes()) | set(ex.stores()) <= names
    assert {f"gateway-suite-{m}" for m in gx.SMALL.values()} <= names
    assert ner.NER_FILE.stem in names


def test_no_file_contains_a_secret():
    pattern = re.compile(r"(sk-[A-Za-z0-9]{10,}|AIza[0-9A-Za-z_-]{20,}|x-api-key)")
    hits = [
        path.name
        for path in [*(FIXTURES_DIR / "06").glob("*.json"), *DEPLOY.rglob("*.*")]
        if pattern.search(path.read_text("utf-8"))
    ]
    assert hits == []


@pytest.mark.parametrize("model", list(gx.SMALL.values()))
def test_nothing_personal_leaves_the_gateway(model):
    run = gx.gateway_runs(model)
    assert len(run.runs) == len(ex05.tasks()) * ex.TRIALS["small"]
    assert run.egress.bodies > len(run.runs) and run.egress.leaks == []
    assert run.gateway.unknown_tokens == 0
    provider = next(p for p, m in gx.SMALL.items() if m == model)
    plain = ex.suite_client(provider, model)
    egress = gx.Egress(plain.transport, gx.truth(ex05.tasks()))
    plain.transport = egress
    for task in ex05.tasks()[:4]:
        ex.run(plain, task)
    assert egress.leaks, "without the gateway the same check finds the values"


def test_the_write_guard_refuses_only_what_the_rules_forbid():
    rows = gx.guard_rows()
    assert len(rows) > 10_000
    assert not [r for r in rows if r.passed and r.blocked]
    assert any(r.blocked for r in rows if not r.passed)


def test_the_audit_logs_are_intact_and_free_of_personal_data():
    import json

    values = gx.truth(ex05.tasks())
    for model in gx.SMALL.values():
        log = gx.gateway_runs(model).gateway.audit
        assert log.verify() is None and len(log.entries) == gx.gateway_runs(model).egress.bodies
        text = json.dumps(log.entries)
        assert not [
            v for v in values if re.search(rf"(?<![\\w.@-]){re.escape(v)}(?![\\w@-])", text)
        ]
        changed = dict(log.entries[3])
        log.entries[3]["cost_usd"] = 1.0
        assert log.verify() == 3
        log.entries[3] = changed


def test_the_detectors_are_measured_against_the_ground_truth():
    meta = ner.recording()["meta"]
    assert meta["revision"] == ner.REVISION and meta["labels"] == list(ner.LABELS)
    assert len(ner.recording()["batches"]) == gx.BATCHES
    rules, both = gx.ner_results("rules"), gx.ner_results("rules + model")
    assert all(b.clean for r, b in zip(rules, both, strict=True) if r.clean)
    assert gx.recall_by_kind(both)["name"][0] > gx.recall_by_kind(rules)["name"][0]
    assert sum(r.clean for r in rules) < sum(r.clean for r in both) < 2995
