"""The go/no-go report the customer signs, and the deployment settings that follow from it.

The report is generated from the measurements, never written by hand: if a number changes, the
report changes with it, and the checkpoint fails until the committed copy is regenerated. It
states per workflow what was tested, what was found and who writes from now on, lists the
decisions the customer took, and names the conditions under which the decision is reversed.

``agent_env`` turns the same decisions into the settings of the Kubernetes deployment
(``deploy/`` in the chapter): the agent runs ``live`` only in workflows with a Go, ``assist``
otherwise, and ``shadow`` everywhere until the report is signed.

The money figures are calculations from assumptions (``TICKETS_PER_MONTH``, the minutes a person
spends, the cost of an hour), not measurements; the report says so.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence

from lab.handover.gate import GateResult, Plan, modes
from lab.handover.rules import Decision
from lab.handover.traffic import SHARE, WORKFLOWS

TICKETS_PER_MONTH = 2_200  # assumed: 100 tickets per working day in the three workflows
MINUTES_PERSON = 6.0  # assumed: a person handles a ticket alone
MINUTES_ASSIST = 1.5  # assumed: a person checks and approves the agent's proposal
HOURLY_USD = 45.0  # assumed: cost of an hour of the support team
MONITOR_PER_WEEK = 50  # live tickets per workflow that a person re-checks every week
NEXT_REQUESTS_PER_MONTH = 30_000  # assumed: batches of service requests from installer partners


def monthly(results: Sequence[GateResult], provider: str) -> dict[str, float]:
    """Cost per month in USD by mode, a calculation from the measured cost per run."""
    mode = modes(results, provider)
    per_run = {r.workflow: r.cost_per_run for r in results if r.provider == provider}
    out = {"model": 0.0, "people": 0.0}
    for w in WORKFLOWS:
        n = TICKETS_PER_MONTH * SHARE[w]
        out["model"] += n * per_run.get(w, 0.0)
        minutes = 0.0 if mode.get(w) == "live" else MINUTES_ASSIST
        out["people"] += n * minutes / 60 * HOURLY_USD
    out["before"] = TICKETS_PER_MONTH * MINUTES_PERSON / 60 * HOURLY_USD
    return out


def _gate_line(r: GateResult) -> str:
    fails = f"{r.failures} of {r.runs:,}"
    bound = f"shown: below {r.bound:.3%}" if r.decision == "go" else "not shown"
    word = {"go": "**Go**", "no-go": "**No-Go**", "open": "open"}[r.decision]
    return (
        f"| {r.workflow} | {r.runs:,} | {fails} | {bound} | {word} | "
        f"{'live' if r.decision == 'go' else 'assist'} | {r.cost_usd:.2f} |"
    )


def next_question(
    small: Mapping[str, float], frontier: Mapping[str, float], masked: str = ""
) -> list[str]:
    """The customer's next question, with the API cost at its volume as a calculation.

    ``small`` maps each small model handed over above, ``frontier`` each frontier model, to its
    measured cost per task of the suite, whose tasks hold one to ten tickets like the installers'
    batches. The condition that decides is the place, not the price: the table only bounds it.
    ``masked`` is the measured share of installer batches a gateway lets through without a leak.
    """
    rows = [
        f"| {m} | {kind} | {c:.4f} | {c * NEXT_REQUESTS_PER_MONTH:,.0f} |"
        for kind, costs in (("small", small), ("frontier", frontier))
        for m, c in costs.items()
    ]
    monthly_small = [c * NEXT_REQUESTS_PER_MONTH for c in small.values()] or [0.0]
    return [
        "## The next question (calculation)",
        "",
        "With the workflows above live, the customer wants the agent on the batches of service "
        "requests from its installer partners: long requests with several tickets each, assumed "
        f"{NEXT_REQUESTS_PER_MONTH:,} a month. They carry the names and addresses of end "
        "customers, which the customer's data protection agreement allows to be processed only on "
        "systems it controls in the EU. That condition rules out this deployment, whatever the "
        "model: the agent runs in an EU region, but every request goes to the model provider's "
        "API. "
        + (
            f"A gateway that replaces the personal data by tokens does not meet it either: in the "
            f"installers' free text, with rules and a local named-entity model, {masked} of the "
            "generated batches came through without a leak, and pseudonymized data stay personal data for the customer that holds the key. "
            if masked
            else ""
        )
        + "The price does not decide it. At the measured cost per suite task the batches "
        "would cost:",
        "",
        "| Model | Kind | USD per request | USD per month |",
        "|---|---|---|---|",
        *rows,
        "",
        "The small models handed over above, which the deployment runs on every ticket of a "
        f"split request, would cost {min(monthly_small):,.0f} to {max(monthly_small):,.0f} USD a "
        "month. The frontier models, which were ahead only on the long requests of the suite, "
        "are the upper bound if the batches needed one. A model of a few billion parameters, "
        "post-trained by the lab on the customer's environment and served on "
        "hardware in the EU, meets the condition if it reaches the reliability shown above; the "
        "table is the API cost it replaces. This question is not part of the signature below.",
        "",
    ]


def report(
    provider: str,
    model: str,
    results: Sequence[GateResult],
    decisions: Sequence[Decision],
    suite_line: str,
    plan: Plan | None = None,
    open_points: Sequence[str] = (),
    next_costs: tuple[Mapping[str, float], Mapping[str, float]] | None = None,
    controls: Sequence[str] = (),
    masked: str = "",
) -> str:
    """The go/no-go report for ``model`` as Markdown."""
    plan = plan or Plan()
    mine = [r for r in results if r.provider == provider]
    money = monthly(results, provider)
    live = [r.workflow for r in mine if r.decision == "go"]
    lines = [
        f"# Go/No-Go Report · Support Workflows · {model}",
        "",
        f"**Requirement:** at least {plan.target:.1%} of the tickets of each workflow handled "
        f"as the signed workflows demand, shown with {plan.confidence:.0%} confidence. "
        f"**Plan:** fresh single tickets drawn from the customer's mix as the lab assumes it, one "
        f"run each, batches of {plan.batch}; Go after {plan.runs:,} runs without a failure, "
        f"No-Go at the first batch with a failure. The bound is the exact one-sided "
        f"{plan.confidence:.0%} upper bound of the failure rate; it holds for tickets in the "
        f"assumed mix, which the pilot checks and the next test re-estimates.",
        "",
        "## Decision per workflow",
        "",
        "| Workflow | Runs | Failures | Requirement | Decision | Who writes | Test cost (USD) |",
        "|---|---|---|---|---|---|---|",
        *[_gate_line(r) for r in mine],
        "",
        f"The agent writes alone in: {', '.join(live) if live else 'no workflow'}. In every other "
        f"workflow a person approves each of its proposals before anything is written (D4). "
        f"Requests with several tickets are split into tickets; any other workflow goes to a "
        f"person.",
        "",
        "## The suite",
        "",
        suite_line,
        "",
        "## Decisions of the customer",
        "",
        *[f"- **{d.id}.** {d.question} {d.answer}" for d in decisions],
        "",
        *(
            ["## Open before the next test", "", *[f"- {p}" for p in open_points], ""]
            if open_points
            else []
        ),
        *(
            ["## Data protection and run-time controls", "", *[f"- {c}" for c in controls], ""]
            if controls
            else []
        ),
        "## Cost per month (calculation)",
        "",
        f"Assumptions: {TICKETS_PER_MONTH:,} tickets per month, {MINUTES_PERSON:g} minutes for a "
        f"person alone, {MINUTES_ASSIST:g} minutes to check a proposal, {HOURLY_USD:g} USD per "
        f"hour. Model cost from the measured cost per run of the test.",
        "",
        "| | USD per month |",
        "|---|---|",
        f"| Support team today | {money['before']:,.0f} |",
        f"| Model calls | {money['model']:,.2f} |",
        f"| People checking proposals | {money['people']:,.0f} |",
        "",
        "## Conditions",
        "",
        f"- Every week a person re-checks {MONITOR_PER_WEEK} live tickets per workflow. One wrong "
        "write in a live workflow sets it back to assist until a new test passes.",
        "- Any change of model, prompt, tools or rules needs a new test on fresh tasks before it "
        "goes live; the results above belong to this configuration only.",
        "- Every failure, in the test, the pilot or production, becomes tasks of the suite.",
        "",
        *(next_question(*next_costs, masked=masked) if next_costs else []),
        "Signed for the customer: ______________________  Signed for the lab: ______________________",
        "",
    ]
    return "\n".join(lines)


def agent_env(results: Sequence[GateResult], provider: str, model: str, signed: bool) -> str:
    """The agent's settings in the deployment, one ``NAME=value`` per line as Kustomize reads
    them into a ConfigMap: shadow until the report is signed."""
    mode = modes(results, provider)
    workflows = {w: (mode.get(w, "assist") if signed else "shadow") for w in WORKFLOWS}
    lines = [
        "# generated by lessons/15-report-and-deployment.py --write; do not edit",
        f"MODEL_PROVIDER={provider}",
        f"MODEL={model}",
        f"WORKFLOW_MODES={json.dumps(workflows)}",
    ]
    return "\n".join(lines) + "\n"


def read_env(text: str) -> dict[str, str]:
    """The settings of an ``agent.env`` by name, as the agent finds them in its environment."""
    lines = [line for line in text.splitlines() if line and not line.startswith("#")]
    return dict(line.split("=", 1) for line in lines)
