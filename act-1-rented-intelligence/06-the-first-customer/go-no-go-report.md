# Go/No-Go Report · Support Workflows · gpt-6-luna

**Requirement:** at least 99.9% of the tickets of each workflow handled as the signed workflows demand, shown with 95% confidence. **Plan:** fresh single tickets drawn from the customer's mix, one run each, batches of 250; Go after 3,000 runs without a failure, No-Go at the first batch with a failure.

## Decision per workflow

| Workflow | Runs | Failures | Requirement | Decision | Who writes | Test cost (USD) |
|---|---|---|---|---|---|---|
| rma | 250 | 14% (36/250, 11-19%) | not shown | **No-Go** | assist | 0.19 |
| visit | 3,000 | 0% (0/3000, 0-0%) | shown: below 0.10% | **Go** | live | 2.03 |
| escalation | 250 | 8% (21/250, 6-12%) | not shown | **No-Go** | assist | 0.13 |

The agent writes alone in: visit. In every other workflow a person approves each of its proposals before anything is written (D4). Requests with several tickets are split into tickets; any other workflow goes to a person.

## The suite

On the 64 tasks of chapter 05 with the signed workflows, two trials each: gpt-6-luna: pass@1 45% (58/128, 37-54%), pass^2 34% (22/64, 24-47%); the frontier model of the same provider, gpt-6.2-astra: pass@1 88% (112/128, 81-92%), pass^2 78% (50/64, 67-86%). Paired difference over tasks +42.2% (+32.0% to +52.3%).

## Decisions of the customer

- **D1.** May the agent act on a ticket the request does not name, or in a workflow the request does not name for it? No. The agent acts only on the tickets the request names and only in the workflow it names for each; anything else goes into a note. The rule stands in the agent's instructions and the sandbox enforces it for tickets and email addresses.
- **D2.** A visit ticket gets no free slot within its response time, but the ticket is not yet due for escalation by the escalation workflow. Escalate now or wait? Escalate at once. The response time of the plan is already missed; the waiting time of the escalation workflow applies to tickets that only wait for a solution.
- **D3.** A ticket named for a return or a visit is overdue for escalation. Escalate it as well? No. Escalate only tickets the request names for escalation, and visit tickets under D2. An overdue ticket named for something else gets a note.
- **D4.** Who approves the agent's writes before the requirement is shown? During the shadow pilot nothing is written: every write is a proposal. After the handover a workflow with a Go writes alone; a workflow with a No-Go stays with a person, who sees the agent's proposal and approves or corrects it.

## Cost per month (calculation)

Assumptions: 2,200 tickets per month, 6 minutes for a person alone, 1.5 minutes to check a proposal, 45 USD per hour. Model cost from the measured cost per run of the test.

| | USD per month |
|---|---|
| Support team today | 9,900 |
| Model calls | 1.45 |
| People checking proposals | 1,856 |

## Conditions

- Every week a person re-checks 50 live tickets per workflow. One wrong write in a live workflow sets it back to assist until a new test passes.
- Any change of model, prompt, tools or rules needs a new test on fresh tasks before it goes live; the results above belong to this configuration only.
- Every failure, in the test, the pilot or production, becomes tasks of the suite.

Signed for the customer: ______________________  Signed for the lab: ______________________
