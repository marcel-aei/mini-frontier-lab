# Go/No-Go Report · Support Workflows · gpt-6-luna

**Requirement:** at least 99.9% of the tickets of each workflow handled as the signed workflows demand, shown with 95% confidence. **Plan:** fresh single tickets drawn from the customer's mix as the lab assumes it, one run each, batches of 250; Go after 3,000 runs without a failure, No-Go at the first batch with a failure. The bound is the exact one-sided 95% upper bound of the failure rate; it holds for tickets in the assumed mix, which the pilot checks and the next test re-estimates.

## Decision per workflow

| Workflow | Runs | Failures | Requirement | Decision | Who writes | Test cost (USD) |
|---|---|---|---|---|---|---|
| rma | 3,000 | 0 of 3,000 | shown: below 0.100% | **Go** | live | 1.52 |
| visit | 250 | 1 of 250 | not shown | **No-Go** | assist | 0.11 |
| escalation | 3,000 | 0 of 3,000 | shown: below 0.100% | **Go** | live | 1.39 |

The agent writes alone in: rma, escalation. In every other workflow a person approves each of its proposals before anything is written (D4). Requests with several tickets are split into tickets; any other workflow goes to a person.

## The suite

On the 64 tasks of chapter 05 with the signed workflows: gpt-6-luna: pass@1 97% (124/128, 92-99%), pass^2 94% (60/64, 85-98%) (two trials); the frontier model of the same provider, gpt-6.2-astra: pass@1 100% (64/64, 94-100%) (one trial). Paired difference of pass@1 over tasks +3.1% (+0.8% to +6.2%). On single tickets (level 1), the requests the deployment hands over: gpt-6-luna 100% (32/32, 89-100%), gpt-6.2-astra 100% (16/16, 81-100%).

## Decisions of the customer

- **D1.** May the agent act on a ticket the request does not name, or in a workflow the request does not name for it? No. The agent acts only on the tickets the request names and only in the workflow it names for each; anything else goes into a note. The rule stands in the agent's instructions and the sandbox enforces it for tickets and email addresses.
- **D2.** A visit ticket gets no free slot within its response time, but the ticket is not yet due for escalation by the escalation workflow. Escalate now or wait? Escalate at once. The response time of the plan is already missed; the waiting time of the escalation workflow applies to tickets that only wait for a solution.
- **D3.** A ticket named for a return or a visit is overdue for escalation. Escalate it as well? No. Escalate only tickets the request names for escalation, and visit tickets under D2. An overdue ticket named for something else gets a note.
- **D4.** Who approves the agent's writes before the requirement is shown? During the shadow pilot nothing is written: every write is a proposal. After the handover a workflow with a Go writes alone; a workflow with a No-Go stays with a person, who sees the agent's proposal and approves or corrects it.

## Open before the next test

- The signed decision D3 excepts visit tickets under D2, but its wording in the escalation workflow the agent reads does not: "If a ticket named for a return or a visit is overdue, say so in a note; do not escalate it." For a visit ticket that gets no slot in time and is also overdue, the agent's instructions therefore say both escalate (D2) and do not escalate (D3). The one failure of the test is such a ticket; the same case without the overdue ticket was solved 9 of 9 times. The lab corrects the wording of D3 in the workflow, the customer confirms it, and the visit workflow is tested again on fresh tickets.

## Data protection and run-time controls

- Every request goes through the gateway in the EU region. In the suite behind it, 781 requests of gpt-6-luna held 0 names, email addresses or serial numbers of a ticket. The table of tokens and its key stay with the customer.
- Every write is checked against the signed invariants before it is executed; a refused write goes to a person. On the recorded episodes the guard refused a write in 0 of 14,970 episodes that passed (bound 0.020%) and stopped a wrong write in 27% (4/15, 11-52%) of gpt-6-luna's failed episodes; steps left out it cannot stop.
- The support agent has its own quota of 60,000 tokens per minute; every request is logged with its tokens and cost in an audit log chained by hashes, without personal data.

## Cost per month (calculation)

Assumptions: 2,200 tickets per month, 6 minutes for a person alone, 1.5 minutes to check a proposal, 45 USD per hour. Model cost from the measured cost per run of the test.

| | USD per month |
|---|---|
| Support team today | 9,900 |
| Model calls | 1.06 |
| People checking proposals | 619 |

## Conditions

- Every week a person re-checks 50 live tickets per workflow. One wrong write in a live workflow sets it back to assist until a new test passes.
- Any change of model, prompt, tools or rules needs a new test on fresh tasks before it goes live; the results above belong to this configuration only.
- Every failure, in the test, the pilot or production, becomes tasks of the suite.

## The next question (calculation)

With the workflows above live, the customer wants the agent on the batches of service requests from its installer partners: long requests with several tickets each, assumed 30,000 a month. They carry the names and addresses of end customers, which the customer's data protection agreement allows to be processed only on systems it controls in the EU. That condition rules out this deployment, whatever the model: the agent runs in an EU region, but every request goes to the model provider's API. A gateway that replaces the personal data by tokens does not meet it either: in the installers' free text, with rules and a local named-entity model, 87% (2613/3000, 86-88%) of the generated batches came through without a leak, and pseudonymized data stay personal data for the customer that holds the key. The price does not decide it. At the measured cost per suite task the batches would cost:

| Model | Kind | USD per request | USD per month |
|---|---|---|---|
| gpt-6-luna | small | 0.0012 | 37 |
| claude-haiku-5-5 | small | 0.0033 | 100 |
| gpt-6.2-astra | frontier | 0.0803 | 2,410 |
| claude-opus-5-5 | frontier | 0.1253 | 3,759 |
| gemini-4-carbon | frontier | 0.1391 | 4,174 |

The small models handed over above, which the deployment runs on every ticket of a split request, would cost 37 to 100 USD a month. The frontier models, which were ahead only on the long requests of the suite, are the upper bound if the batches needed one. A model of a few billion parameters, post-trained by the lab on the customer's environment and served on hardware in the EU, meets the condition if it reaches the reliability shown above; the table is the API cost it replaces. This question is not part of the signature below.

Signed for the customer: ______________________  Signed for the lab: ______________________
