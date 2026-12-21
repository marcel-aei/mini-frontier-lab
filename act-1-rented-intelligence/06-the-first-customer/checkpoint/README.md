# Checkpoint 06 · The First Customer

**Goal:** the customer's requirement is a test plan; the signed workflows keep the verifier sound; the act number is measured for small and frontier models on the same tasks; every workflow has a decision that follows the plan; the outcome tables replay from their recordings; the pilot settles every disagreement and the flywheel measures what it found; the report and the deployment follow from the measurements; nothing personal leaves the gateway, its write guard refuses no correct write, its audit logs show a change, and its detectors are measured against the batches' ground truth.

| Check | Measurement | Ground truth |
|---|---|---|
| Plan | 99.9 percent with 95 percent confidence takes 2,995 runs without a failure; the gate's plan meets it in whole batches | the binomial distribution |
| Verifier | on the signed workflows the oracle passes all 64 tasks, the agent that does nothing exactly the tasks without a write, the hedger exactly the tasks where every ticket is to be escalated, for seeds 0 to 4; the oracle passes the handover tasks and the new cases | the workflows and the seeded backend |
| Act number | six models, three small and three frontier, each on the same 64 tasks (two trials on the small models, one on the frontier models), with a paired difference per provider | the verifier |
| Gate | every workflow of every small model decided; a Go only with zero failures in at least 2,995 runs, a No-Go only after a batch with a failure and only then; tasks fresh and in the generator's order | the plan |
| Audit | every kept episode of every store replays to its row; every failed run is kept | the recordings |
| Pilot | 500 tickets per model; every disagreement kept; only cases the rules do not cover sent to the customer; the simulated team wrong on at most 3 percent | the signed rules |
| Flywheel | the new cases measured on the same tasks before and after the rules the pilot forced | the generator |
| Report and deployment | the committed report and the agent's settings equal the generated ones; every workflow starts in shadow; live only where the gate said Go; nodes in the EU; no rights in the cluster, no secret value; a ticket that fails five times reaches a person | the gate results and the manifests |
| Hygiene | every scenario recorded, no keys in cassettes, stores or deployment files | regex scan |
| Gateway | in every request of the suite behind the gateway no name, email address or serial number of a ticket, while the same check finds them without the gateway; every placeholder the models wrote restored | the tickets' values |
| Write guard | no write refused in any recorded episode that passed; some wrong writes refused in failed ones | the verifier's verdicts |
| Audit | every log an intact hash chain with one entry per request and no personal value; a changed entry found | the chain |
| Detectors | the named-entity model's spans recorded for all 3,000 batches at its pinned revision; rules and model together keep every batch the rules keep clean, catch more names, and stay below 2,995 clean batches | the batches' ground truth |

```bash
make checkpoint CHAPTER=06
```

## What is really being checked

The checkpoint does not ask that any workflow gets a Go. Whether a small model reaches 99.9 percent on the customer's work is a measurement, and a No-Go everywhere is a valid result that the report then has to carry. What the checkpoint asks is that the decision follows a plan fixed before the data: a Go cannot appear with fewer runs or with a failure, and a No-Go cannot appear without one or after the gate should have stopped.

The audit is what makes the outcome tables usable. Thousands of episodes are kept as rows, not as recordings; a row is only trustworthy if the recording it came from, where kept, still produces it. The failed runs are always kept, so every failure that decided a gate can be read and replayed.

The pilot check guards the reviewer, not the agent: a disagreement may only be sent to the customer if the rules really say nothing about its case, otherwise the reviewer has to decide it. The team's error rate is bounded because the team is simulated with an assumed rate; with a real team, the same check would show whether the pilot's baseline is plausible.

The gateway check reads every request body as it leaves, not the gateway's own count: a value that slipped through anywhere in a request, a field, a history entry, the system prompt, would be found. The same check on the plain suite shows that it can find them. The guard check is the guard's false refusals on thousands of episodes the verifier passed; what it lets through in the failed ones is a measurement of lesson 06.9, not a requirement.

The deployment check reads the Kubernetes manifests. It cannot prove that the deployment works on a cluster; it proves that the rules the customer signed are in the files: shadow until signed, live only after a Go, nodes in the EU, and an agent that has no rights in the cluster and whose secrets stand in no file. `kubectl apply -k deploy/base --dry-run=server` is the next check, run against a cluster in which `deploy/base/namespace.yaml` was applied first: its API server checks every field and the namespace's security level.

## Reference solution

The checkpoint tests the code in `src/lab/handover` and `src/lab/gateway`, which is the reference solution. In the build session (`stage/06-the-first-customer`) the same code is written step by step; at the end of it the checkpoint turns green.

## With your own API keys

These tasks cost from a few dollars to several tens of dollars and have no automated solution, because the result depends on what the real models return.

1. Record the chapter with the workflow *Record fixtures* (chapter 06), regenerate the report with `15-report-and-deployment.py --write`, and run `make checkpoint CHAPTER=06`. Which workflows get a Go, and what stopped the others?
2. Run the gate of one workflow with a frontier model, capped at the first batch of 250. What did the batch cost, and how does it compare with the small model's failures in the same batch?
3. Change one tool so that it computes the boundary the failures fall on (for example, whether a delivery lies inside the return window), run the gate of that workflow again on fresh tasks (start at index 3,000), and compare the runs until the first failure.
4. Record the suite behind the gateway again with your own keys (workflow *Record fixtures*, chapter 06, `only: gateway`, about 1.5 USD) and compare pass@1 and pass^2 with and without placeholders, paired over tasks, with the result of lesson 06.11.
5. The repository ships no container image of the agent. Write one: a process that takes a ticket from the queue, runs `lab.evals` on it in the mode of its workflow, stores the trace and only then acknowledges the ticket. Apply `deploy/base` to a cluster of your own (a local one needs the label `topology.kubernetes.io/region=eu-north1` on its nodes), publish a ticket, and find its trace in the bucket. Then make the agent reject one ticket and watch it reach the second queue.
