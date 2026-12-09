# GCP and Costs

Act I runs entirely on a laptop and against APIs. GCP arrives with Act II (training) and in chapter 18 (GKE). This page is the checklist before the first GPU starts.

## API costs in Act I

| Action | Cost |
|---|---|
| All lessons and tests in sample mode | 0 USD |
| `make record` for chapter 01 | under 0.05 USD |
| Playing through one chapter live with small models | under 1 USD |

Prices, with date and sources, live in `src/lab/core/cost.py`.

## Before the first GPU

1. **Project and budget:** a dedicated project, budget alerts at 50, 90 and 100 percent (Billing → Budgets & alerts).
2. **Quota:** request GPU quota for L4 in `europe-west4`; for multi-GPU also A100 or H100.
3. **Spot:** training runs on Spot VMs, with checkpoints every 10 minutes (chapter 15 shows why).
4. **Kill switch:** a budget alert via Pub/Sub to a Cloud Function that stops every GPU VM in the project.
5. **Clean up:** every build session on GCP ends with `make platform-down` and a look at the bill.

Concrete commands and Terraform arrive with chapters 10 and 18.
