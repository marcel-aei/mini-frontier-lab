# GCP and Costs

Act I runs on a laptop and against APIs; the deployment of chapter 06 is a Terraform module for Cloud Run that you apply only with a GCP project of your own. GPUs arrive with Act II (training), GKE with chapter 13. This page is the checklist before the first GPU starts.

## API costs in Act I

| Action | Cost |
|---|---|
| All lessons and tests in sample mode | 0 USD |
| `make record` for chapter 01 | under 0.05 USD |
| `make record` for chapters 02 to 05 | under 5 USD per chapter |
| `make record` for chapter 06 | about 25 to 60 USD, with a smoke run under 1 USD first; the recorded cassettes of this repository cost 42.70 USD |

The requests per chapter and the safeguards of chapter 06 are listed in [api-keys.md](api-keys.md).

Prices, with date and sources, live in `src/lab/core/cost.py`.

## Before the first GPU

1. **Project and budget:** a dedicated project, budget alerts at 50, 90 and 100 percent (Billing → Budgets & alerts).
2. **Quota:** request GPU quota for L4 in `europe-west4`; for multi-GPU also A100 or H100.
3. **Spot:** training runs on Spot VMs, with checkpoints every 10 minutes (chapter 11 shows why).
4. **Kill switch:** a budget alert via Pub/Sub to a Cloud Function that stops every GPU VM in the project.
5. **Clean up:** every build session on GCP ends with `make platform-down` and a look at the bill.

## GPU costs in Act II

A calculation from the plan, not a measurement; check the prices in `src/lab/core/cost.py` before the first run.

| Chapter | What is trained | Hardware | Cost |
|---|---|---|---|
| 07 | GPT with 0.9 M parameters on the documents of the synthetic generator, and 0.2 M on modular addition (measured: the recorded runs took about three and a half hours on four CPU cores) | CPU | none |
| 08 | BPE tokenizer, data pipeline and four GPTs of 3.3 M parameters at different shares of domain text (measured: the recorded runs took about 40 minutes on four CPU cores, one run per core) | CPU | none |
| 09 | Data preparation on a CPU machine and a smoke test on one L4; an IsoFLOP sweep of 15 models (five depths at three budgets, one model per GPU); one main run at nanochat's size, about 0.5 B | a CPU Spot machine, one L4 Spot, then 8×H100 Spot for at most 0.75 and 2.5 hours | under 1 USD each for preparation and smoke test, sweep at most 51 USD, main run at most 169 USD (time limits times the Spot price in europe-west4) |
| 10 | Own model: SFT and GRPO on verifiable tasks. Qwen3.5 2B or 4B: LoRA-SFT and GRPO on the customer environment | one A100 or H100 for a few hours | 30 to 100 USD plus API for traces |

Together roughly 150 to 300 USD of GPU cost for Act II. Concrete commands arrive with chapter 09, the Terraform for the GPU platform with chapter 13. GPU runs go through an interface that lets the provider change: [gpu-providers.md](gpu-providers.md).
