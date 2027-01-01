# Costs

Act I runs on a laptop and against APIs; the deployment of chapter 06 is a set of Kubernetes manifests that you apply only to a cluster of your own. GPUs arrive with Act II (training), a rented cluster with chapter 15. This page is the checklist before the first GPU starts.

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

1. **Account and quota:** a project at Nebius in eu-north1 with a quota for H100 GPUs, as [gpu-providers.md](gpu-providers.md) describes step by step.
2. **Money:** Nebius draws on a prepaid balance or a card, and the course sets no spending limit there. The limit is per run: `max_usd` ends the training loop, the deadline ends the machine, and the workflow *GPU watchdog* deletes every half hour what is past its deadline. Look at the balance after the first runs.
3. **Checkpoints:** training runs save every ten minutes, so a machine that disappears loses at most that much (chapter 12 calculates the interval).
4. **Clean up:** after the last run of a day, start *Train on GPU* with `stop` and check in the console that no machine and no disk is left. The bucket stays; at the size of the token shards and results it costs a few dollars a month at most.

## GPU costs in Act II

A calculation from the plan, with the measured hours where a run has been made; check the prices in `src/lab/core/cost.py` before the first run.

| Chapter | What is trained | Hardware | Cost |
|---|---|---|---|
| 07 | GPT with 0.9 M parameters on the documents of the synthetic generator, and 0.2 M on modular addition (measured: the recorded runs took about three and a half hours on four CPU cores) | CPU | none |
| 08 | BPE tokenizer, data pipeline and four GPTs of 3.3 M parameters at different shares of domain text (measured: the recorded runs took about 40 minutes on four CPU cores, one run per core) | CPU | none |
| 09 | Data preparation on a CPU machine and a smoke test on one H100; an IsoFLOP sweep of 15 models (five depths at three budgets, one model per GPU); one main run at nanochat's size, about 0.5 B (measured: the main run took 1.59 hours on eight H100 at Nebius, about 57 USD; lesson 09.18) | an eight-core CPU machine, one H100, then 8×H100 for at most 0.75 and 2.5 hours | preparation under 1 USD, smoke test at most 7, sweep at most 27, main run at most 90 USD (time limits times the on-demand price, without the 15 minutes each machine may take for its upload) |
| 10 | The customer's model: Qwen3.5-2B, LoRA SFT and GRPO on the customer environment, and three evaluations (measured: SFT 0.5 hours, GRPO 4.9 hours, evaluations 23 hours) | one H100 at Nebius | about 128 USD of machine time (calculation from the recorded seconds), plus about 1.30 USD of API for the teachers' episodes |
| 11 | DPO, refusal and its direction on chapter 10's model, and one evaluation with every tool call kept (measured: 6.7 hours over four runs) | one H100 at Nebius | about 30 USD (calculation) |

Together about 280 USD of GPU cost for Act II if chapter 09's plans use their whole time limits (calculation); every GPU run of chapters 10 and 11, with its arguments, order and cost, is listed in [reproducing.md](reproducing.md). GPU runs go through an interface that lets the provider change: [gpu-providers.md](gpu-providers.md).

## GPU costs in Act III

| Chapter | What is measured | Hardware | Cost |
|---|---|---|---|
| 12 | Rooflines, kernels, step profiles and memory; collectives and sharded training (measured: 0.66 hours over four runs, 0.09 hours on eight GPUs) | one H100, and once 8×H100, at Nebius | about 6 USD (calculation) |
| 13 | The serving engine under load and the steps of the customer's model (measured: 3.9 hours over four runs) | one preemptible H100 at Nebius | at most 17.40 USD (calculation at the on-demand price) |
| 14 | Formats, drafts and loads in the production engine, and four evaluations (measured: 3.9 hours over four runs) | one H100 and one L40S at Nebius | about 14 USD for the parts that are kept (calculation) |
| 15 | Cold starts, nights, loads, routing, a rollout, two drills and a morning peak on a real cluster (measured: 16.7 hours over eleven sessions) | managed Kubernetes at Nebius with one or two L40S | at most 59 USD (calculation, every node counted for the whole session) |

Chapter 16 adds its row with its runs.
