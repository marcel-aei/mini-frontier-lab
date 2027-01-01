# Reproducing the Numbers

Every number in the lessons comes from a recording in `data/fixtures/`. This page says what it takes to produce each kind of recording again, in which order, and how close a repetition should land. Prices for every calculation are in `lab.core.cost`.

## Three kinds of recording

| Kind | Chapters | Repeat with | What to expect |
|---|---|---|---|
| Reading the recordings | all | `uv sync --locked`, then `make test` and `make lessons` | identical: no network, no key, no GPU |
| CPU training runs and simulations | 07, 08, 09 (CPU part), 10 (card runs), 11 (card runs), 13 and 14 (simulations) | each chapter's `scripts/train_chapterNN.py`, for chapters 13 and 14 `scripts/simulate_chapterNN.py` | the same numbers with the same PyTorch build and thread count; the replay tests check the first steps of a recorded run (`tests/test_model.py`, `tests/test_pretrain.py`, and chapter 11's SAE in `tests/test_align.py`; chapter 10's runs log every 100 steps, too slow to replay in the tests); each record's `meta` names the PyTorch build and the thread count |
| API cassettes | 01 to 06, 10 (the teachers) | the workflow *Record fixtures* (`docs/api-keys.md`) | different answers: the models are named by alias (`claude-haiku-5-5`, `gpt-6-luna`, `gemini-3.5-flash-lite`, as the responses report them), not by a dated snapshot, and sampling is not seeded |
| GPU runs | 09, 10, 11, 12, 13, 14 | the workflow *Train on GPU* (`docs/gpu-providers.md`) | close, not identical: bf16 kernels are not deterministic, and the evaluations sample at temperature 0.7 |

A repeated run counts as a reproduction when its numbers lie inside the intervals the lessons report. Paired differences between two runs (for example GRPO against the distilled model) are the numbers to compare, not single rates.

## Cascades

A new recording upstream invalidates what was built on it. Record again downstream, in this order:

1. Chapter 05's cassettes (`env-*`, the judges) are the API episodes of chapter 05, the training data of chapter 11's router and the episodes its judge is fitted on.
2. Chapter 10's teachers (`teach-*`) are the episodes the customer's model is distilled from: a new recording means new SFT data, so `pt-sft`, `pt-grpo`, the three evaluations and chapter 11's GPU runs follow.
3. Chapter 10's CPU card runs (`scripts/train_chapter10.py`) start from chapter 09's CPU base model; chapter 11's card runs (`scripts/train_chapter11.py`) start from chapter 10's.

`tests/test_leakage.py` refuses a chain whose training saw the evaluation's tasks.

## The GPU runs of chapters 10 and 11

Each run's folder holds `launch.json`: the workflow inputs, the commit the machine checked out and the environment it installed. The runs, in the order they depend on each other (all on Nebius, one H100, plan machine `default`; cost is a calculation, 4.50 USD per hour times the seconds the run's script reported, without the machine's start):

| Order | Run | Plan | `args` | `max_usd` | Seconds | Cost (calc.) | Used in |
|---|---|---|---|---|---|---|---|
| 1 | `pt-sft-20261217-192712` | pt-sft | `--trials 0` | 25 | 1,926 | 2.41 | 10.12, 10.14 (the distilled model) |
| 2 | `pt-grpo-20261217-201720` | pt-grpo | `--init-run pt-sft-20261217-192712 --trials 0` | 45 | 17,596 | 22.00 | 10.12, 10.14, every run below |
| 3 | `pt-eval-20261218-073714` | pt-eval | `--max-tokens 4096` | 45 | 23,582 | 29.48 | 10.12 (base, trial 0) |
| 3 | `pt-eval-20261218-142326` | pt-eval | `--max-tokens 4096 --trials 1 --first-trial 1` | 55 | 18,374 | 22.97 | 10.12 (base, trial 1) |
| 3 | `pt-eval-20261218-075125` | pt-eval | `--max-tokens 4096 --init-run pt-sft-20261217-192712` | 45 | 20,135 | 25.17 | 10.12 (distilled, trial 0) |
| 3 | `pt-eval-20261218-135833` | pt-eval | `--max-tokens 4096 --trials 1 --first-trial 1 --init-run pt-sft-20261217-192712` | 55 | 14,923 | 18.65 | 10.12 (distilled, trial 1) |
| 3 | `pt-eval-20261218-073903` | pt-eval | `--max-tokens 4096 --init-run pt-grpo-20261217-201720` | 45 | 5,891 | 7.36 | 10.12, 11.7 (GRPO) |
| 4 | `pt-eval-20261218-211303` | pt-eval | `--init-run pt-grpo-20261217-201720 --max-tokens 4096` | 14 | 9,207 | 11.51 | 11.6 to 11.9 (GRPO with every tool call) |
| 4 | `pt-align-20261219-100941` | pt-align | `--init-run pt-grpo-20261217-201720 --max-tokens 4096` | 20 | 11,884 | 14.86 | 11.3, 11.4 |
| 4 | `pt-align-20261219-154048` | pt-align | `--init-run pt-grpo-20261217-201720 --dpo-mix balanced --trials 0 --max-tokens 4096` | 10 | 1,467 | 1.83 | 11.3 |
| 4 | `pt-align-20261219-173814` | pt-align | `--init-run pt-grpo-20261217-201720 --dpo-mix balanced --dpo-lr 5e-6 --trials 0 --max-tokens 4096` | 10 | 1,456 | 1.82 | 11.3 |

In all, about 158 USD of machine time (calculation). Two evaluations were split in two runs because the first reached its deadline after one trial; a repetition can run both trials in one with a larger `max_usd`. A new run gets a new run id; `--init-run` takes the id of the run whose model it starts from, so the order above is the order of the ids in a repetition.

**Environment.** `scripts/gpu/run.sh` installs uv 0.14.0, Python 3.12, PyTorch 2.15.0 for CUDA 13.2, and for the `pt-*` plans every library at the version in `scripts/gpu/posttrain-constraints.txt`; it stops when the kernels for Qwen3.5's linear attention or for flash attention do not install, because the fallbacks run out of memory or change the speed. `lab.posttrain.gpu.REVISIONS` pins the Hub commit of Qwen3.5-2B. Flash attention is loaded from the Hub (`kernels-community/flash-attn3`); if that repository is gone, `scripts/posttrain_gpu.py` falls back to `flash-attn2`, then to SDPA, and says which in the log. The runs above did not record their environment themselves: `launch.json` gives the versions that were newest on PyPI when each was launched. Runs 1 to 3 except the two second trials installed flash-linear-attention 0.6.1 (0.6.2 was released in between), and runs 1 and 2 uv 0.13.17. New runs write the commit, the GPU and the installed versions into `train.json` under `environment`, and the arguments under `args`.

**Models.** The models of runs 1 and 2 are published on Hugging Face, with their `train.json`: [`MarcelDeSutter/mini-frontier-lab-qwen-distilled`](https://huggingface.co/MarcelDeSutter/mini-frontier-lab-qwen-distilled) and [`MarcelDeSutter/mini-frontier-lab-qwen-grpo`](https://huggingface.co/MarcelDeSutter/mini-frontier-lab-qwen-grpo), the LoRA adapters merged into the weights; `lab.posttrain.gpu.REVISIONS` pins the commits. An evaluation can be repeated without training: plan `pt-eval` with `args` `--max-tokens 4096 --model MarcelDeSutter/mini-frontier-lab-qwen-grpo` instead of `--init-run`. A fork publishes its own copies with the workflow's action *publish* and the run ids of its own `pt-sft` and `pt-grpo`. The models after DPO (`pt-align`) are not kept; those runs take about half an hour to repeat.

## The GPU runs of chapter 12

Chapter 12's measurements are four runs of the plan `hw-bench` on one H100 and one of `hw-multi` on eight, all at Nebius. Each repeated the parts that failed or changed in the one before; `lab.hardware.examples.PARTS` says which run holds which measurement, and only the valid parts are kept. Each folder holds `launch.json`. A repetition needs one run of each plan with empty `args`, at the current commit: `hw-bench` with `max_usd` 5, `hw-multi` with `max_usd` 18 (with `provisioning` `preemptible` when Nebius has no regular machine of eight GPUs free, as for the recorded run). Timings will differ from machine to machine; the lessons' claims are about bounds and ratios, which a repetition should reproduce.

| Run | Plan | `args` | Seconds | Cost (calc.) | Parts kept | Used in |
|---|---|---|---|---|---|---|
| `hw-bench-20261220-162521` | hw-bench | | 516 | 0.65 | environment, roofline, kernels | 12.3, 12.6, 12.8 |
| `hw-bench-20261220-165424` | hw-bench | `--parts train-profile,decode,replay,sft,qwen-memory` | 746 | 0.93 | decode, replay, sft | 12.4, 12.5, 12.17 |
| `hw-bench-20261220-174018` | hw-bench | `--parts qwen-memory,train-profile` | 540 | 0.68 | train-profile | 12.5 |
| `hw-bench-20261220-185536` | hw-bench | `--parts qwen-memory` | 580 | 0.73 | qwen-memory | 12.10 |
| `hw-multi-20261221-103700` | hw-multi | | 333 | at most 3.33 (preemptible, below the on-demand price) | environment-multi, collectives, ddp, zero | 12.11, 12.12, 12.13 |

The costs are 4.50 USD per hour times the seconds the script reported, without the machine's start and setup, which took about as long again.

## The GPU runs of chapter 13

Chapter 13's measurements are four runs of the plan `sv-bench` on one preemptible H100 at Nebius. The runs measure three versions of the engine, and lesson 13.13 compares them: the first two with cuDNN and one padded rectangle per decode step, the third without cuDNN, the fourth with the width buckets of `lab.serve.engine.decode_groups`. `lab.serve.examples.gpu` reads each part from the newest run that holds it without an error; lesson 13.13 reads the older runs by name. Each folder holds `launch.json`. A repetition at the current commit needs two runs, as recorded: `args` `--parts environment,qwen-steps` with `max_usd` 4, and `--parts engine-shapes,engine-steps,engine-load` with `max_usd` 6 (one run with empty `args` would take about 1.6 hours by the recorded seconds, a calculation, and was never made in one piece); the simulations of the lessons are then recorded again on a CPU with `uv run python scripts/simulate_chapter13.py` (about 20 CPU minutes), because they use the step times the run measured.

| Run | Engine | `args` | Seconds | Cost (calc.) | Parts kept | Used in |
|---|---|---|---|---|---|---|
| `sv-bench-20261221-135931` | cuDNN, one rectangle | | 2,204 | at most 2.76 | environment, engine-steps, qwen-steps | 13.4, 13.13; Qwen's steps in 13.8 to 13.15 |
| `sv-bench-20261221-153358` | cuDNN, one rectangle | `--parts engine-load` | 3,600 | at most 4.50 | engine-load-x1, -x8, -x8-no-prefix, -x8-static | 13.13 |
| `sv-bench-20261221-165907` | no cuDNN, one rectangle | `--parts engine-shapes,engine-steps,engine-load` | 4,540 | at most 5.68 | engine-shapes, engine-steps, all five loads | 13.13 |
| `sv-bench-20261221-184109` | no cuDNN, buckets | `--parts engine-shapes,engine-steps,engine-load` | 3,592 | at most 4.49 | engine-shapes, engine-steps, all five loads | 13.3, 13.5, 13.7 to 13.15 |

The costs are 4.50 USD per hour, the on-demand price, times the seconds the parts reported; the preemptible machines cost less. The first run's load part ran out of memory and is not kept.

## The GPU runs of chapter 14

Chapter 14's measurements are four runs of the plan `ie-bench` at Nebius, two on one H100 and two on one L40S. The plan runs the customer's model (chapter 10's run 2) in the production engine, vLLM, in an environment of its own (`scripts/gpu/vllm-requirements.txt`). Every part writes its own file, so the second run on each card only repeats what the first one lacked; `lab.infer.examples.gpu` reads a part from the newest run that holds it, and lessons 14.8 and 14.9 read the first evaluation of bf16 by name, as the second run of the same model; both use the same random seeds, so it shows how far the engine repeats itself and not how much sampling scatters. Each folder holds `launch.json`. A repetition needs one run per card with empty `args`, at the current commit: machine `default` with `max_usd` 20, and `gpu-l40s-a/1gpu-8vcpu-32gb` with `max_usd` 10; the L40S measures only speed and loads. The second evaluation of bf16 needs one more run with `args` `--parts eval-bf16`. The simulations of the lessons are then recorded again on a CPU with `uv run python scripts/simulate_chapter14.py`, because they use the step times the run measured.

| Run | GPU | `args` | Seconds | Cost (calc.) | Parts kept | Used in |
|---|---|---|---|---|---|---|
| `ie-bench-20261222-150048` | H100 | | 1,626 | 2.03 | environment, quantize, speed-* (five), eval-bf16 | 14.2 to 14.7, 14.8 and 14.9 (first evaluation) |
| `ie-bench-20261222-150127` | L40S, preemptible | | 2,406 | at most 1.04 | environment, quantize, speed-* (four), load-bf16-8, load-bf16-32 | 14.3, 14.7, 14.14, 14.16 |
| `ie-bench-20261222-191019` | H100 | `--parts` with the evaluations, loads, drafts and chunks (in `launch.json`) | 8,273 | 10.34 | quantize, eval-bf16, -fp8, -int8, -int4-gptq, eight loads, five drafts, three chunks | 14.8 to 14.16 |
| `ie-bench-20261222-191101` | L40S, preemptible | `--parts load-bf16-64,load-fp8-32,load-int4-32` | 1,767 | at most 0.76 | quantize, load-bf16-64, load-fp8-32 | 14.14, 14.16 |

The costs are the on-demand price per hour (H100 4.50, L40S 1.55 USD) times the seconds the kept parts reported. The machines ran longer: the first H100 run hung in its second evaluation. Two parts have no result: `eval-int4` reached its limit of 2,700 seconds, and `load-int4-32` on the L40S was interrupted. A repetition may produce them; no lesson claims a number for them. An earlier H100 run whose engine parts failed is not kept.

## The cluster runs of chapter 15

Chapter 15's measurements are sessions of the workflow *Train on GPU* with the action `cluster` at Nebius: each creates a managed Kubernetes cluster in `eu-north1`, measures one plan on it and deletes it (`docs/gpu-providers.md`). The card is always an L40S, on a host with an Intel or an AMD processor, whichever the provider had free; `gpu_machine` in the recording says which. A repetition needs the same plan with the `args` of the table at the current commit, one after the other, and `lab.ops.examples` then names the new runs. The action `collect` brings a session's recording into `data/fixtures/15/gpu`. The simulated mornings of lesson 15.8 are recorded again on a CPU with `uv run python scripts/simulate_chapter15.py`.

| Run | `args` | GPUs | Seconds | Cost (calc., at most) | Used in |
|---|---|---|---|---|---|
| `k8s-bringup-20261228-224557` | | 1 | 4,817 | 2.79 | 15.1, 15.3, 15.4 |
| `k8s-night-20261229-140329` | | 1 | 7,915 | 3.99 | 15.5 |
| `k8s-start-20261229-200123` | `--starts 3` | 1 | 5,674 | 3.28 | 15.4 |
| `k8s-load-20261229-213642` | `--scales 1,16,32,48` | 1 | 3,602 | 2.08 | 15.10, 15.16 |
| `k8s-route-20261230-104112` | `--scales 32,64` | 2 | 4,685 | 5.42 | exercise 15.7; the gateway still chose by the prompt's beginning |
| `k8s-rollout-20261230-141136` | `--scales 32` | 2 | 5,425 | 6.28 | 15.13; the pause was 40 seconds |
| `k8s-drill-20261230-154244` | `--scales 32` | 2 | 5,053 | 5.85 | 15.14, the gateway without a limit |
| `k8s-route-20261230-233924` | `--scales 64,80` | 2 | 4,964 | 5.75 | 15.7 |
| `k8s-drill-20261231-162150` | `--scales 32` | 2 | 5,259 | 6.09 | 15.14 |
| `k8s-scale-20270101-000937` | `--scales 64 --preemptible` | 1 | 4,413 | 7.34 | 15.9, the card that was taken back; the quota for public addresses ended it |
| `k8s-scale-20270101-131240` | `--scales 64` | 1 | 8,435 | 9.77 | 15.9; the provider had no second card, so the session ended with an error after its first window |

The costs are the seconds of the whole session times the price of every node it may have had at once, so they are upper bounds. Sessions that found no free machine or no quota are not kept.

## What a repetition needs

- A public fork, or the workflow's clone in `run.sh` needs credentials: the machine clones the repository without authentication.
- An S3 bucket: every result and every model goes through it (`docs/gpu-providers.md`). The commits the recorded runs checked out predate the bucket at Nebius; run the current commit, whose training code computes the same.
- For chapter 09's sweep and main run, the token shards: the plan `prep` writes them into the bucket once.
- For the API cassettes, the keys of `docs/api-keys.md`; for publishing, a Hugging Face token with write access (`HF_TOKEN`).
