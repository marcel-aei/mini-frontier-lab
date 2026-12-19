# Checkpoint 09 · Pretraining

**Goal:** the optimizer orthogonalizes and wins at its own best rate, every ablation is reported with its paired interval and the seed noise, the scaling fit has valleys, mid-training holds the loss where the base model fails, CORE is computed as nanochat computes it, the GPU sweep brackets the budgets it sizes the main run with, the main run beats GPT-2 small and copies from its context, and the chapter's number comes from the main run's recorded CORE and machine hours.

| Check | Measurement | Ground truth |
|---|---|---|
| Optimizer | five Newton-Schulz steps put every singular value of a skewed matrix between 0.6 and 1.25; in the recorded sweep Muon at its best rate beats AdamW at its best by more than the seed noise, and each best rate has a neighbour on both sides | the singular value decomposition; two seeds of the base model |
| Ablations | latent attention loses by more than the seed noise in both seeds; the mixture of experts gains in each of three seeds, and the interval of its mean gain over the seeds excludes zero; GQA stays inside the seed noise | the same 256 validation windows for every model |
| Scaling | each budget's parabola opens upwards with its minimum inside the sizes tried, the best size grows with compute, the exponent lies between 0.3 and 1 | the recorded IsoFLOP runs |
| Context | beyond its 256 trained positions the base model's loss rises (the interval of the rise above 0.2 bits per token); the three continuations stay flat over 1,024 | 64 windows of held-out text |
| CORE | GPT-2 scored by the lab's port misses nanochat's accuracy in at most two of 22 tasks | nanochat's numbers for GPT-2 in the eval bundle |
| GPU sweep | the two larger budgets have their minimum between measured sizes, the smallest does not (lesson 09.14 says so) | the 15 recorded GPU runs |
| Main run | the lower end of its CORE interval lies above GPT-2 small; it finds at least 60 of 64 codes at 1,024 tokens, where every CPU model found none | the recorded main run and smoke test |
| The chapter's number | CORE per dollar from the main run's recorded CORE and machine hours, nanochat's entry at the same price; above one | the recorded main run |
| Replay | the first steps of the base model's recorded run reproduce its log | the training code |

```bash
make checkpoint CHAPTER=09
```

## What is really being checked

No check asks for a particular loss, because the loss depends on the data and the size: each asks that a claim of a lesson holds against a ground truth with an interval. The ablations are held to the seed noise, not to the interval of a single comparison, which covers only the evaluation windows; the mixture, whose seeds spread more than the dense model's, to an interval over three seeds. The context check is held to the loss by position, because the recall test of chapter 02 cannot pass on a model that does not copy. The CORE check allows two misses because 22 intervals at 95 percent produce about one by chance.

Nothing here needs an API key or a GPU. Training the CPU runs again needs four cores (`uv run python scripts/train_chapter09.py`, one run per core); the GPU runs need the workflow *Train on GPU* (`docs/gcp-and-costs.md`, `docs/gpu-providers.md`).
