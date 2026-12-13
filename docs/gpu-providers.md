# GPU Providers

Every GPU run of the course goes through one interface, `lab.core.compute.Provider`, so the provider can change without the training code or its records changing. GCP is the implementation in use. This page says what is fixed, what a provider has to bring, and how to add one.

## What is the same everywhere

| Part | Where | What it does |
|---|---|---|
| Plans | `lab.pretrain.gpu.PLANS` | name, machine, time limit; `at(plan, where)` picks the machine at another provider |
| Prices | `lab.core.cost.MACHINES` | USD per machine hour, per GCP region or under a provider's own key; the only place for prices |
| Startup script | `scripts/gpu/run.sh` | checks out the commit, installs PyTorch, fetches the data, runs the plan, uploads the results, deletes the machine |
| Object store | `lab.core.store` | the project's bucket: through `gcloud` on a GCP machine, through the bucket's S3 endpoint with an HMAC key elsewhere |
| Control | `scripts/gpu/ctl.py` | `launch`, `stop`, `watchdog`; called by the workflow *Train on GPU* |
| Records | `data/fixtures/09/gpu/<run id>/` | the same files from every provider; *collect* opens a pull request with them |

The bucket stays on GCP whatever the provider: the token shards (6.6 billion tokens, written once by `prep`) and every result live there, and a machine elsewhere reads them through the S3 endpoint. Reading the shards from outside GCP costs GCP's internet egress, about 13 GB per run.

## Safeguards

| Safeguard | GCP | Provider without a maximum run time |
|---|---|---|
| The training loop stops at a time limit derived from `max_usd` | yes | yes |
| The machine deletes itself when the run ends and at its deadline (the deadline is part of its name) | yes | yes, with the provider's key on the machine |
| The provider deletes the machine at its maximum run duration | yes | no |
| `watchdog` deletes every machine past its deadline | by hand in the workflow | by hand, or on a schedule once the provider is in use |
| A budget alert deletes every training machine | yes (kill switch) | no: the provider's own spending limit, if it has one |

Every launch prints the worst case (price times time limit plus 15 minutes for the upload) before the machine starts. Starting the workflow is the approval of that number.

## Adding a provider

1. Implement `Provider` in `lab.core.compute`: `launch` (machine type, startup script, a name with the deadline), `instances`, `terminate`, `self_terminate` (the shell function with which a machine deletes itself), and where the API reports it, `price_now`. Add its name to `PROVIDERS`.
2. Put its machines into `lab.core.cost.MACHINES` under a key of its own, with source and date, and the plans' machines there into `Plan.elsewhere`.
3. Add it to the `provider` input of `.github/workflows/train-gpu.yml`, with its key as a repository secret.
4. Run `bash scripts/gcp/store_key.sh PROJECT_ID` once in Cloud Shell and set what it prints: the variable `STORE_ENDPOINT` and the secrets `STORE_ACCESS_KEY_ID` and `STORE_SECRET_ACCESS_KEY`.
5. Start with `smoke`: it checks GPT-2's CORE, a checkpoint, a resume and a guard stop for about a dollar.

## What a provider has to offer

On-demand GPUs (H100 for the sweep and the main run; one smaller GPU with bfloat16 for the smoke test) through an HTTP API that can start a machine with a startup script, list the machines and delete one; a payment method the owner of the project can use; and a price per machine hour that is published. Spot capacity, a maximum run duration and a spending limit are welcome but not required, because the safeguards above do not rely on them.

Lambda fits the interface; a first implementation was drafted and set aside because Lambda takes no debit cards. Compare prices in `lab.core.cost` once a provider's machines are there, not from memory.
