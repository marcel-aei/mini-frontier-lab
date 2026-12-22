# GPU Providers

Every GPU run of the course goes through one interface, `lab.core.compute.Provider`, so the provider can change without the training code or its records changing. Two implementations exist: GCP and Nebius. This page says what is fixed, how to set up Nebius, what a provider has to bring, and how to add one.

## What is the same everywhere

| Part | Where | What it does |
|---|---|---|
| Plans | `lab.pretrain.gpu.PLANS`, chapter 10's `pt-*` plans in `lab.posttrain.gpu.PLANS`, chapter 12's `hw-*` plans in `lab.hardware.gpu.PLANS` and chapter 13's `sv-bench` in `lab.serve.gpu.PLANS` | name, machine, time limit; `at(plan, where)` picks the machine at another provider |
| Prices | `lab.core.cost.MACHINES` | USD per machine hour, per GCP region or under a provider's own key; the only place for prices |
| Startup script | `scripts/gpu/run.sh` | checks out the commit, installs PyTorch, fetches the data, runs the plan, uploads the results, deletes the machine |
| Object store | `lab.core.store` | the project's bucket: through `gcloud` on a GCP machine, through the bucket's S3 endpoint with an HMAC key elsewhere |
| Control | `scripts/gpu/ctl.py` | `launch`, `stop`, `watchdog`; called by the workflow *Train on GPU* |
| Records | `data/fixtures/09/gpu/<run id>/` | the same files from every provider; *collect* opens a pull request with them |

The bucket stays on GCP whatever the provider: the token shards (6.6 billion tokens, written once by `prep`) and every result live there, and a machine elsewhere reads them through the S3 endpoint. Reading the shards from outside GCP costs GCP's internet egress, about 13 GB per run.

## Safeguards

| Safeguard | GCP | Nebius |
|---|---|---|
| The training loop stops at a time limit derived from `max_usd` | yes | yes |
| The machine deletes itself when the run ends and at its deadline (the deadline is part of its name) | yes, with its service account | yes, with the token of its service account from the metadata service |
| The provider deletes the machine at its maximum run duration | yes | no such setting |
| A crashed machine stays down | yes (deleted at termination) | yes (`recoveryPolicy FAIL`) |
| `watchdog` deletes every machine past its deadline | by hand in the workflow | by hand in the workflow |
| A budget alert deletes every training machine | yes (kill switch) | no: watch the balance in the console |

On Nebius the deadline inside the machine and the watchdog carry the weight that GCP's maximum run duration carries. After a Nebius run, start the workflow with *watchdog* (or *stop*) once the deadline has passed and check that it reports no machine.

Every launch prints the worst case (price times time limit plus 15 minutes for the upload) before the machine starts. Starting the workflow is the approval of that number.

## Setting up Nebius

Nebius rents H100 on demand (prices in `lab.core.cost.MACHINES` under `nebius`); its H100 platform is in the region eu-north1, so the project must be there. One-time steps:

1. Account and payment method in the console (console.nebius.com), and a project in eu-north1. Copy the project id (`project-...`).
2. Quota: *Administration*, *Limits*: at least 8 H100 GPUs (`gpu-h100-sxm`) in eu-north1 for the sweep and the main run; 1 is enough for `smoke`.
3. A service account `lab-runner` (*Administration*, *IAM*, *Create resource*, *Service account*), added to the group `editors`. Copy its id (`serviceaccount-...`). The workflow launches with it, and every machine carries it, so that the machine can delete itself; give the project nothing else to protect.
4. Its key, with the Nebius CLI on your own computer (`curl -sSL https://artifacts.nebius.cloud/cli/install.sh | bash`, then `nebius profile create` and a browser login):

   ```bash
   nebius iam auth-public-key generate --service-account-id serviceaccount-... --output lab-runner.json
   ```

5. In the repository (*Settings*, *Secrets and variables*, *Actions*):

   | Name | Kind | Value |
   |---|---|---|
   | `NEBIUS_PROJECT_ID` | variable | the project id |
   | `NEBIUS_MACHINE_SA` | variable | the service account id |
   | `NEBIUS_SUBNET_ID` | variable, optional | a subnet id (`vpcsubnet-...`) if the project's default subnet is not the one to use |
   | `NEBIUS_CREDENTIALS` | secret | the whole content of `lab-runner.json`; delete the file afterwards |

6. The bucket's key for machines outside GCP: `bash scripts/gcp/store_key.sh PROJECT_ID` once in Cloud Shell, then the variable `STORE_ENDPOINT` and the secrets `STORE_ACCESS_KEY_ID` and `STORE_SECRET_ACCESS_KEY` it prints. The key reaches the machine in its startup script and opens only the runs bucket.

Then *Train on GPU* with provider `nebius`, plan `smoke` and a small `max_usd`. If Nebius refuses to attach `NEBIUS_MACHINE_SA` to the machine (the account lives in another project), the launcher starts the machine without it; the machine then powers itself off at the end instead of deleting itself, and *stop* deletes it with its disk after *collect*. The machine of a plan at Nebius comes from `Plan.elsewhere`; At Nebius, `provisioning` `preemptible` rents a preemptible machine at the spot price of the moment (Nebius may stop it at any time; the time limit is still computed from the on-demand price, an upper bound), any other value rents on demand; `machine` at Nebius takes only the H200 presets. When Nebius has no capacity for a preset (eight H100 were not available on some evenings), the launch still succeeds, but the machine stays *Stopped* with the message *Not enough resources* and never runs: delete it with its disk in the console, and launch again later, or with `machine` set to the H200 preset of the same size (the same chip with 141 GB at 4.8 TB/s, 5.40 instead of 4.50 USD per GPU hour, also in eu-north1). The capacity dashboard of the console (Administration) shows per preset how many regular and preemptible machines can start now; when no regular one is free, a preemptible one often is.

## Adding a provider

1. Implement `Provider` in `lab.core.compute`: `launch` (machine type, startup script, a name with the deadline), `instances`, `terminate`, `self_terminate` (the shell function with which a machine deletes itself), and where the API reports it, `price_now`. Add its name to `PROVIDERS`.
2. Put its machines into `lab.core.cost.MACHINES` under a key of its own, with source and date, and the plans' machines there into `Plan.elsewhere`.
3. Add it to the `provider` input of `.github/workflows/train-gcp.yml`, with its key as a repository secret.
4. Run `bash scripts/gcp/store_key.sh PROJECT_ID` once in Cloud Shell and set what it prints: the variable `STORE_ENDPOINT` and the secrets `STORE_ACCESS_KEY_ID` and `STORE_SECRET_ACCESS_KEY`.
5. Start with `smoke`: it checks GPT-2's CORE, a checkpoint, a resume and a guard stop for about a dollar.

## What a provider has to offer

On-demand GPUs (H100 for the sweep and the main run; one smaller GPU with bfloat16 for the smoke test) through an HTTP API that can start a machine with a startup script, list the machines and delete one; a payment method the owner of the project can use; and a price per machine hour that is published. Spot capacity, a maximum run duration and a spending limit are welcome but not required, because the safeguards above do not rely on them.

Compare prices in `lab.core.cost` once a provider's machines are there, not from memory.
