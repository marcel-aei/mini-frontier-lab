# GPU Providers

Every GPU run of the course goes through one interface, `lab.core.compute.Provider`, so the provider can change without the training code or its records changing. One implementation exists, for Nebius. This page says what is fixed, how to set up Nebius, what a provider has to bring, and how to add one.

## What is the same everywhere

| Part | Where | What it does |
|---|---|---|
| Plans | `lab.pretrain.gpu.PLANS`, chapter 10's `pt-*` plans in `lab.posttrain.gpu.PLANS`, chapter 12's `hw-*` plans in `lab.hardware.gpu.PLANS`, chapter 13's `sv-bench` in `lab.serve.gpu.PLANS`, chapter 14's `ie-bench` in `lab.infer.gpu.PLANS` and chapter 16's `si-*` plans in `lab.improve.gpu.PLANS` | name, machine (a Nebius preset), time limit |
| Prices | `lab.core.cost.MACHINES` | USD per machine hour, under each provider's key; the only place for prices |
| Startup script | `scripts/gpu/run.sh` | checks out the commit, installs PyTorch (for chapter 14 the production engine with its own, `scripts/gpu/vllm-requirements.txt`), fetches the data, runs the plan, uploads the results, deletes the machine |
| Object store | `lab.core.store` | the project's bucket, through its S3 endpoint with an access key |
| Control | `scripts/gpu/ctl.py` | `launch`, `stop`, `watchdog`; called by the workflows *Train on GPU* and *GPU watchdog* |
| Records | `data/fixtures/09/gpu/<run id>/` | the same files from every provider; *collect* opens a pull request with them |

The bucket holds the token shards (6.6 billion tokens, written once by `prep`), the checkpoints and every result. It lies in the same region as the machines, so reading the shards (about 13 GB per run) costs no egress.

## Safeguards

| Safeguard | Where it acts |
|---|---|
| The training loop stops at a time limit derived from `max_usd` | in the run |
| The machine deletes itself when the run ends and at its deadline (the deadline is part of its name), with the token of its service account from the metadata service | on the machine |
| A crashed machine stays down (`recoveryPolicy FAIL`) | at the provider |
| The workflow *GPU watchdog* deletes every machine and cluster past its deadline; it is scheduled every half hour, but GitHub may start it hours late | on GitHub |
| *Train on GPU* with `stop` deletes every machine and cluster of the lab at once | by hand |

Nebius has no maximum run duration and no budget alert that would delete a machine, so the watchdog is the only safeguard that works when a machine hangs. It starts by itself on the default branch once `NEBIUS_PROJECT_ID` is set. GitHub mails the owner when it fails, and pauses schedules of a public repository after 60 days without activity: after a long break, start *GPU watchdog* once by hand before the first GPU run.

Every launch prints the worst case (price times time limit plus 15 minutes for the upload) before the machine starts. Starting the workflow is the approval of that number.

## Clusters (chapter 15)

*Train on GPU* with the action `cluster` runs `scripts/gpu/cluster.py`: it creates a managed Kubernetes cluster (`lab.ops.cluster`), measures on it and deletes it, all in one job. `max_usd` is the limit for the whole session with every node running on demand, taking the cluster down included.

| Safeguard | Works when |
|---|---|
| The session deletes the cluster at its end, GPU nodes first, and waits until it is gone | always, also after an error |
| The job's last step deletes every cluster of the lab | the session crashed or was cancelled |
| A pod in the cluster removes every GPU workload at the deadline, and the autoscaler then the GPU nodes (`src/lab/ops/pod/deadman.py`) | the runner died |
| *GPU watchdog* deletes the cluster past its deadline | the runner died; this ends the small nodes too |

The workflow *Rehearse the cluster* runs the same manifests without an account and without a GPU. The project needs quota in eu-north1 (*Administration*, *Limits*, *Quotas*): 32 vCPUs on machines without a GPU, of which it uses 16 (the default there can be 0), 2 L40S GPUs, and 4 public IPv4 addresses, one per node. Two free cards at the start of a session are no promise: a plan that orders the second one later may find it gone (lesson 15.9).

## Setting up Nebius

Nebius rents H100 on demand (prices in `lab.core.cost.MACHINES` under `nebius`); its H100 platform is in the region eu-north1, so the project must be there. One-time steps:

1. Account and payment method in the console (console.nebius.com), and a project in eu-north1. Copy the project id (`project-...`).
2. Quota: *Administration*, *Limits*: at least 8 H100 GPUs (`gpu-h100-sxm`) in eu-north1 for the sweep and the main run; 1 is enough for `smoke`. Chapter 14 also measures one L40S, which has a limit of its own; it comes with an Intel (`gpu-l40s-a`) or an AMD host (`gpu-l40s-d`), and either will do. Before chapter 15 rents anything, it asks the provider's capacity advisor which of the two hosts is free and waits up to three hours for one (`--host`, `--wait`, `--preemptible`). The question needs the role `viewer` in the tenant; without it the AMD host is tried. A session ends when the provider could not deliver a node four times in a row.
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

6. The bucket (*Storage*, *Object Storage*, *Create resource*, *Bucket*): a name of your own, in eu-north1, storage class Standard. Give it a lifecycle rule that deletes objects under `checkpoints/` after 30 days; everything else stays.
7. The bucket's key. A second service account, `lab-store`, in a group of its own, so that the key on the machines opens this bucket and nothing else (*Administration*, *IAM*). Give the group access to the bucket, then create the key (it is shown only once):

   ```bash
   nebius storage bucket update --id BUCKET_ID --bucket-policy-rules \
     '[{"paths": ["*"], "roles": ["storage.editor"], "group_id": "GROUP_ID"}]'
   nebius iam v2 access-key create --account-service-account-id SERVICE_ACCOUNT_ID --format json
   ```

   | Name | Kind | Value |
   |---|---|---|
   | `STORE_BUCKET` | variable | `s3://` and the bucket's name, without a slash at the end |
   | `STORE_ENDPOINT` | variable | `https://storage.eu-north1.nebius.cloud` |
   | `STORE_REGION` | variable, optional | the bucket's region, if it is not eu-north1 |
   | `STORE_ACCESS_KEY_ID` | secret | `status.aws_access_key_id` of the answer |
   | `STORE_SECRET_ACCESS_KEY` | secret | `status.secret` of the answer |

Then *Train on GPU* with plan `prep` (once, it fills the bucket) and plan `smoke`, each with a small `max_usd`. The launch writes to and reads from the bucket before it rents the machine, so a wrong key costs nothing.

**When the machine cannot carry the service account.** If Nebius refuses to attach `NEBIUS_MACHINE_SA` to the machine (the account lives in another project), the launcher starts the machine without it; the machine then powers itself off at the end instead of deleting itself, and *stop* deletes it with its disk after *collect*.

**Preemptible machines.** `provisioning` `preemptible` rents at the price of the moment, which moves with demand; Nebius may stop the machine at any time. The time limit is still computed from the on-demand price, normally an upper bound. The plan `prep` runs on a CPU machine, which is rented on demand only.

**No capacity.** When Nebius has no capacity for a preset (eight H100 were not available on some evenings), the launch still succeeds, but the machine stays *Stopped* with the message *Not enough resources* and never runs. Delete it with its disk in the console, and launch again later, or with `machine` set to the H200 preset of the same size (the same chip with 141 GB at 4.8 TB/s, 5.40 instead of 4.50 USD per GPU hour, also in eu-north1). The capacity dashboard of the console (*Administration*) shows per preset how many regular and preemptible machines can start now; when no regular one is free, a preemptible one often is.

## Adding a provider

1. Implement `Provider` in `lab.core.compute`: `launch` (machine type, startup script, a name with the deadline), `instances`, `terminate`, `self_terminate` (the shell function with which a machine deletes itself), and where the API reports it, `price_now`. Add its name to `PROVIDERS`.
2. Put its machines into `lab.core.cost.MACHINES` under a key of its own, with source and date, and name in `Provider.machines` which of its machines stands in for each preset of the plans.
3. Give `.github/workflows/train-gpu.yml` an input for the provider, passed on as `--provider`, and a step that fetches its token; let the watchdog cover it too.
4. The bucket can stay where it is: any S3 endpoint works from anywhere, but reading the shards from outside its region may cost egress.
5. Start with `smoke`: it checks GPT-2's CORE, a checkpoint, a resume and a guard stop for a few dollars.

## What a provider has to offer

On-demand GPUs (H100 for the sweep and the main run; one smaller GPU with bfloat16 for the smoke test) through an HTTP API that can start a machine with a startup script, list the machines and delete one; a payment method the owner of the project can use; and a price per machine hour that is published. Spot capacity, a maximum run duration and a spending limit are welcome but not required, because the safeguards above do not rely on them.

Compare prices in `lab.core.cost` once a provider's machines are there, not from memory.
