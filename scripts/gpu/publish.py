"""Publish a run's model on Hugging Face: chapter 09's main run, so that lesson 09.17 can load it
and generate text, or chapter 10's open-weight models (a pt-sft or pt-grpo run), so that their
evaluations in chapters 10 and 11 can be repeated without training them again.

Called by the workflow "Train on GPU" (action publish) after collect. It reads the last
checkpoint of a run and the tokenizer from the store, keeps only the weights (the optimizer's
state is three times their size and serves nobody outside the run), and uploads:

- ``model.safetensors``: the weights, named as in ``lab.model.gpt.GPT``;
- ``config.json``: the ``GPTConfig`` that rebuilds the model;
- ``tokenizer.pkl``: the tiktoken encoding of chapter 09 (32,768 tokens);
- ``main.json``: the run's record (config, log, final evals);
- ``README.md``: a short model card.

    uv run --with safetensors --with huggingface_hub --with boto3 python scripts/gpu/publish.py \\
        main-20261214-090000          # to <your account>/mini-frontier-lab-base

For a pt-sft or pt-grpo run it uploads the merged model as the run saved it (``model/``, the
format of ``transformers``), the run's ``train.json`` and a model card, to
``<your account>/mini-frontier-lab-qwen-distilled`` or ``-grpo``.

Needs HF_TOKEN (write) and STORE_BUCKET, plus the variables with which lab.core.store opens it.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

CARD = """---
license: mit
datasets:
- HuggingFaceFW/fineweb-edu
language:
- en
---
# {name}

A {params:,}-parameter GPT pretrained from scratch on FineWeb-Edu for chapter 09 of the course
mini-frontier-lab: {tokens:,} tokens on {world} GPUs, Muon with a WSD schedule. A base model, not
an assistant: it continues text and has seen no instructions.

Final validation: {bpb:.3f} bits per byte; CORE {core:.4f}. The record of the run is `main.json`.

```python
from lab.pretrain.gpu import load_published
model, enc = load_published("{repo}")
```
"""


OPEN_CARD = """---
license: apache-2.0
base_model: Qwen/Qwen3.5-2B
library_name: transformers
---
# {name}

Qwen3.5-2B (Hub commit `{revision}`) after {what}, for chapter 10 of the course
mini-frontier-lab: an agent for the tickets of a synthetic customer, with the tools of the course's
environment. Trained only on tasks of other synthetic customers than the one it is evaluated on.
The LoRA adapters are merged into the weights.

The record of the training run is `train.json` (plan {plan}, run `{run}`{init}).
"""
OPEN_STAGES = {"pt-sft": ("distilled", "LoRA SFT on episodes of the providers' API models"),
               "pt-grpo": ("grpo", "LoRA SFT, then GRPO against the environment's verifier")}  # fmt: skip


def publish_open(api, run_id: str, repo: str, bucket: str) -> str:
    """A pt-sft or pt-grpo run's merged model, its record and a card."""
    from lab.core import store
    from lab.posttrain import gpu as G

    plan = run_id.rsplit("-", 2)[0]
    stage, what = OPEN_STAGES[plan]
    repo = repo or f"{api.whoami()['name']}/mini-frontier-lab-qwen-{stage}"
    with tempfile.TemporaryDirectory() as d:
        up = Path(d) / "up"
        store.download(f"{bucket}/runs/{run_id}/model", up)
        store.fetch(f"{bucket}/runs/{run_id}/train.json", up / "train.json")
        record = json.loads((up / "train.json").read_text())
        init = f", started from `{record['init_run']}`" if record.get("init_run") else ""
        (up / "README.md").write_text(OPEN_CARD.format(
            name=repo.split("/")[-1], revision=G.REVISIONS["Qwen/Qwen3.5-2B"], what=what,
            plan=plan, run=run_id, init=init))  # fmt: skip
        api.create_repo(repo, exist_ok=True)
        api.upload_folder(folder_path=up, repo_id=repo, commit_message=f"Model of {run_id}")
    return repo


def main() -> None:
    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file

    from lab.core import store
    from lab.pretrain import gpu as G

    p = argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument(
        "--repo", default="", help="default: <your account>/mini-frontier-lab-base or -qwen-<stage>"
    )
    a = p.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    bucket = os.environ["STORE_BUCKET"]
    if a.run_id.startswith(("pt-sft-", "pt-grpo-")):
        print(f"published https://huggingface.co/{publish_open(api, a.run_id, a.repo, bucket)}")
        return
    a.repo = a.repo or f"{api.whoami()['name']}/mini-frontier-lab-base"
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        store.download(f"{bucket}/checkpoints/{a.run_id}", d / "ckpt")
        store.download(f"{bucket}/runs/{a.run_id}", d / "run")
        store.fetch(f"{bucket}/data/tokenizer.pkl", d / "tokenizer.pkl")
        record = json.loads((d / "run" / "main.json").read_text())
        state = torch.load(d / "ckpt" / "checkpoint.pt", map_location="cpu", weights_only=False)
        up = d / "up"
        up.mkdir()
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in G.weights(state["model"]).items()},
            up / "model.safetensors",
        )
        (up / "config.json").write_text(json.dumps(record["config"]["model"], indent=1))
        (up / "tokenizer.pkl").write_bytes((d / "tokenizer.pkl").read_bytes())
        (up / "main.json").write_text(json.dumps(record))
        meta, final = record["meta"], record["final"]
        (up / "README.md").write_text(
            CARD.format(
                name=a.repo.split("/")[-1],
                params=meta["size"],
                tokens=meta["tokens"],
                world=meta["world"],
                bpb=final["val_bpb"],
                core=final["core"]["core"] if isinstance(final["core"], dict) else final["core"],
                repo=a.repo,
            )
        )
        api.create_repo(a.repo, exist_ok=True)
        api.upload_folder(folder_path=up, repo_id=a.repo, commit_message=f"Model of {a.run_id}")
    print(f"published https://huggingface.co/{a.repo}")


if __name__ == "__main__":
    main()
