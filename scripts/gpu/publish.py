"""Publish the main run's model on Hugging Face, so that lesson 09.8 can load it and generate text.

Called by the workflow "Train on GPU" (action publish) after collect. It reads the last
checkpoint of a run and the tokenizer from the store, keeps only the weights (the optimizer's
state is three times their size and serves nobody outside the run), and uploads:

- ``model.safetensors``: the weights, named as in ``lab.model.gpt.GPT``;
- ``config.json``: the ``GPTConfig`` that rebuilds the model;
- ``tokenizer.pkl``: the tiktoken encoding of chapter 09 (32,768 tokens);
- ``main.json``: the run's record (config, log, final evals);
- ``README.md``: a short model card.

    uv run --with safetensors --with huggingface_hub python scripts/gpu/publish.py \\
        main-20261214-090000          # to <your account>/mini-frontier-lab-base

Needs HF_TOKEN (write) and GCP_BUCKET, plus whatever lab.core.store needs to read the bucket.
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


def strip(state: dict) -> dict:
    """Weights without the prefixes of torch.compile and DistributedDataParallel."""
    out = {}
    for k, v in state.items():
        for prefix in ("_orig_mod.", "module."):
            k = k.removeprefix(prefix)
        out[k] = v.detach().to("cpu").contiguous()
    return out


def main() -> None:
    import torch
    from huggingface_hub import HfApi
    from safetensors.torch import save_file

    from lab.core import store

    p = argparse.ArgumentParser()
    p.add_argument("run_id")
    p.add_argument("--repo", default="", help="default: <your account>/mini-frontier-lab-base")
    a = p.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    a.repo = a.repo or f"{api.whoami()['name']}/mini-frontier-lab-base"
    bucket = os.environ["GCP_BUCKET"]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        store.download(f"{bucket}/checkpoints/{a.run_id}", d / "ckpt")
        store.download(f"{bucket}/runs/{a.run_id}", d / "run")
        store.fetch(f"{bucket}/data/tokenizer.pkl", d / "tokenizer.pkl")
        record = json.loads((d / "run" / "main.json").read_text())
        state = torch.load(d / "ckpt" / "checkpoint.pt", map_location="cpu", weights_only=False)
        up = d / "up"
        up.mkdir()
        save_file(strip(state["model"]), up / "model.safetensors")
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
