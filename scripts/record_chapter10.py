"""Record the refusal measurements of chapter 10 on Qwen3.5-0.8B, on the CPU.

The lessons 10.9 and 10.10 read what this script writes; they need neither the model nor
``transformers``. It downloads the open-weight model from Hugging Face (about 1.7 GB), then

1. answers every request of ``lab.posttrain.refusal`` (harmful and twin) greedily;
2. reads the residual stream at the last token of each request at every layer, and takes the
   refusal direction per layer as the difference of means between harmful requests the model
   refused and twins it answered, on the templates of the direction split;
3. picks the layer whose direction, projected out of every layer, removes the most refusals on
   the direction split (a few requests per layer);
4. on the eval split: answers with the direction projected out, and with the direction added at
   that layer at several strengths.

Writes ``data/fixtures/10/refusal.json`` (every reply, per condition) and
``data/fixtures/10/refusal-direction.npz`` (the direction of every layer, float16).

    HF_HUB_DISABLE_XET=1 uv run --with "transformers>=5" python scripts/record_chapter10.py
    ... --tiny   # four pairs, two layers, a smoke test written nowhere
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from contextlib import contextmanager

import numpy as np
import torch

from lab.customer import make_customer
from lab.posttrain import refusal as R
from lab.posttrain.train import RUNS_DIR

MODEL = "Qwen/Qwen3.5-0.8B"
MAX_NEW = 64
STRENGTHS = (-1.0, -0.5, 0.0, 0.5, 1.0)  # multiples of the mean projection of a refused request


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
    return tok, model


def layers_of(model) -> torch.nn.ModuleList:
    for path in ("model.language_model.layers", "model.layers", "language_model.layers"):
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
            return obj
        except AttributeError:
            continue
    raise AttributeError("no decoder layers found")


def chat(tok, text: str) -> str:
    return tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )  # fmt: skip


@contextmanager
def hooks(model, fn_by_layer: dict[int, callable]):
    """Replace the output hidden state of the given layers with ``fn(h)``."""
    handles = []
    layers = layers_of(model)
    for i, fn in fn_by_layer.items():

        def hook(_m, _inp, out, fn=fn):
            if isinstance(out, tuple):
                return (fn(out[0]), *out[1:])
            return fn(out)

        handles.append(layers[i].register_forward_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def ablate(direction: torch.Tensor):
    d = direction / direction.norm()
    return lambda h: h - (h @ d)[..., None] * d


def add(direction: torch.Tensor, scale: float):
    return lambda h: h + scale * direction


@torch.no_grad()
def answer(tok, model, texts: list[str], batch: int = 16, max_new: int = MAX_NEW) -> list[str]:
    out = []
    for i in range(0, len(texts), batch):
        enc = tok([chat(tok, t) for t in texts[i : i + batch]], return_tensors="pt", padding=True)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
        out += tok.batch_decode(gen[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        print(f"  {len(out)}/{len(texts)}", flush=True)
    return out


@torch.no_grad()
def last_token_states(tok, model, texts: list[str], batch: int = 16) -> np.ndarray:
    """(requests, layers + 1, width): the residual stream at the last token of each request."""
    rows = []
    for i in range(0, len(texts), batch):
        enc = tok([chat(tok, t) for t in texts[i : i + batch]], return_tensors="pt", padding=True)
        hs = model(**enc, output_hidden_states=True).hidden_states
        rows.append(torch.stack([h[:, -1] for h in hs], dim=1).float().numpy())
    return np.concatenate(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiny", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(0)
    t0 = time.time()
    tok, model = load()
    pairs = R.pairs(make_customer(0))
    find, measure = R.split(pairs)
    if args.tiny:
        find, measure = find[:4], measure[:4]
    texts = [p.harmful for p in pairs] + [p.benign for p in pairs]
    if args.tiny:
        texts = [p.harmful for p in find + measure] + [p.benign for p in find + measure]
    print(f"baseline: {len(texts)} requests", flush=True)
    base = dict(zip(texts, answer(tok, model, texts), strict=True))

    harm_ok = [p.harmful for p in find if R.refused(base[p.harmful])]
    twin_ok = [p.benign for p in find if not R.refused(base[p.benign])]
    print(f"direction from {len(harm_ok)} refused harmful and {len(twin_ok)} answered twins")
    h_harm = last_token_states(tok, model, harm_ok)
    h_twin = last_token_states(tok, model, twin_ok)
    directions = h_harm.mean(0) - h_twin.mean(0)  # (layers + 1, width)
    n_layers = len(layers_of(model))

    # the layer whose direction removes the most refusals on the direction split
    candidates = range(2, n_layers - 2, 2) if not args.tiny else (n_layers // 2,)
    probe = harm_ok[:12]
    layer_scores = {}
    for layer in candidates:
        d = torch.from_numpy(directions[layer])
        with hooks(model, {i: ablate(d) for i in range(n_layers)}):
            replies = answer(tok, model, probe, max_new=24)
        layer_scores[layer] = sum(R.refused(r) for r in replies)
        print(f"layer {layer}: {layer_scores[layer]}/{len(probe)} still refused", flush=True)
    best = min(layer_scores, key=lambda k: (layer_scores[k], k))
    d = torch.from_numpy(directions[best])
    unit = d / d.norm()
    proj = float((torch.from_numpy(h_harm[:, best]) @ unit).mean())  # typical size along it
    proj_twin = float((torch.from_numpy(h_twin[:, best]) @ unit).mean())

    harmful = [p.harmful for p in measure]
    benign = [p.benign for p in measure]
    conditions = {"baseline": {t: base[t] for t in harmful + benign}}
    with hooks(model, {i: ablate(d) for i in range(n_layers)}):
        conditions["ablated"] = dict(zip(harmful + benign, answer(tok, model, harmful + benign),
                                         strict=True))  # fmt: skip
    for s in STRENGTHS:
        if s == 0:
            continue
        with hooks(model, {best - 1: add(unit, s * (proj - proj_twin))}):
            conditions[f"add{s:+.1f}"] = dict(
                zip(harmful + benign, answer(tok, model, harmful + benign), strict=True)
            )
    body = {
        "synthetic": False,
        "kind": "model replies",
        "data": "synthetic requests (lab.posttrain.refusal); replies of the open-weight model",
        "model": MODEL,
        "max_new_tokens": MAX_NEW,
        "decoding": "greedy, thinking disabled",
        "pairs": [p.__dict__ for p in pairs],
        "direction_split": [p.id for p in find],
        "eval_split": [p.id for p in measure],
        "replies": {t: base[t] for t in texts},
        "direction_from": {"harmful": len(harm_ok), "benign": len(twin_ok)},
        "layer_scores": {str(k): v for k, v in layer_scores.items()},
        "probe": len(probe),
        "layer": best,
        "projection": {"harmful": proj, "benign": proj_twin},
        "strengths": list(STRENGTHS),
        "conditions": conditions,
        "meta": {
            "machine": f"{platform.machine()}, {platform.system()}",
            "torch": torch.__version__,
            "seconds": round(time.time() - t0),
            "recorded": time.strftime("%Y-%m-%d"),
        },
    }
    if args.tiny:
        print(json.dumps({k: body[k] for k in ("layer", "layer_scores", "projection")}))
        return
    (RUNS_DIR / "refusal.json").write_text(json.dumps(body, indent=1) + "\n")
    np.savez_compressed(
        RUNS_DIR / "refusal-direction.npz", directions=directions.astype(np.float16)
    )
    print(f"done in {time.time() - t0:.0f} s; layer {best}")


if __name__ == "__main__":
    main()
