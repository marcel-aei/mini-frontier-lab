"""Chapter 10's GPU runs: an open-weight model distilled from the frontier agents of chapter 05 and
trained with GRPO on the customer's environment (``lab.posttrain.gpu``).

Started on a VM by the workflow *Train on GCP* (plans ``pt-smoke``, ``pt-sft``, ``pt-grpo``),
or by hand on any machine with a GPU, or on a CPU with ``--tiny`` (Qwen3.5-0.8B, a few tasks,
a few steps; a smoke test that needs about 2 GB of download and half an hour):

    python scripts/posttrain_gpu.py pt-sft --out /out
    python scripts/posttrain_gpu.py pt-grpo --init-run pt-sft-20261214-101500 --out /out
    HF_HUB_DISABLE_XET=1 uv run --with "transformers>=5" python scripts/posttrain_gpu.py pt-smoke --tiny --out /tmp/pt

Every plan ends with the 64 tasks of chapter 05 (two trials each, greedy) and writes
``eval.json``: per episode the task, the trial, passed, the failure modes and the tokens. The
weights of ``pt-sft`` and ``pt-grpo`` go to ``<out>/model`` (and the bucket).
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from lab.evals import examples as E
from lab.evals.env import rollout
from lab.posttrain import agent as A
from lab.posttrain import gpu as G
from lab.posttrain import policy as P
from lab.posttrain.hf import HFClient
from lab.posttrain.lora import add_lora, lora_parameters, merge_lora
from lab.posttrain.train import advantages, grpo_loss


def load(name: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device)
    return tok, model


def logprobs(model, examples: list[A.Example]) -> tuple[torch.Tensor, torch.Tensor]:
    """Token log-probabilities of every example's completion: (rows, tokens) and the mask."""
    b = P.batch([e.prompt for e in examples], [e.completion for e in examples])
    ids, target, mask = (t.to(model.device) for t in (b.ids, b.target, b.mask))
    attn = (torch.arange(ids.shape[1], device=ids.device)[None] < torch.tensor(
        [len(e.prompt) + len(e.completion) for e in examples], device=ids.device)[:, None]).long()  # fmt: skip
    logits = model(input_ids=ids, attention_mask=attn).logits.float()
    lp = -torch.nn.functional.cross_entropy(logits.transpose(1, 2), target, reduction="none")
    return lp * mask, mask


def evaluate(model, tok, tasks, trials: int, out: Path, max_tokens: int) -> dict:
    client = HFClient(model, tok, name="open-weight")
    rows = []
    for trial in range(trials):
        for task in tasks:
            client.turns.clear()
            run = rollout(client, task, E.customer(), max_tokens=max_tokens)
            rows.append({"task": task.id, "level": task.level, "trial": trial,
                         "passed": run.passed, "modes": run.verdict.modes, "steps": run.steps,
                         "input_tokens": run.usage.input_tokens,
                         "output_tokens": run.usage.output_tokens})  # fmt: skip
            print(f"eval {len(rows)}: {task.id} {run.passed}", flush=True)
    body = {"synthetic": False, "kind": "episodes of the open-weight model",
            "tasks": len(tasks), "trials": trials, "passed": sum(r["passed"] for r in rows),
            "episodes": rows}  # fmt: skip
    (out / "eval.json").write_text(json.dumps(body, indent=1) + "\n")
    return body


def with_lora(model, rank: int) -> tuple[list, int]:
    n = add_lora(model, rank, 2.0 * rank, targets=A.QWEN_TARGETS)
    params = lora_parameters(model)
    for p in params:
        p.data = p.data.float()
    if model.device.type == "cuda":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return params, n


def sft(model, tok, out: Path, steps: int, rank: int, lr: float, batch: int, log: list,
        levels=(1, 2, 3, 4)) -> None:  # fmt: skip
    data = [e for e, level in A.frontier_examples(tok) if level in levels]
    print(f"sft: {len(data)} assistant turns from passed frontier episodes", flush=True)
    params, n = with_lora(model, rank)
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(0)
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        part = [rng.choice(data) for _ in range(batch)]
        total = sum(len(e.completion) for e in part)
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for i in range(0, len(part), 2):  # micro-batches of two, a mean over all tokens
            lp, mask = logprobs(model, part[i : i + 2])
            loss = -lp.sum() / total
            loss.backward()
            loss_sum += float(loss.detach())
        loss = torch.tensor(loss_sum)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % 10 == 0 or step == steps:
            row = {"step": step, "loss": round(float(loss.detach()), 4),
                   "seconds": round(time.time() - t0, 1), "lora_layers": n}  # fmt: skip
            log.append(row)
            print("sft", row, flush=True)
    merge_lora(model)
    model.eval()


def grpo(model, tok, out: Path, steps: int, tasks_per_step: int, group: int, lr: float,
         max_tokens: int, log: list, rank: int = 16) -> None:  # fmt: skip
    from lab.customer import make_customer

    params, _ = with_lora(model, rank)
    opt = torch.optim.AdamW(params, lr=lr)
    pool = A.train_tasks(steps * tasks_per_step)
    t0 = time.time()
    for step in range(1, steps + 1):
        batch = pool[(step - 1) * tasks_per_step : step * tasks_per_step]
        examples, adv = [], []
        rewards_all = []
        model.eval()
        tick = time.time()
        for task, seed in batch:
            envs = G.episode_envs(task, make_customer(seed), group)
            runs, turns = G.rollout_group(model, tok, envs, [task.prompt] * group,
                                          task.max_steps, 1.0, max_tokens)  # fmt: skip
            r = torch.tensor([[run.verdict.score for run in runs]])
            rewards_all += r[0].tolist()
            a = advantages(r).flatten().tolist()
            for k, ts in enumerate(turns):
                for e in A.turn_examples(ts):
                    examples.append(e)
                    adv.append(a[k])
        sample_s = time.time() - tick
        model.train()
        tick = time.time()
        opt.zero_grad(set_to_none=True)
        total = sum(len(e.completion) for e in examples) or 1
        for i in range(0, len(examples), 4):  # micro-batches; token-level mean over the step
            part, a = examples[i : i + 4], torch.tensor(adv[i : i + 4], device=model.device)
            if not a.abs().sum():
                continue
            lp, mask = logprobs(model, part)
            loss = grpo_loss(lp, lp.detach(), None, a, mask, aggregate="token")
            (loss * mask.sum() / total).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        row = {"step": step, "reward": round(sum(rewards_all) / len(rewards_all), 4),
               "turns": len(examples), "sample_seconds": round(sample_s, 1),
               "update_seconds": round(time.time() - tick, 1),
               "seconds": round(time.time() - t0, 1)}  # fmt: skip
        log.append(row)
        print("grpo", row, flush=True)
    merge_lora(model)
    model.eval()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=sorted(G.PLANS))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--data", default="")  # the launcher passes it; chapter 10 needs no shards
    ap.add_argument("--remote", default="")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--init-run", default="", help="pt-grpo: the run id of the pt-sft run")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--model", default="")
    ap.add_argument("--sft-steps", type=int, default=300)
    ap.add_argument("--grpo-steps", type=int, default=60)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--trials", type=int, default=2)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = args.model or G.MODELS[args.plan]
    tasks = list(E.tasks())
    max_tokens = 512
    if args.plan == "pt-grpo" and args.init_run:
        local = out / "init"
        import subprocess

        subprocess.run(["gcloud", "storage", "cp", "-r",
                        f"{args.remote.rsplit('/runs/', 1)[0]}/runs/{args.init_run}/model", str(local)],
                       check=True)  # fmt: skip
        name = str(local / "model") if (local / "model").exists() else str(local)
    levels, per_step, group, batch = (1, 2, 3, 4), 4, 8, 16
    if args.plan == "pt-smoke":
        tasks = [t for t in tasks if t.level == 1][:4]
        args.sft_steps, args.grpo_steps, args.trials = 20, 2, 1
        max_tokens = 256
    if args.tiny:  # a CPU: the shortest examples, one task, the fewest steps
        tasks, levels, per_step, group, batch = tasks[:1], (1,), 1, 2, 1
        args.sft_steps, args.grpo_steps, args.trials = 2, 1, 1
        max_tokens = 160
    tok, model = load(name, device)
    log: list[dict] = []
    t0 = time.time()
    if args.plan in ("pt-sft", "pt-smoke"):
        sft(model, tok, out, args.sft_steps, args.rank, 1e-4, batch, log, levels)
    if args.plan in ("pt-grpo", "pt-smoke"):
        grpo(model, tok, out, args.grpo_steps, per_step, group, 2e-5, max_tokens, log, args.rank)
    if args.plan != "pt-smoke":
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")
    body = evaluate(model, tok, tasks, args.trials, out, max_tokens)
    meta = {"plan": args.plan, "model": name, "device": device, "log": log,
            "passed": body["passed"], "episodes": len(body["episodes"]),
            "seconds": round(time.time() - t0)}  # fmt: skip
    (out / "train.json").write_text(json.dumps(meta, indent=1) + "\n")
    if args.remote:
        from lab.pretrain.gpu import upload

        for f in ("eval.json", "train.json"):
            upload(out / f, f"{args.remote}/{f}")
        if (out / "model").exists():
            upload(out / "model", f"{args.remote}/model")
    print(f"done: {body['passed']}/{len(body['episodes'])} passed in {meta['seconds']} s")


if __name__ == "__main__":
    main()
