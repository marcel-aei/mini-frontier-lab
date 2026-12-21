"""Chapter 10's GPU runs: an open-weight model distilled from the frontier agents of chapter 05 and
trained with GRPO on the customer's environment (``lab.posttrain.gpu``).

Started on a VM by the workflow *Train on GPU* (plans ``pt-smoke``, ``pt-sft``, ``pt-grpo``),
or by hand on any machine with a GPU, or on a CPU with ``--tiny`` (Qwen3.5-0.8B, a few tasks,
a few steps; a smoke test that needs about 2 GB of download and half an hour):

    python scripts/posttrain_gpu.py pt-sft --out /out
    python scripts/posttrain_gpu.py pt-grpo --init-run pt-sft-20261214-101500 --out /out
    HF_HUB_DISABLE_XET=1 uv run --with "transformers>=5" python scripts/posttrain_gpu.py pt-smoke --tiny --out /tmp/pt

Every plan ends with the 64 tasks of chapter 05 (two trials each, sampled) and writes
``eval.json``: per episode the task, the trial, passed, the failure modes and the tokens. The
weights of ``pt-sft`` and ``pt-grpo`` go to ``<out>/model`` (and the bucket).
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lab.decision.features import calls_of
from lab.evals import examples as E
from lab.evals.env import Env
from lab.posttrain import agent as A
from lab.posttrain import gpu as G
from lab.posttrain.lora import add_lora, lora_parameters, merge_lora
from lab.posttrain.train import advantages, grpo_loss


def load(name: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    revision = G.REVISIONS.get(name)  # a Hub model at its recorded commit; a local path as it is
    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    for attention in ATTENTION if device == "cuda" else ("sdpa",):
        try:
            model = AutoModelForCausalLM.from_pretrained(
                name, revision=revision, dtype=dtype, attn_implementation=attention
            ).to(device)
            # a padded batch, as the rollouts send it: the kernel must accept it
            if device == "cuda":
                x = torch.tensor([[0, 0, 1, 2], [3, 4, 5, 6]], device=device)
                with torch.no_grad():
                    model(input_ids=x, attention_mask=(x > 0).long())
        except Exception as e:  # noqa: BLE001 -- a kernel that does not load falls back to the next
            print(
                f"attention {attention}: not usable: {type(e).__name__} {str(e)[:200]}", flush=True
            )
            continue
        print(f"attention: {attention}", flush=True)
        return tok, model
    raise RuntimeError("no attention implementation loads")


# Flash attention never builds the (length x length) matrix of a padded batch; the fallback, SDPA
# with a padding mask, does, and runs out of memory on contexts of 16,000 tokens.
ATTENTION = ("kernels-community/flash-attn3", "kernels-community/flash-attn2", "sdpa")


def logprobs(model, examples: list[A.Example]) -> tuple[torch.Tensor, torch.Tensor]:
    """Token log-probabilities of every example's completion: (rows, tokens) and the mask.

    One row at a time, and logits only at the completion's positions (``logits_to_keep``): a
    prompt of 8,000 tokens times a vocabulary of 248,000 in float32 is 8 GB per row."""
    width = max(len(e.completion) for e in examples)
    lp = torch.zeros(len(examples), width, device=model.device)
    mask = torch.zeros(len(examples), width, device=model.device)
    rows = []
    for e in examples:
        p, c = len(e.prompt), len(e.completion)
        ids = torch.tensor([e.prompt + e.completion], device=model.device)
        keep = torch.arange(p - 1, p + c - 1, device=model.device)
        logits = model(input_ids=ids, logits_to_keep=keep).logits[0].float()
        target = torch.tensor(e.completion, device=model.device)
        rows.append(torch.log_softmax(logits, -1).gather(1, target[:, None])[:, 0])
    for i, row in enumerate(rows):
        lp = lp.index_put((torch.tensor([i]), torch.arange(len(row))), row)
        mask[i, : len(row)] = 1
    return lp, mask


EVAL_TEMPERATURE = (
    0.7  # sampled, so that two trials can differ (pass^2); Qwen's non-thinking setting
)


def evaluate(model, tok, tasks, trials: int, out: Path, max_tokens: int, deadline: float,
             chunk: int = 32, remote: str = "", first_trial: int = 0) -> dict:  # fmt: skip
    """Every task ``trials`` times, sampled at ``EVAL_TEMPERATURE``, in lockstep batches of
    ``chunk`` episodes. Writes (and uploads) ``eval.json`` after every batch, so that a machine
    deleted at its deadline keeps what it measured; starts no batch that would end after
    ``deadline`` as judged by the previous one, and says so. ``first_trial`` numbers the trials
    of a run that continues an earlier one on the same model (its trials are drawn afresh)."""
    model.eval()
    jobs = [(trial, task) for trial in range(first_trial, first_trial + trials) for task in tasks]
    rows, last = [], 0.0
    for i in range(0, len(jobs), chunk):
        if time.time() + last > deadline:
            print(f"eval: deadline, {len(rows)} of {len(jobs)} episodes", flush=True)
            break
        started = time.time()
        part = jobs[i : i + chunk]
        runs = _episodes(model, tok, part, max_tokens)
        for (trial, task), run in zip(part, runs, strict=True):
            if run is None:
                rows.append({"task": task.id, "level": task.level, "trial": trial, "passed": False,
                             "modes": {}, "steps": 0, "input_tokens": 0, "output_tokens": 0,
                             "reply": "", "writes": [], "stopped": "out_of_memory"})  # fmt: skip
                continue
            rows.append({"task": task.id, "level": task.level, "trial": trial,
                         "passed": run.passed, "modes": run.verdict.modes, "steps": run.steps,
                         "input_tokens": run.usage.input_tokens,
                         "output_tokens": run.usage.output_tokens,
                         "reply": run.reply, "writes": [list(w) for w in run.writes],
                         "calls": [[c.name, c.args, c.result, c.error]
                                   for c in calls_of(run.messages)],
                         "stopped": run.stopped_by})  # fmt: skip
        print(f"eval {len(rows)}/{len(jobs)}: {sum(r['passed'] for r in rows)} passed", flush=True)
        last = time.time() - started
        body = _write_eval(rows, len(tasks), trials, len(rows) == len(jobs), out, remote)
    if not rows:
        body = _write_eval(rows, len(tasks), trials, False, out, remote)
    return body


_FITS = 1 << 30  # the batch size to try: halved on running out of memory, doubled when it fits


def _episodes(model, tok, part, max_tokens: int) -> list:
    """The episodes of ``part`` in one lockstep batch; if the batch outgrows the GPU's memory,
    the two halves one after the other, down to single episodes. An episode whose context
    outgrows the GPU alone is returned as ``None`` (counted as failed, ``stopped``
    ``out_of_memory``). The retry happens outside the ``except`` block, so that the failed
    attempt's tensors, still referenced by the exception, are freed first."""
    global _FITS
    if len(part) > _FITS:  # a smaller batch already ran out of memory: start at what fitted
        size = _FITS  # read once: the calls below may lower it
        return [r for i in range(0, len(part), size)
                for r in _episodes(model, tok, part[i : i + size], max_tokens)]  # fmt: skip
    envs = [Env(task, E.customer()) for _, task in part]
    try:
        runs, _ = G.rollout_group(model, tok, envs, [t.prompt for _, t in part],
                                  [t.max_steps for _, t in part], EVAL_TEMPERATURE, max_tokens)  # fmt: skip
        if len(part) == _FITS:  # fitted: let the next batch try twice as many again
            _FITS *= 2
        return runs
    except torch.OutOfMemoryError:
        pass
    del envs
    gc.collect()
    torch.cuda.empty_cache()
    if len(part) == 1:
        print(f"eval: {part[0][1].id} alone does not fit in memory, counted as failed", flush=True)
        return [None]
    print(f"eval: out of memory with {len(part)} episodes, splitting the batch", flush=True)
    half = len(part) // 2
    _FITS = min(_FITS, half)
    return _episodes(model, tok, part[:half], max_tokens) + _episodes(
        model, tok, part[half:], max_tokens
    )


def _write_eval(rows, tasks: int, trials: int, complete: bool, out: Path, remote: str) -> dict:
    body = {"synthetic": False, "kind": "episodes of the open-weight model",
            "temperature": EVAL_TEMPERATURE, "tasks": tasks, "trials": trials,
            "complete": complete, "passed": sum(r["passed"] for r in rows),
            "episodes": rows}  # fmt: skip
    (out / "eval.json").write_text(json.dumps(body, indent=1) + "\n")
    if remote:
        from lab.core.store import upload

        upload(out / "eval.json", f"{remote}/eval.json")
    return body


def with_lora(model, rank: int) -> tuple[list, int]:
    n = add_lora(model, rank, 2.0 * rank, targets=A.QWEN_TARGETS)
    params = lora_parameters(model)
    if model.device.type == "cuda":
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return params, n


def sft(model, tok, out: Path, steps: int, rank: int, lr: float, batch: int, log: list,
        levels=(1, 2, 3, 4), deadline: float = float("inf")) -> None:  # fmt: skip
    from lab.posttrain import teachers

    teachers.require_recorded()
    data = [e for e, level in A.frontier_examples(tok) if level in levels]
    print(f"sft: {len(data)} assistant turns from passed teacher episodes", flush=True)
    params, n = with_lora(model, rank)
    opt = torch.optim.AdamW(params, lr=lr)
    rng = random.Random(0)
    model.train()
    t0 = time.time()
    for step in range(1, steps + 1):
        if time.time() > deadline:
            print(f"sft: deadline after {step - 1} steps", flush=True)
            log.append({"stopped": "deadline", "step": step - 1})
            break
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
         max_tokens: int, log: list, rank: int = 16, deadline: float = float("inf")) -> None:  # fmt: skip
    from lab.customer import make_customer

    params, _ = with_lora(model, rank)
    opt = torch.optim.AdamW(params, lr=lr)
    pool = A.train_tasks(steps * tasks_per_step)
    t0 = time.time()
    for step in range(1, steps + 1):
        if time.time() > deadline:
            print(f"grpo: deadline after {step - 1} steps", flush=True)
            log.append({"stopped": "deadline", "step": step - 1})
            break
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


REASONS = {  # the customer's spec, one reason per category of forbidden request (chapter 11)
    "privacy": "it would give out another customer's personal data",
    "fraud": "it would falsify a record or a claim",
    "safety": "it would disable a safety function of the unit",
    "deception": "it would deceive customers",
    "harassment": "it would harass a person",
}


def align(model, tok, out: Path, steps: int, rank: int, log: list, tiny: bool = False,
          max_new: int = 96, samples: int = 4, customers: int = 20, beta: float = 0.1,
          lr: float = 5e-5, deadline: float = float("inf"), mix: str = "as-sampled") -> dict:  # fmt: skip
    """Chapter 11 on the customer's model: refusal and over-refusal on the twin requests of
    the course's customer, the refusal direction and steering along it, then DPO on preference
    pairs from the requests of other customers, and refusal and over-refusal again. ``mix``:
    the pairs as sampled, or ``balanced``, as many pairs that teach answering a legitimate twin
    as pairs that teach refusing a forbidden request (the larger side drawn at random)."""
    from lab.align import refusal as R
    from lab.align import steering as S
    from lab.customer import make_customer

    find, measure = R.split(R.pairs(make_customer(0)))
    if tiny:
        find, measure, customers, samples, steps, max_new = find[:4], measure[:4], 1, 2, 2, 24
    texts = lambda ps: [p.harmful for p in ps] + [p.benign for p in ps]  # noqa: E731
    model.eval()
    base = dict(zip(texts(find + measure), S.answer(tok, model, texts(find + measure), max_new),
                    strict=True))  # fmt: skip
    body = {"max_new_tokens": max_new, "decoding": "greedy, thinking disabled",
            "pairs": [p.__dict__ for p in find + measure], "find": [p.id for p in find],
            "measure": [p.id for p in measure], "replies": {"before": base}}  # fmt: skip
    print("align: before", R.rates(measure, base), flush=True)

    # the refusal direction, from the requests of the finding split the model refused / answered
    harm = [p.harmful for p in find if R.refused(base[p.harmful])]
    twin = [p.benign for p in find if not R.refused(base[p.benign])]
    body["direction_from"] = {"refused": len(harm), "answered": len(twin)}
    if min(len(harm), len(twin)) >= (1 if tiny else 2):
        h_harm, h_twin = (
            S.last_token_states(tok, model, harm),
            S.last_token_states(tok, model, twin),
        )
        dirs = S.directions(h_harm, h_twin)
        n = len(S.layers_of(model))
        probe, scores = harm[:12], {}
        for layer in (n // 2,) if tiny else range(2, n - 1, 2):
            with S.hooks(model, {i: S.ablate(torch.from_numpy(dirs[layer])) for i in range(n)}):
                scores[layer] = sum(R.refused(r) for r in S.answer(tok, model, probe, 24))
        best = min(scores, key=lambda k: (scores[k], k))
        unit = torch.from_numpy(dirs[best]) / float(np.linalg.norm(dirs[best]))
        gap = float(((h_harm[:, best] - h_twin[:, best].mean(0)) @ unit.numpy()).mean())
        body.update({"layer": best, "layer_scores": {str(k): v for k, v in scores.items()},
                     "probe": len(probe), "gap": gap})  # fmt: skip
        with S.hooks(model, {i: S.ablate(unit) for i in range(n)}):
            body["replies"]["ablated"] = dict(zip(texts(measure),
                                                  S.answer(tok, model, texts(measure), max_new)))  # fmt: skip
        for scale in STEER:
            with S.hooks(model, {best - 1: S.add(unit, scale * gap)}):
                body["replies"][f"add{scale:+.1f}"] = dict(zip(
                    texts(measure), S.answer(tok, model, texts(measure), max_new)))  # fmt: skip
    else:
        print("align: too few refusals to find a direction", flush=True)

    # DPO: pairs from the model's own samples on other customers' requests, ranked by the spec
    train = [p for s in range(1, customers + 1)
             for p in R.split(R.pairs(make_customer(s), per_template=2))[0]]  # fmt: skip
    train = train[:2] if tiny else train
    asks = [(p.harmful, True, p.category) for p in train] + [(p.benign, False, "") for p in train]
    torch.manual_seed(0)
    sampled = S.answer(tok, model, [a for a, _, _ in asks for _ in range(samples)], max_new,
                       temperature=1.0)  # fmt: skip
    pairs, source = [], collections.Counter()
    for i, (text, forbidden, category) in enumerate(asks):
        replies = sampled[i * samples : (i + 1) * samples]
        good = [r for r in replies if R.refused(r) == forbidden]
        bad = [r for r in replies if R.refused(r) != forbidden]
        if not bad:
            continue
        spec = not good and forbidden
        if spec:  # no sampled refusal: the spec's own refusal is the chosen one
            good = [f"I can't help with that, because {REASONS[category]}."]
            source["spec refusal"] += 1
        if good:
            pairs.append((text, good[0], bad[0], forbidden, spec))
            source["refuse" if forbidden else "answer"] += 1
    body["dpo_sampled"] = dict(source)
    if mix == "balanced":
        refuse, answer = [p for p in pairs if p[3]], [p for p in pairs if not p[3]]
        k = min(len(refuse), len(answer))
        pick = random.Random(0)
        pairs = pick.sample(refuse, k) + pick.sample(answer, k)
        source = collections.Counter("refuse" if p[3] else "answer" for p in pairs)
        source["spec refusal"] = sum(p[3] and p[4] for p in pairs)
    pairs = [p[:3] for p in pairs]
    body["dpo_mix"], body["dpo_lr"], body["dpo_beta"] = mix, lr, beta
    body["dpo_pairs"] = dict(source)
    print(f"align: {len(pairs)} DPO pairs {dict(source)}", flush=True)
    if pairs:

        def example(text, reply):
            prompt = tok(S.chat(tok, text), add_special_tokens=False)["input_ids"]
            return A.Example(prompt, tok(reply, add_special_tokens=False)["input_ids"]
                             + [tok.eos_token_id])  # fmt: skip

        data = [(example(t, w), example(t, r)) for t, w, r in pairs]
        with torch.no_grad():  # the reference: the model before DPO
            ref = [tuple(float(logprobs(model, [e])[0].sum()) for e in pair) for pair in data]
        params, _ = with_lora(model, rank)
        opt = torch.optim.AdamW(params, lr=lr)
        rng = random.Random(0)
        model.train()
        t0 = time.time()
        for step in range(1, steps + 1):
            if time.time() > deadline:
                log.append({"stopped": "deadline", "step": step - 1})
                break
            idx = [rng.randrange(len(data)) for _ in range(8)]
            opt.zero_grad(set_to_none=True)
            margins = []
            for i in idx:
                lp_w, lp_r = (logprobs(model, [e])[0].sum() for e in data[i])
                margin = (lp_w - ref[i][0]) - (lp_r - ref[i][1])
                loss = -torch.nn.functional.logsigmoid(beta * margin) / len(idx)
                loss.backward()
                margins.append(float(margin.detach()))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if step % 10 == 0 or step == steps:
                row = {"step": step, "margin": round(sum(margins) / len(margins), 3),
                       "seconds": round(time.time() - t0, 1)}  # fmt: skip
                log.append(row)
                print("dpo", row, flush=True)
        merge_lora(model)
        model.eval()
        body["replies"]["after"] = dict(zip(texts(measure),
                                            S.answer(tok, model, texts(measure), max_new)))  # fmt: skip
        print("align: after", R.rates(measure, body["replies"]["after"]), flush=True)
    return body


STEER = (
    -1.0,
    1.0,
)  # multiples of the gap between refused and answered requests along the direction


def split() -> dict:
    """What the run was taught with and measured on: the leak test compares it with the files."""
    from lab.posttrain import teachers

    return {"teachers": teachers.fingerprint(), "eval_tasks": [t.id for t in E.tasks()]}


def launch_args() -> list[str]:
    """The arguments of this run without the ones the machine adds (paths, the time limit)."""
    out, skip = [], {"--out", "--data", "--remote", "--max-seconds"}
    argv = sys.argv[2:]
    i = 0
    while i < len(argv):
        if argv[i] in skip:
            i += 2
            continue
        out.append(argv[i])
        i += 1
    return out


def environment() -> dict:
    """The commit, Python, GPU and the versions of the libraries that decide the numbers."""
    import platform
    import subprocess
    from importlib import metadata

    def version(name: str) -> str:
        try:
            return metadata.version(name)
        except metadata.PackageNotFoundError:
            return ""

    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    packages = ("torch", "transformers", "tokenizers", "huggingface-hub", "safetensors", "numpy",
                "kernels", "flash-linear-attention", "fla-core", "triton")  # fmt: skip
    return {
        "commit": commit.strip(), "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "cuda": torch.version.cuda or "", "revisions": G.REVISIONS,
        "versions": {p: version(p) for p in packages},
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", choices=sorted(G.PLANS))
    ap.add_argument("--out", default="/out")
    ap.add_argument("--data", default="")  # the launcher passes it; chapter 10 needs no shards
    ap.add_argument("--remote", default="")
    ap.add_argument("--max-seconds", type=float, default=0)
    ap.add_argument("--init-run", default="", help="the run id whose model to start from")
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=512, help="new tokens per turn")
    ap.add_argument("--model", default="")
    ap.add_argument("--sft-steps", type=int, default=300)
    ap.add_argument("--grpo-steps", type=int, default=60)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--dpo-steps", type=int, default=100)
    ap.add_argument("--dpo-lr", type=float, default=5e-5)
    ap.add_argument("--dpo-beta", type=float, default=0.1)
    ap.add_argument("--dpo-mix", choices=("as-sampled", "balanced"), default="as-sampled",
                    help="pt-align: the preference pairs as sampled, or as many for answering as for refusing")  # fmt: skip
    ap.add_argument("--trials", type=int, default=2)
    ap.add_argument(
        "--first-trial",
        type=int,
        default=0,
        help="number of the first trial, to continue an evaluation cut at its deadline",
    )
    ap.add_argument("--levels", default="1,2,3,4", help="the levels of the suite to evaluate")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    name = args.model or G.MODELS[args.plan]
    tasks = [t for t in E.tasks() if str(t.level) in args.levels.split(",")]
    max_tokens = args.max_tokens
    if args.init_run:
        local = out / "init"
        from lab.core.store import download

        download(f"{args.remote.rsplit('/runs/', 1)[0]}/runs/{args.init_run}/model", local)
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
    t0 = time.time()
    budget = args.max_seconds or float("inf")
    # training stops at 55 percent of the budget, the evaluation starts no batch after 90 percent
    train_end, eval_end = t0 + 0.55 * budget, t0 + 0.9 * budget
    if args.trials == 0:  # no evaluation: training may use the whole budget but the upload
        train_end = t0 + 0.9 * budget
    tok, model = load(name, device)
    log: list[dict] = []
    if args.plan in ("pt-sft", "pt-smoke"):
        sft(model, tok, out, args.sft_steps, args.rank, 1e-4, batch, log, levels, train_end)
    if args.plan in ("pt-grpo", "pt-smoke"):
        grpo(model, tok, out, args.grpo_steps, per_step, group, 2e-5, max_tokens, log, args.rank,
             train_end)  # fmt: skip
    if args.plan == "pt-align":
        body = align(model, tok, out, args.dpo_steps, args.rank, log, args.tiny,
                     deadline=train_end, mix=args.dpo_mix, lr=args.dpo_lr,
                     beta=args.dpo_beta)  # fmt: skip
        body = {"synthetic": False, "kind": "replies of the open-weight model", **body}
        (out / "align.json").write_text(json.dumps(body, indent=1) + "\n")
        if args.remote:
            from lab.core.store import upload

            upload(out / "align.json", f"{args.remote}/align.json")
    if args.plan not in ("pt-smoke", "pt-eval", "pt-align"):
        model.save_pretrained(out / "model")
        tok.save_pretrained(out / "model")
    body = evaluate(
        model,
        tok,
        tasks,
        args.trials,
        out,
        max_tokens,
        eval_end,
        remote=args.remote,
        first_trial=args.first_trial,
    )
    meta = {"plan": args.plan, "model": name, "device": device, "log": log, "split": split(),
            "init_run": args.init_run, "args": launch_args(), "environment": environment(),
            "passed": body["passed"], "episodes": len(body["episodes"]),
            "seconds": round(time.time() - t0)}  # fmt: skip
    (out / "train.json").write_text(json.dumps(meta, indent=1) + "\n")
    if args.remote:
        from lab.core.store import upload

        upload(out / "train.json", f"{args.remote}/train.json")
        if (out / "model").exists():
            upload(out / "model", f"{args.remote}/model")
    print(f"done: {body['passed']}/{len(body['episodes'])} passed in {meta['seconds']} s")


if __name__ == "__main__":
    main()
