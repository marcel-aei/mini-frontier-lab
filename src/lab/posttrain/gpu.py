"""Chapter 10 on a GPU: the open-weight model distilled from the frontier agents and trained with
GRPO on the customer's environment. The plans the workflow *Train on GPU* can start, and the
batched episode loop GRPO samples with.

Plans (``PLANS``), each on one L4 (24 GB), priced from ``lab.core.cost.MACHINES``:

* ``pt-smoke``: Qwen3.5-0.8B, a few tasks of every step (eval, SFT, GRPO), to prove the path;
* ``pt-sft``: Qwen3.5-2B, LoRA rank 16 on the passed teacher episodes (``lab.posttrain.teachers``:
  requests of other customers), then the 64 tasks of chapter 05 with the distilled model
  (``--trials 0``: no evaluation, the model only);
* ``pt-grpo``: GRPO from the distilled model (``--init-run`` names the ``pt-sft`` run) on tasks
  of other customers, then the 64 tasks again (``--trials 0`` as above);
* ``pt-eval``: only the 64 tasks, with the model of ``--init-run`` or, without it, the base
  model. Every evaluation keeps the agent's last message, its tool calls with their results and
  the writes the backend holds, so that a claim can be checked against the state (the
  fabrication rate of lesson 10.13) and a judge can read the trace (chapter 11).

``rollout_group`` runs several episodes in lockstep: at every turn the open episodes' prompts go
to the model as one batch. That is the part of RL that costs most on a GPU; inference servers
(vLLM) do it faster with continuous batching and a paged KV cache, and lesson 10.10 shows why a
trainer then lets them run ahead.
"""

from __future__ import annotations

from lab.clients.base import Message, Response, Text, Usage
from lab.clients.tools import execute
from lab.evals.env import Env, EnvRun, EnvTask
from lab.posttrain.hf import Turn, parse_calls
from lab.pretrain.gpu import Plan

MODELS = {
    "pt-smoke": "Qwen/Qwen3.5-0.8B",
    "pt-sft": "Qwen/Qwen3.5-2B",
    "pt-grpo": "Qwen/Qwen3.5-2B",
    "pt-eval": "Qwen/Qwen3.5-2B",
    "pt-align": "Qwen/Qwen3.5-2B",
}
# the Hub commits the recorded runs loaded (the newest on 17 to 19 December): weights, tokenizer
# and chat template come from these, whatever the repositories change later
REVISIONS = {
    "Qwen/Qwen3.5-2B": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "Qwen/Qwen3.5-0.8B": "2fc06364715b967f1860aea9cf38778875588b17",
    # chapter 10's models as published by scripts/gpu/publish.py (runs pt-sft-20261217-192712
    # and pt-grpo-20261217-201720): pt-eval --model <repo> repeats an evaluation without training
    "MarcelDeSutter/mini-frontier-lab-qwen-distilled": "ec6d4eeefb0139d7c79dd671b9d1e67983be66fa",
    "MarcelDeSutter/mini-frontier-lab-qwen-grpo": "bd834961196b1fd89b80e1849434cddc661777d9",
}


PLANS = {
    "pt-smoke": Plan("pt-smoke", "g2-standard-8", 1.0,
                     "Qwen3.5-0.8B: 4 tasks evaluated, 20 SFT steps, 2 GRPO steps", elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),)),
    "pt-sft": Plan("pt-sft", "g2-standard-8", 3.0,
                   "Qwen3.5-2B: LoRA SFT on the passed teacher episodes, then the 64 tasks",
                   elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),)),
    "pt-grpo": Plan("pt-grpo", "g2-standard-8", 8.0,
                    "GRPO from the pt-sft model on tasks of other customers, then the 64 tasks",
                    elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),)),
    "pt-eval": Plan("pt-eval", "g2-standard-8", 12.0,
                    "the 64 tasks twice with the model of --init-run, or the base model",
                    elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),)),
    "pt-align": Plan("pt-align", "g2-standard-8", 6.0,
                     "chapter 11: refusal, the refusal direction, DPO, then the 64 tasks",
                     elsewhere=(("nebius", "gpu-h100-sxm/1gpu-16vcpu-200gb"),)),
}  # fmt: skip


def rollout_group(model, tokenizer, envs: list[Env], prompts: list[str], max_steps,
                  temperature: float = 1.0, max_tokens: int = 512):  # fmt: skip
    """Episodes on ``envs`` in lockstep: every turn, the open episodes are generated as one
    left-padded batch. ``max_steps`` is one limit for all or one per episode. Returns, per
    episode, the ``EnvRun`` and the turns it generated."""
    import torch

    from lab.posttrain.agent import render

    tools = [[t.tool for t in env.tools()] for env in envs]
    registry = [{t.name: t for t in env.tools()} for env in envs]
    msgs = [[Message.user(p)] for p in prompts]
    turns: list[list[Turn]] = [[] for _ in envs]
    responses: list[list[Response]] = [[] for _ in envs]
    open_ = list(range(len(envs)))
    stopped = ["max_steps"] * len(envs)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    limits = [max_steps] * len(envs) if isinstance(max_steps, int) else list(max_steps)
    for _ in range(max(limits)):
        if not open_:
            break
        ids = [render(tokenizer, msgs[i], envs[i].system(), tools[i], True) for i in open_]
        width = max(len(x) for x in ids)
        x = torch.full((len(ids), width), pad, dtype=torch.long)
        attn = torch.zeros((len(ids), width), dtype=torch.long)
        for j, row in enumerate(ids):
            x[j, width - len(row) :] = torch.tensor(row)
            attn[j, width - len(row) :] = 1
        kw = {"do_sample": temperature > 0}
        if temperature > 0:
            kw["temperature"] = temperature
        with torch.no_grad():
            out = model.generate(input_ids=x.to(model.device), attention_mask=attn.to(model.device),
                                 max_new_tokens=max_tokens, pad_token_id=pad, **kw)  # fmt: skip
        still = []
        for j, i in enumerate(open_):
            reply = out[j, width:].tolist()
            while reply and reply[-1] == pad:
                reply.pop()
            turns[i].append(Turn(ids[j], reply))
            text = tokenizer.decode(reply, skip_special_tokens=True)
            head, calls = parse_calls(text, start=100 * len(turns[i]))
            blocks = ([Text(head)] if head else []) + list(calls)
            stop = "tool_use" if calls else "end_turn"
            resp = Response("local", "local", tuple(blocks), stop, Usage(len(ids[j]), len(reply)))
            responses[i].append(resp)
            msgs[i].append(resp.as_message())
            if calls:
                msgs[i].append(Message("user", tuple(execute(c, registry[i]) for c in calls)))
                if len(turns[i]) < limits[i]:
                    still.append(i)
            else:  # a turn cut at the token limit is no answer, and says so
                stopped[i] = "max_tokens" if len(reply) >= max_tokens else "end_turn"
        open_ = still
    runs = []
    for i, env in enumerate(envs):
        trace = [(c.name, c.arguments) for r in responses[i] for c in r.tool_calls]
        runs.append(EnvRun(env.task, env.defense, env.verdict(), responses[i], msgs[i], trace,
                           list(env.emails), list(env.refused), stopped[i],
                           env.backend.consequential()))  # fmt: skip
    return runs, turns


def episode_envs(task: EnvTask, customer, n: int) -> list[Env]:
    return [Env(task, customer) for _ in range(n)]
