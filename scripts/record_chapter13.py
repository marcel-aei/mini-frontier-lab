"""Records the customer's requests as the customer's model would read them, for chapter 13.

A serving engine sees tokens, not texts. This script takes the recorded conversations of
earlier chapters and renders each request with the chat template and tokenizer of the
customer's model (Qwen3.5-2B at chapter 10's revision), so that chapter 13 knows how long every
prompt and every reply is, and which tokens two requests share:

* ``chat``: the staff's questions to the chat app with one search (chapter 03, ``answer-rag``):
  the assistant's instructions, five search results, the question, and the recorded answer;
* ``agent``: chapter 05's recorded agent episodes on the customer's suite, every turn of each:
  the system prompt with the workflows, the tool definitions, the conversation so far, and the
  turn's reply. Level 1 holds one ticket (the support tickets of chapter 06), levels 2 to 4
  hold 3, 6 and 10 (the installer batches).

For each conversation it stores the token ids of the whole rendered conversation and, for each
request, how many of them its prompt is and how many its reply adds; a later turn's prompt starts
with the earlier turn's prompt and reply whenever the template keeps the history unchanged
(``prefix``). The lessons read ``data/fixtures/13/prompts.json`` and need neither the network nor
``transformers``:

    HF_HUB_DISABLE_XET=1 uv run --with transformers==5.27.1 --with tokenizers==0.23.3 \\
        --with jinja2 python scripts/record_chapter13.py
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from lab.clients.base import Message

REPO = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"  # lab.posttrain.gpu.REVISIONS
OUT = Path(__file__).resolve().parents[1] / "data" / "fixtures" / "13" / "prompts.json"
PROVIDERS = ("anthropic", "openai")  # the recorded runs of both, every trial


def pack(ids: list[int]) -> str:
    return base64.b64encode(np.asarray(ids, dtype="<u4").tobytes()).decode()


def conversation(tokenizer, messages, system, tools) -> dict:
    """The rendered conversation and, per assistant turn, (prompt tokens, reply tokens)."""
    from lab.posttrain.agent import render

    full = render(tokenizer, messages, system, tools, generation=False)
    turns, prefix = [], True
    for i, m in enumerate(messages):
        if m.role != "assistant":
            continue
        prompt = render(tokenizer, messages[:i], system, tools, generation=True)
        upto = render(tokenizer, messages[: i + 1], system, tools, generation=False)
        prefix &= full[: len(upto)] == upto and upto[: len(prompt)] == prompt
        turns.append([len(prompt), len(upto) - len(prompt)])
    return {"tokens": pack(full), "length": len(full), "turns": turns, "prefix": prefix}


def chat(tokenizer) -> list[dict]:
    from lab.search import examples as S
    from lab.search.tool import INSTRUCTIONS

    company = S.customer().name
    system = INSTRUCTIONS.format(company=company)
    out = []
    for provider in PROVIDERS:
        for a in S.run_answers(S.answer_client(provider, "rag"), "rag"):
            prompt = f"Search results:\n\n{a.results[0]}\n\nQuestion: {a.question.text}"
            msgs = [Message.user(prompt), Message.assistant(a.text)]
            c = conversation(tokenizer, msgs, system, [])
            out.append({"id": f"{provider}-{a.question.id}", **c,
                        "latency_s": a.responses[0].latency_s})  # fmt: skip
    return out


def agent(tokenizer) -> list[dict]:
    from lab.evals import examples as E
    from lab.evals.env import Env

    customer = E.customer()
    out = []
    for provider in PROVIDERS:
        for n, run in enumerate(E.env_runs(provider)):
            env = Env(run.task, customer, run.defense)
            c = conversation(tokenizer, run.messages, env.system(), [t.tool for t in env.tools()])
            out.append({"id": f"{provider}-{run.task.id}-{n}", "level": run.task.level, **c})
    return out


def main() -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    body = {
        "synthetic": False,
        "kind": "the customer's requests rendered with the customer's model's chat template",
        "tokenizer": f"{REPO}@{REVISION}",
        "chat": chat(tokenizer),
        "agent": agent(tokenizer),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(body, separators=(",", ":")) + "\n")
    tokens = sum(c["length"] for k in ("chat", "agent") for c in body[k])
    print(
        f"wrote {OUT}: {len(body['chat'])} chats, {len(body['agent'])} episodes, {tokens:,} tokens"
    )


if __name__ == "__main__":
    main()
