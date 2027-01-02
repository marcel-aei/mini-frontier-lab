"""Reinforcement learning on the tickets the customer's model still gets wrong (GRPO).

Two programs share the GPU. The engine that serves the model plays the episodes, as in every
measurement of this chapter; the learner computes the gradients and writes new weights, which the
engine loads in place. They exchange files, so neither needs the other's libraries in its process.

A round: ``tickets`` draws new tickets of training customers, more of the cases that fail; the
engine plays each ``GROUP`` times; ``mixed`` keeps the tickets that were sometimes right and
sometimes wrong, because only there one episode says something about another; the learner takes a few
steps on them. The drawn tickets are new in every round, so the share handled right before the
selection is the learning curve.
"""

from __future__ import annotations

import json
import random
import shutil
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from lab.clients.base import LLMClient
from lab.evals.env import CASES, EnvTask, make_task
from lab.improve import episodes as P
from lab.improve import tasks as T
from lab.posttrain.teachers import TRAIN_SEEDS, customer, trainable

GROUP = 8  # episodes per ticket
DRAWN = 128  # tickets per round
MOST = 24  # of them, at most so many train
PARTS = 3  # optimizer steps per round, each on a third of the groups
ROUNDS = 24
LR, RANK = 2e-5, 16  # as chapter 10's run
MAX_TOKENS = 1024  # per turn: whoever repeats itself is cut
MOST_GAP = 0.3  # engine and learner hold the same weights: their log-probabilities must agree
MAX_PROMPT = 16_000  # a turn with a longer prompt does not train
OFTEN = {"too-late": 4, "damaged": 4, "premium": 4, "overdue": 4,  # what fails (lesson 16.6)
         "in-window": 2, "at-window": 2, "recent": 2, "at-limit": 2, "damage-late": 2}  # its neighbours  # fmt: skip


def tickets(number: int, n: int = DRAWN) -> list[EnvTask]:
    """Round ``number``'s tickets, each a request of its own from a training customer."""
    cases = [(kind, case) for kind, names in CASES.items() for case in names if case != "same-unit"]
    rng, out = random.Random(f"learn:{number}"), []
    while len(out) < n:
        case = rng.choices(cases, [OFTEN.get(c, 1) for _, c in cases])[0]
        seed = rng.choice(TRAIN_SEEDS)
        try:
            task = make_task(customer(seed), 1, rng.randrange(10**6), cases=[case], prefix="learn")
        except StopIteration:  # a calendar without a free slot
            continue
        if trainable(task) and not T.facts(task) & T._sealed_facts():
            out.append(T.check_visible(task))
    return out


def sample(make_client: Callable[[int, EnvTask, list], LLMClient], tasks: Sequence[EnvTask],
           variant: P.Variant, number: int, group: int = GROUP, workers: int = 192) -> list[dict]:  # fmt: skip
    """``group`` episodes of every ticket: the rewards, and the turns the client recorded."""

    def one(job) -> tuple[float, list] | None:
        i, k = job
        turns: list[dict] = []
        try:
            client = make_client(1 + (number * len(tasks) + i) * group + k, tasks[i], turns)
            run = P.play(client, tasks[i], variant, MAX_TOKENS)
            return run.verdict.score, turns
        except Exception as e:  # noqa: BLE001 -- a fault of the harness teaches nothing
            print(f"   episode lost: {type(e).__name__}: {str(e)[:200]}", flush=True)
            return None

    jobs = [(i, k) for i in range(len(tasks)) for k in range(group)]
    with ThreadPoolExecutor(workers) as pool:
        played = list(pool.map(one, jobs))
    out = []
    for i, task in enumerate(tasks):
        mine = [p for p in played[i * group : (i + 1) * group] if p]
        out.append({"case": task.tickets[0].case, "rewards": [r for r, _ in mine], "turns": [t for _, t in mine]})  # fmt: skip
    return out


def mixed(groups: Sequence[dict], most: int = MOST) -> list[dict]:
    """The groups with right and wrong episodes, the most evenly divided first: the variance of
    their rewards is what the gradient lives on."""

    def spread(g: dict) -> float:
        r = g["rewards"]
        mean = sum(r) / len(r)
        return sum((x - mean) ** 2 for x in r) / len(r)

    usable = [g for g in groups if len(g["rewards"]) > 1 and spread(g) > 0]
    return sorted(usable, key=spread, reverse=True)[:most]


def by_case(groups: Sequence[dict]) -> dict[str, list[int]]:
    """case -> [episodes handled right, episodes]."""
    out: dict[str, list[int]] = {}
    for g in groups:
        row = out.setdefault(g["case"], [0, 0])
        row[0] += sum(r == 1 for r in g["rewards"])
        row[1] += len(g["rewards"])
    return out


class Learner:
    """The model being trained: frozen weights with LoRA updates next to them. ``source`` is the
    directory the engine loaded; ``export`` writes one like it with the updates added."""

    def __init__(self, source: Path, load, logprobs, device: str, lr: float = LR, rank: int = RANK):
        import torch

        from lab.infer import checkpoint as K
        from lab.posttrain.agent import QWEN_TARGETS
        from lab.posttrain.lora import LoRALinear, add_lora, lora_parameters

        torch.manual_seed(0)
        self.source, self.logprobs = Path(source), logprobs
        _, self.model = load(str(source), device)
        add_lora(self.model, rank, 2.0 * rank, targets=QWEN_TARGETS)
        self.params = lora_parameters(self.model)
        if device == "cuda":
            self.model.gradient_checkpointing_enable()
            self.model.enable_input_require_grads()
        self.opt = torch.optim.AdamW(self.params, lr=lr)
        self.tensors = K.tensors(source)
        # the file names its tensors with another prefix than the model in memory
        named = {
            K.module(k): k for k in self.tensors if "layers." in k and not k.startswith("mtp.")
        }
        self.lora = {named[K.module(f"{n}.weight")]: m for n, m in self.model.named_modules()
                     if isinstance(m, LoRALinear)}  # fmt: skip
        if not self.lora:
            raise KeyError("no matrix of the model is trained")

    def step(self, groups: Sequence[dict], parts: int = PARTS) -> dict:
        """``parts`` optimizer steps, each on its own share of the groups. The probabilities the
        engine sampled with are the old policy of the clipped loss; ``gap`` is how far the
        learner's own are from them before the first step, zero if both hold the same weights."""
        import torch

        from lab.posttrain.train import advantages, grpo_loss

        self.model.train()
        t0, rows, gaps = time.time(), 0, []
        for p in range(parts):
            part = list(groups)[p::parts]
            examples = []
            for g in part:
                adv = advantages(torch.tensor([g["rewards"]], dtype=torch.float32))[0].tolist()
                examples += [(t, a) for ts, a in zip(g["turns"], adv, strict=True) for t in ts
                             if t["reply"] and len(t["prompt"]) <= MAX_PROMPT]  # fmt: skip
            if not examples:
                continue
            total = sum(len(t["reply"]) for t, _ in examples)
            self.opt.zero_grad(set_to_none=True)
            for t, a in examples:
                lp, mask = self.logprobs(self.model, [Row(t["prompt"], t["reply"])])
                old = torch.tensor([t["lp"]], device=lp.device)
                if p == 0:
                    gaps.append(float((lp.detach() - old).abs().mean()))
                loss = grpo_loss(lp, old, None, torch.tensor([a], device=lp.device), mask, aggregate="token")  # fmt: skip
                (loss * len(t["reply"]) / total).backward()
            torch.nn.utils.clip_grad_norm_(self.params, 1.0)
            self.opt.step()
            rows += len(examples)
        gap = sorted(gaps)[len(gaps) // 2] if gaps else None
        return {"turns": rows, "gap": gap, "update_seconds": round(time.time() - t0, 1)}

    def export(self, dst: Path, scale: float = 1.0) -> Path:
        """``scale`` other than 1 multiplies the trained matrices: weights nobody wants, to test
        that the engine really loads what it is given."""
        import torch
        from safetensors.torch import save_file

        from lab.infer.checkpoint import WEIGHTS

        dst = Path(dst)
        dst.mkdir(parents=True, exist_ok=True)
        for f in self.source.iterdir():
            if f.name != WEIGHTS:
                shutil.copy(f, dst / f.name)
        out = dict(self.tensors)
        with torch.no_grad():
            for name, m in self.lora.items():
                w = self.tensors[name]
                new = w.to(m.A.device, torch.float32) + m.scale * m.B @ m.A
                out[name] = (scale * new).to(w.dtype).cpu().contiguous()
        save_file(out, dst / WEIGHTS, metadata={"format": "pt"})
        return dst


class Row:
    """One turn as chapter 10's ``logprobs`` takes it."""

    def __init__(self, prompt: list[int], completion: list[int]):
        self.prompt, self.completion = prompt, completion


# --- the two programs ----------------------------------------------------------------------------


def _write(path: Path, body: dict) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(body))
    part.rename(path)  # a reader never sees half a file


def learner_loop(folder: Path, make_learner: Callable[[], Learner], poll: float = 0.2) -> None:
    """The learner's program: take ``job-<n>.json``, do it, answer ``done-<n>.json``."""
    try:
        learner = make_learner()
    except Exception as e:  # noqa: BLE001 -- the other side must not wait for a dead process
        _write(folder / "done-0.json", {"error": f"{type(e).__name__}: {str(e)[:500]}"})
        raise
    _write(folder / "done-0.json", {"matrices": len(learner.lora)})
    for n in range(1, 10**6):
        path = folder / f"job-{n}.json"
        while not path.exists():
            time.sleep(poll)
        job = json.loads(path.read_text())
        path.unlink()
        if job.get("end"):
            return
        try:
            row = learner.step(job["groups"]) if job.get("groups") else {}
            if job.get("export"):
                learner.export(Path(job["export"]), job.get("scale", 1.0))
        except Exception as e:  # noqa: BLE001
            row = {"error": f"{type(e).__name__}: {str(e)[:500]}"}
        _write(folder / f"done-{n}.json", row)


class LearnerProcess:
    """The engine's side of ``learner_loop``. ``alive`` says whether the process still runs."""

    def __init__(self, folder: Path, alive: Callable[[], bool] = lambda: True, patience: float = 1200.0):  # fmt: skip
        self.folder, self.alive, self.patience, self.n = Path(folder), alive, patience, 0
        self.ready = self._wait(0)

    def _wait(self, n: int) -> dict:
        path, t0 = self.folder / f"done-{n}.json", time.time()
        while not path.exists():
            if not self.alive() or time.time() - t0 > self.patience:
                raise RuntimeError(f"the learner gave no answer to job {n}")
            time.sleep(0.1)
        body = json.loads(path.read_text())
        if "error" in body:
            raise RuntimeError(f"the learner failed: {body['error']}")
        return body

    def do(self, **job) -> dict:
        self.n += 1
        _write(self.folder / f"job-{self.n}.json", job)
        return self._wait(self.n)

    def end(self) -> None:
        self.n += 1
        _write(self.folder / f"job-{self.n}.json", {"end": True})


def learn(
    make_client: Callable[[int, EnvTask, list], LLMClient],
    reload: Callable[[Path], None],
    probe: Callable[[], list],
    learner: LearnerProcess,
    folder: Path,
    variant: P.Variant = P.RECORD,
    rounds: int = ROUNDS,
    drawn: int = DRAWN,
    deadline: float = float("inf"),
    save: Callable[[dict], None] = lambda _: None,
) -> dict:
    """The training. ``reload`` gives the engine a directory, ``probe`` asks it for a few
    greedy answers. Before the first round the engine gets spoiled weights and then the right ones: if
    its answers do not change and change back, the run would train a model nobody samples from."""
    folder = Path(folder)
    before = probe()
    learner.do(export=str(folder / "spoiled"), scale=0.5)
    reload(folder / "spoiled")
    spoiled = probe()
    learner.do(export=str(folder / "w-0"))
    reload(folder / "w-0")
    restored = probe()
    same = [
        sum(a == b for a, b in zip(before, other, strict=True)) for other in (spoiled, restored)
    ]
    print(f"learn: of {len(before)} answers {same[0]} unchanged with spoiled weights, {same[1]} with the right ones", flush=True)  # fmt: skip
    if same[0] > len(before) / 4 or same[1] < 3 * len(before) / 4:
        raise RuntimeError("the engine does not serve the weights it is given")
    shutil.rmtree(folder / "spoiled")
    log, last, longest, t0 = [], folder / "w-0", 0.0, time.time()
    for n in range(1, rounds + 1):
        if time.time() + longest > deadline:
            print(f"learn: no time for round {n}", flush=True)
            break
        tick = time.time()
        groups = sample(make_client, tickets(n, drawn), variant, n)
        sampled = time.time() - tick
        got = sum(len(g["rewards"]) for g in groups)
        if got < 0.9 * drawn * GROUP:
            raise RuntimeError(f"only {got} of {drawn * GROUP} episodes came back")
        used = mixed(groups)
        new = folder / f"w-{n}"
        row = learner.do(groups=used, export=str(new))
        if (row.get("gap") or 0) > MOST_GAP:
            raise RuntimeError(f"engine and learner disagree by {row['gap']:.2f} per token")
        reload(new)
        shutil.rmtree(last)
        last = new
        rewards = [r for g in groups for r in g["rewards"]]
        row = {"round": n, "right": sum(r == 1 for r in rewards), "episodes": len(rewards),
               "mixed": sum(0 < sum(g["rewards"]) < len(g["rewards"]) for g in groups),
               "used": len(used), "cases": by_case(groups), "used_cases": sorted(g["case"] for g in used),
               "sample_seconds": round(sampled, 1), **row, "seconds": round(time.time() - t0, 1)}  # fmt: skip
        log.append(row)
        longest = max(longest, time.time() - tick)
        print("learn", {k: v for k, v in row.items() if "cases" not in k}, flush=True)
        save({"log": log})
    return {"variant": variant.to_dict(), "rounds": rounds, "drawn": drawn, "group": GROUP,
            "most": MOST, "parts": PARTS, "lr": LR, "rank": RANK, "unchanged": same, "log": log, "weights": str(last)}  # fmt: skip
