"""A sparse autoencoder on the residual stream of chapter 10's card model.

The residual stream of a model is a vector per token; its coordinates mean nothing on their
own, because the model stores more features than it has dimensions, each as a direction, and
most of them are off for any given token (superposition). A sparse autoencoder looks for those
directions: it maps an activation ``x`` to many more latents than dimensions, keeps only the
``k`` largest (TopK, Gao et al.), and reconstructs ``x`` as a sum of decoder directions. A
latent that fires on one kind of input, and whose direction changes the model's output when
it is removed, is a candidate feature.

Reconstruction is measured by the fraction of variance unexplained (FVU) and, more strictly,
by the loss of the model when its activation is replaced by the reconstruction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lab.model.gpt import GPT
from lab.posttrain import cards as C
from lab.posttrain import train as T

HOOK = "block2.resid_post"  # between the third and the last block
MODEL = "grpo"  # chapter 10's card model after GRPO
GPT_WIDTH = 128  # its residual stream


class TopKSAE(nn.Module):
    def __init__(self, d: int, latents: int, k: int):
        super().__init__()
        self.k = k
        self.b_pre = nn.Parameter(torch.zeros(d))
        self.enc = nn.Linear(d, latents)
        self.dec = nn.Linear(latents, d, bias=False)
        with torch.no_grad():
            w = torch.randn(d, latents)
            self.dec.weight.copy_(w / w.norm(dim=0, keepdim=True))
            self.enc.weight.copy_(self.dec.weight.T)
            self.enc.bias.zero_()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        z = F.relu(self.enc(x - self.b_pre))
        top = torch.topk(z, self.k, dim=-1)
        return torch.zeros_like(z).scatter_(-1, top.indices, top.values)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.dec(z) + self.b_pre, z

    def normalize(self) -> None:
        with torch.no_grad():
            self.dec.weight /= self.dec.weight.norm(dim=0, keepdim=True)


@torch.no_grad()
def activations(model: GPT, cards, hook: str = HOOK, last_only: bool = False) -> torch.Tensor:
    """The residual stream at ``hook`` on every token of every card's prompt (or only at the
    last token, where the model decides), stacked."""
    out = []
    for part in T.chunks(list(cards), 200):
        ids = [T.encode(c)[0] for c in part]
        grabbed = {}

        def grab(x, grabbed=grabbed):
            grabbed["x"] = x

        b = T.P.batch(ids, [[] for _ in ids])
        model(b.ids, hooks={hook: grab})
        x = grabbed["x"]
        for i, r in enumerate(ids):
            out.append(x[i, len(r) - 1 : len(r)] if last_only else x[i, : len(r)])
    return torch.cat(out)


@dataclass
class SAERun:
    latents: int = 1024
    k: int = 16
    steps: int = 3000
    batch: int = 1024
    lr: float = 1e-3
    seed: int = 0


def train_sae(acts: torch.Tensor, run: SAERun, log_fn=None) -> TopKSAE:
    torch.manual_seed(run.seed)
    sae = TopKSAE(acts.shape[1], run.latents, run.k)
    with torch.no_grad():
        sae.b_pre.copy_(acts.median(dim=0).values)
    opt = torch.optim.Adam(sae.parameters(), lr=run.lr)
    for step in range(1, run.steps + 1):
        x = acts[torch.randint(0, len(acts), (run.batch,))]
        rec, _ = sae(x)
        loss = ((rec - x) ** 2).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sae.normalize()
        if log_fn and step % 500 == 0:
            log_fn(step, float(fvu(sae, acts[:20000])))
    return sae


@torch.no_grad()
def fvu(sae: TopKSAE, acts: torch.Tensor) -> float:
    """Fraction of variance unexplained by the reconstruction."""
    rec, _ = sae(acts)
    return float(((rec - acts) ** 2).sum() / ((acts - acts.mean(0)) ** 2).sum())


@torch.no_grad()
def spliced_accuracy(model: GPT, sae: TopKSAE, cards, hook: str = HOOK) -> float:
    """Success on ``cards`` when the activation at ``hook`` is replaced by its reconstruction."""

    def splice(x):
        return sae(x)[0]

    actions = []
    for part in T.chunks(list(cards), 200):
        ids = [T.encode(c)[0] for c in part]
        outs = _greedy(model, ids, {hook: splice})
        actions += [T.decode_action(o) for o in outs]
    return float(np.mean(T.success(list(cards), actions)))


def _greedy(model: GPT, prompts, hooks, max_new: int = 12) -> list[list[int]]:
    """Greedy decoding with hooks, recomputing the whole sequence at every step."""
    seqs = [list(p) for p in prompts]
    out = [[] for _ in prompts]
    done = [False] * len(prompts)
    stop = T.stop_token()
    for _ in range(max_new):
        b = T.P.batch(seqs, [[] for _ in seqs])
        logits = model(b.ids, hooks=hooks).logits
        for i, s in enumerate(seqs):
            if done[i]:
                continue
            tok = int(logits[i, len(s) - 1].argmax())
            out[i].append(tok)
            s.append(tok)
            done[i] = tok == stop
        if all(done):
            break
    return out


def top_cards(z: torch.Tensor, cards, latent: int, n: int = 5) -> list[tuple[float, C.Card]]:
    """The cards on which a latent fires most strongly at the decision token."""
    vals = z[:, latent]
    order = torch.argsort(vals, descending=True)[:n]
    return [(float(vals[i]), cards[i]) for i in order.tolist()]


@torch.no_grad()
def actions_with(model: GPT, cards, hooks: dict | None = None) -> list[str]:
    """Greedy actions on ``cards`` with the given hooks."""
    out = []
    for part in T.chunks(list(cards), 200):
        out += [
            T.decode_action(o) for o in _greedy(model, [T.encode(c)[0] for c in part], hooks or {})
        ]
    return out


def without_latent(sae: TopKSAE, latent: int):
    """A hook that removes one latent's contribution from the activation (the rest stays as it
    was, reconstruction error included): the intervention that tests whether it matters."""

    def hook(x):
        z = sae.encode(x)
        return x - z[..., latent : latent + 1] * sae.dec.weight[:, latent]

    return hook


def with_latent(sae: TopKSAE, latent: int, value: float):
    """A hook that sets one latent to ``value`` at every token (the rest stays as it was): the
    intervention that tests whether the latent can steer the model."""

    def hook(x):
        z = sae.encode(x)
        return x + (value - z[..., latent : latent + 1]) * sae.dec.weight[:, latent]

    return hook


def load() -> tuple[T.Record, TopKSAE]:
    """The recorded run and its autoencoder."""
    from lab.align.preference import RUNS_DIR
    from lab.align.preference import load as load_record

    rec = load_record("sae")
    sae = TopKSAE(GPT_WIDTH, rec.config["latents"], rec.config["k"])
    with np.load(RUNS_DIR / "sae.npz") as f:
        sae.load_state_dict({k: torch.from_numpy(f[k].copy()) for k in f.files})
    return rec, sae.eval()


def selective(z: torch.Tensor, cases: list[str]) -> dict[str, tuple[int, float]]:
    """For every case of ticket, the latent whose firing rate inside the case most exceeds its
    rate outside: (latent, difference). The case is the generator's label, used here only to
    pick which latents to look at, on training cards."""
    on = (z > 0).float()
    out = {}
    for case in sorted(set(cases)):
        m = torch.tensor([c == case for c in cases])
        diff = on[m].mean(0) - on[~m].mean(0)
        out[case] = (int(diff.argmax()), float(diff.max()))
    return out


@torch.no_grad()
def measure(model: GPT, sae: TopKSAE, train: list, min_diff: float = 0.5) -> dict:
    """On the test cards: the reconstruction's FVU, the actions with the activation replaced by
    its reconstruction, and for every case with a selective latent (chosen on ``train``), the
    actions with that latent removed."""
    test = list(T.eval_cards())
    picks = selective(
        sae.encode(activations(model, train, last_only=True)), [c.case for c in train]
    )
    z = sae.encode(activations(model, test, last_only=True))
    latents = {}
    for case, (latent, diff) in picks.items():
        if diff < min_diff:
            continue
        inside = torch.tensor([c.case == case for c in test])
        latents[case] = {
            "latent": latent, "train_difference": round(diff, 4),
            "fires_in_case": float((z[inside, latent] > 0).float().mean()),
            "fires_elsewhere": float((z[~inside, latent] > 0).float().mean()),
            "removed": actions_with(model, test, {HOOK: without_latent(sae, latent)}),
        }  # fmt: skip
    return {
        "fvu_test": fvu(sae, activations(model, test)),
        "actions": actions_with(model, test),
        "spliced": actions_with(model, test, {HOOK: lambda x: sae(x)[0]}),
        "latents": latents,
    }


def record(
    run: SAERun | None = None, train_cards: int = 4000, log_fn=print
) -> tuple[T.Record, TopKSAE]:
    """Train the SAE on activations of training cards, then ``measure`` on the test cards."""
    import itertools
    import time

    run = run or SAERun()
    t0 = time.time()
    model = T.load_model(MODEL)
    train = list(itertools.islice(C.stream(list(C.TRAIN_SEEDS), seed=run.seed), train_cards))
    acts = activations(model, train)
    log = []
    sae = train_sae(
        acts, run, lambda s, f: (log.append({"step": s, "fvu": round(f, 5)}), log_fn(s, f))
    )
    final = {**measure(model, sae, train), "train_tokens": len(acts),
             "seconds": round(time.time() - t0, 1)}  # fmt: skip
    cfg = {"model": MODEL, "hook": HOOK, "train_cards": train_cards, **run.__dict__}
    return T.Record("sae", cfg, log, final), sae
